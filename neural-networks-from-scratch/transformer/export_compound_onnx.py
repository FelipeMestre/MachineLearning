"""Export a compound checkpoint to ONNX for the browser (onnxruntime-web) and check it against Keras.

    python export_compound_onnx.py WEIGHTS.weights.h5 SONG.mid OUT_DIR

The model is split in three graphs so the browser runs the encoder once per melody:
  encoder.onnx  melody steps [1, M, 7]                         -> encoder states [1, M, d]
  decoder.onnx  encoder states, melody, steps so far [1, T, 7] -> decoder state of every step [1, T, d]
  heads.onnx    one decoder state [1, 1, d], fields chosen so far for that step [1, 1, 7]
                -> logits of every field
OUT_DIR also gets vocab.json (step layout for a JS port of compound.py and of
compound_model.generate) and reference.json (one real window with the Keras argmax of
every field at every step). Needs tf2onnx and onnxruntime.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf

import compound as cp
import compound_model as cm
import dataset
import tokenization as tk


def vocab():
    """Everything a JS port needs to build steps and read the heads."""
    return {
        'FIELDS': list(cp.FIELDS), 'FIELD_SIZES': list(cp.FIELD_SIZES),
        'TYPES': {'PAD': cp.PAD, 'START': cp.START, 'END': cp.END, 'BAR': cp.BAR_STEP,
                  'CHORD': cp.CHORD_STEP, 'NOTE': cp.NOTE_STEP},
        'STEPS_PER_BEAT': tk.STEPS_PER_BEAT, 'MAX_BAR_BEATS': tk.MAX_BAR_BEATS, 'MAX_POSITION': tk.MAX_POSITION,
        'VELOCITY_BINS': tk.VELOCITY_BINS, 'ENCODER_LENGTH': cp.ENCODER_LENGTH, 'DECODER_LENGTH': cp.DECODER_LENGTH,
        'QUALITIES': list(tk.QUALITIES), 'NOTE_NAMES': list(cp.NOTE_NAMES), 'NO_CHORD': cp.chord_value(-1, 0),
        'ENCODING': {
            'beats': 'bar length in beats (BAR steps)', 'position': 'sixteenth in the bar + 1',
            'pitch': 'MIDI pitch + 1', 'duration': 'sixteenths (1..32)', 'velocity': 'velocity bin + 1',
            'chord': '1 + root * len(QUALITIES) + quality; NO_CHORD for no chord', 'all fields': '0 = unused',
        },
    }


def to_onnx(keras_model, path):
    with tempfile.TemporaryDirectory() as saved:
        keras_model.export(saved, format='tf_saved_model')
        subprocess.check_call([sys.executable, '-m', 'tf2onnx.convert', '--saved-model', saved,
                               '--output', str(path), '--opset', '17'])
    return ort.InferenceSession(str(path))


def run(session, **inputs):
    """Feed by name: the ONNX inputs keep the Keras names but not their order."""
    feeds = {i.name: next(v for k, v in inputs.items() if k in i.name) for i in session.get_inputs()}
    return dict(zip([o.name for o in session.get_outputs()], session.run(None, feeds)))


def check(name, expected, got):
    diff = float(np.abs(expected - got).max())
    print(f'{name}: max |diff| {diff:.2e}')
    assert diff < 1e-3, f'{name}: ONNX differs from Keras'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights')
    parser.add_argument('song', help='a POP909 NNN.mid the model never trained on, for the check')
    parser.add_argument('out_dir')
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=2)
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Training ran under mixed_float16; the browser model is plain float32.
    tf.keras.mixed_precision.set_global_policy('float32')
    model, encoder, decoder, heads = cm.build_compound_transformer(
        d_model=args.d_model, num_heads=args.num_heads, dff=args.dff, num_layers=args.num_layers)
    model.load_weights(args.weights)

    # The busiest window of the song, cut to its real length (no padding), as the browser sends it
    melody, piano, bridge = dataset.load_song(args.song)
    song = tk.prepare_song(melody, piano, *dataset.load_beats(args.song), dataset.load_chords(args.song), bridge)
    enc, dec_in, target = cp.prepared_to_examples(song)
    k = int(np.argmax((dec_in[:, :, cp.TYPE] != cp.PAD).sum(1)))
    m, t = int((enc[k, :, cp.TYPE] != cp.PAD).sum()), int((dec_in[k, :, cp.TYPE] != cp.PAD).sum())
    enc, dec_in, target = enc[k:k + 1, :m], dec_in[k:k + 1, :t], target[k:k + 1, :t]

    keras_enc = encoder(tf.constant(enc), training=False).numpy()
    keras_dec = decoder([tf.constant(keras_enc), tf.constant(enc), tf.constant(dec_in)], training=False).numpy()
    keras_logits = model([tf.constant(enc), tf.constant(dec_in), tf.constant(target)], training=False)

    onnx_enc = run(to_onnx(encoder, out / 'encoder.onnx'), melody=enc)
    check('encoder', keras_enc, next(iter(onnx_enc.values())))
    onnx_dec = run(to_onnx(decoder, out / 'decoder.onnx'), encoder_out=next(iter(onnx_enc.values())),
                   melody=enc, decoder_in=dec_in)
    check('decoder', keras_dec, next(iter(onnx_dec.values())))

    # The browser calls the heads one step at a time: check every step of the window that way
    heads_session = to_onnx(heads, out / 'heads.onnx')
    state = next(iter(onnx_dec.values()))
    argmax = {name: [] for name in cp.FIELDS}
    for step in range(t):
        logits = run(heads_session, hidden=state[:, step:step + 1], given=target[:, step:step + 1])
        for name in cp.FIELDS:
            got = next(v for key, v in logits.items() if name in key)
            assert np.abs(keras_logits[name].numpy()[:, step:step + 1] - got).max() < 1e-3, (name, step)
            argmax[name].append(int(got[0, 0].argmax()))
    for name in cp.FIELDS:
        assert argmax[name] == keras_logits[name].numpy()[0].argmax(-1).tolist(), name
    print(f'heads: all {len(cp.FIELDS)} fields match Keras at all {t} steps')

    (out / 'vocab.json').write_text(json.dumps(vocab(), indent=1))
    (out / 'reference.json').write_text(json.dumps({
        'inputs': {name: [i.name for i in ort.InferenceSession(str(out / f'{name}.onnx')).get_inputs()]
                   for name in ('encoder', 'decoder', 'heads')},
        'head_outputs': [o.name for o in heads_session.get_outputs()],
        'melody': enc[0].tolist(), 'decoder_in': dec_in[0].tolist(), 'given': target[0].tolist(),
        'argmax': argmax,
    }))
    print('wrote', sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main()
