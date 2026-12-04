"""Export a trained checkpoint to ONNX for the browser (onnxruntime-web) and check it against Keras.

    python export_onnx.py WEIGHTS.weights.h5 SONG.mid OUT_DIR

Writes OUT_DIR/model.onnx, OUT_DIR/vocab.json (token layout for a JS tokenizer) and
OUT_DIR/reference.json (one real example with the Keras argmax per position, to test
the browser runtime against). Needs tf2onnx and onnxruntime.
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

import dataset
import tokenization as tk
import transformer


def vocab():
    """Everything a JS port of tokenization.py needs to build inputs and read outputs."""
    names = ['STEPS_PER_BEAT', 'MAX_BAR_BEATS', 'MAX_POSITION', 'MAX_DURATION', 'VELOCITY_BINS',
             'BAR_OFFSET', 'POSITION_OFFSET', 'PITCH_OFFSET', 'DURATION_OFFSET', 'VELOCITY_OFFSET',
             'CHORD_OFFSET', 'NO_CHORD', 'START_OF_SENTENCE', 'END_OF_SENTENCE', 'VOCABULARY_SIZE',
             'WINDOWS_LENGTH', 'SEGMENT_BARS']
    return {**{n: int(getattr(tk, n)) for n in names}, 'QUALITIES': list(tk.QUALITIES)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights')
    parser.add_argument('song', help='a POP909 NNN.mid the model never trained on, for the check')
    parser.add_argument('out_dir')
    parser.add_argument('--d_model', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--dff', type=int, default=1024)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--no_chords', action='store_true', help='the model was trained without chord tokens')
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Training ran under mixed_float16; the browser model is plain float32.
    tf.keras.mixed_precision.set_global_policy('float32')
    model = transformer.build_transformer(tk.VOCABULARY_SIZE, tk.WINDOWS_LENGTH, d_model=args.d_model,
                                          num_heads=args.num_heads, dff=args.dff, num_layers=args.num_layers)
    model.load_weights(args.weights)

    with tempfile.TemporaryDirectory() as saved:
        model.export(saved, format='tf_saved_model')
        subprocess.check_call([sys.executable, '-m', 'tf2onnx.convert', '--saved-model', saved,
                               '--output', str(out / 'model.onnx'), '--opset', '17'])

    # The busiest segment of the song, cut to its real length (no padding), like the browser will send it
    melody, piano, bridge = dataset.load_song(args.song)
    song = tk.prepare_song(melody, piano, *dataset.load_beats(args.song), dataset.load_chords(args.song), bridge)
    mel, dec_in, _ = tk.prepared_to_examples(song, use_chords=not args.no_chords)
    k = int(np.argmax((dec_in != tk.PADDING_TOKEN).sum(1)))
    mel = mel[k:k + 1, :int((mel[k] != tk.PADDING_TOKEN).sum())]
    dec_in = dec_in[k:k + 1, :int((dec_in[k] != tk.PADDING_TOKEN).sum())]

    keras_logits = model([mel, dec_in], training=False).numpy()
    session = ort.InferenceSession(str(out / 'model.onnx'))
    # the ONNX inputs keep the Keras names but not their order
    feeds = {i.name: mel if 'melody' in i.name else dec_in for i in session.get_inputs()}
    onnx_logits = session.run(None, feeds)[0]

    max_diff = float(np.abs(keras_logits - onnx_logits).max())
    agreement = float((keras_logits.argmax(-1) == onnx_logits.argmax(-1)).mean())
    print(f'inputs {[i.name for i in session.get_inputs()]}, max |logit diff| {max_diff:.2e}, '
          f'argmax agreement {agreement:.4f}')
    assert max_diff < 1e-3 and agreement == 1.0, 'ONNX output differs from Keras'

    (out / 'vocab.json').write_text(json.dumps(vocab(), indent=1))
    (out / 'reference.json').write_text(json.dumps({
        'input_names': [i.name for i in session.get_inputs()],
        'melody': mel[0].astype(int).tolist(),
        'decoder_in': dec_in[0].astype(int).tolist(),
        'argmax': keras_logits[0].argmax(-1).tolist(),
    }))
    print('wrote', sorted(p.name for p in out.iterdir()))


if __name__ == '__main__':
    main()
