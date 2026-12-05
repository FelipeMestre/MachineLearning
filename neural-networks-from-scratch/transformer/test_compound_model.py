"""Checks for compound_model.py and dataset.build_compound_dataset. Run with `pytest`."""
import numpy as np
import tensorflow as tf

import compound as cp
import compound_model as cm
import dataset
import tokenization as tk
from test_tokenization import _random_track, _song

SMALL = dict(d_model=32, num_heads=2, dff=64, num_layers=1, dropout=0.0)


def _songs(n_bars=12, downbeats=None, seed=0):
    rng = np.random.default_rng(seed)
    beat_times, fixed = _song(n_bars)
    melody = _random_track(rng, 40, 60, 16 * n_bars)
    piano = _random_track(rng, 150, 30, 16 * n_bars)
    return [tk.prepare_song(melody, piano, beat_times, fixed if downbeats is None else downbeats,
                            [(0.0, 3.0, 'A:min'), (3.0, 99.0, 'F:maj')])]


def _batch():
    (enc, dec_in, target), labels = next(iter(dataset.build_compound_dataset(_songs(), 2)))
    return enc.numpy(), dec_in.numpy(), target.numpy(), {k: v.numpy() for k, v in labels.items()}


def test_dataset_labels_are_the_target_columns():
    enc, dec_in, target, labels = _batch()
    assert enc.shape == (2, cp.ENCODER_LENGTH, 7) and target.shape == (2, cp.DECODER_LENGTH, 7)
    for i, name in enumerate(cp.FIELDS):
        assert (labels[name] == target[..., i]).all()


def test_every_field_gets_logits_and_the_loss_skips_unused_fields():
    model, _, _, _ = cm.build_compound_transformer(**SMALL)
    enc, dec_in, target, labels = _batch()
    logits = model([enc, dec_in, target])
    for name, size in zip(cp.FIELDS, cp.FIELD_SIZES):
        assert tuple(logits[name].shape) == (2, cp.DECODER_LENGTH, size)

    pitch_true = labels['pitch']
    loss = float(cm.masked_loss(pitch_true, logits['pitch']))
    noisy = np.where((pitch_true == 0)[..., None], 50.0, logits['pitch'].numpy())  # change only unused rows
    assert np.isclose(float(cm.masked_loss(pitch_true, noisy)), loss)
    assert float(cm.masked_loss(np.zeros_like(pitch_true), noisy)) == 0.0

    one_hot = tf.one_hot(pitch_true, cp.FIELD_SIZES[cp.PITCH]) * 10.0
    assert float(cm.masked_accuracy(pitch_true, one_hot)) == 1.0


def test_each_head_only_sees_the_fields_chained_before_it():
    _, _, _, heads = cm.build_compound_transformer(**SMALL)
    hidden = tf.random.normal([1, 1, SMALL['d_model']], seed=1)

    def logits(**fields):
        given = np.zeros((1, 1, 7), np.int32)
        for name, value in fields.items():
            given[0, 0, cp.FIELDS.index(name)] = value
        return {k: v.numpy() for k, v in heads([hidden, tf.constant(given)]).items()}

    base = logits(type=cp.NOTE_STEP, position=3, pitch=61)
    changed = {'type': logits(type=cp.CHORD_STEP, position=3, pitch=61),
               'position': logits(type=cp.NOTE_STEP, position=9, pitch=61),
               'pitch': logits(type=cp.NOTE_STEP, position=3, pitch=73)}
    sees = {'type': ['beats', 'position', 'chord', 'pitch', 'duration', 'velocity'],
            'position': ['chord', 'pitch', 'duration', 'velocity'],
            'pitch': ['duration', 'velocity']}
    for given_field, outputs in changed.items():
        for name in cp.FIELDS:
            same = np.allclose(outputs[name], base[name])
            assert same != (name in sees[given_field]), (given_field, name)


def test_the_split_models_give_the_training_model_logits():
    model, encoder, decoder, heads = cm.build_compound_transformer(**SMALL)
    enc, dec_in, target, _ = _batch()
    full = model([enc, dec_in, target])
    enc, dec_in, target = (tf.constant(a) for a in (enc, dec_in, target))
    split = heads([decoder([encoder(enc), enc, dec_in]), target])
    for name in cp.FIELDS:
        np.testing.assert_allclose(full[name].numpy(), split[name].numpy(), atol=1e-5)


def test_generation_follows_the_melody_bars_and_the_step_grammar():
    _, encoder, decoder, heads = cm.build_compound_transformer(**SMALL)
    downbeats = np.array([0, 4, 7, 11, 15, 19, 23, 27])  # a 3-beat bar in the middle
    song = _songs(8, downbeats, seed=2)[0]
    melody_rows = cp.bar_steps(song['melody'], song['starts'], 0, 8)
    bar_beats = [r[cp.BEATS] for r in melody_rows if r[cp.TYPE] == cp.BAR_STEP]

    steps = cm.generate(encoder, decoder, heads, melody_rows, rng=np.random.default_rng(0))

    types = steps[:, cp.TYPE].tolist()
    assert types[-1] == cp.END and cp.END not in types[:-1]
    bars = [i for i, t in enumerate(types) if t == cp.BAR_STEP]
    assert steps[bars, cp.BEATS].tolist() == bar_beats
    for start, stop in zip(bars, bars[1:] + [len(types) - 1]):
        bar = steps[start + 1:stop]
        assert bar[0, cp.TYPE] == cp.CHORD_STEP and bar[0, cp.POSITION] == 1
        assert (np.diff(bar[:, cp.POSITION]) >= 0).all()
        assert (np.diff(bar[bar[:, cp.TYPE] == cp.CHORD_STEP, cp.POSITION]) > 0).all()  # one chord per sixteenth
        assert (bar[:, cp.POSITION] <= steps[start, cp.BEATS] * tk.STEPS_PER_BEAT).all()
        notes = bar[bar[:, cp.TYPE] == cp.NOTE_STEP]
        assert (notes[:, [cp.POSITION, cp.PITCH, cp.DURATION, cp.VELOCITY]] > 0).all()
        assert (notes[:, [cp.BEATS, cp.CHORD]] == 0).all()
    assert len(cp.steps_to_notes(steps)) == types.count(cp.NOTE_STEP)


def test_heads_gelu_is_the_exact_keras_gelu_without_erfc():
    x = tf.linspace(-6.0, 6.0, 101)
    np.testing.assert_allclose(cm.gelu(x).numpy(), tf.keras.activations.gelu(x, approximate=False).numpy(), atol=1e-6)


if __name__ == '__main__':
    for name, check in list(globals().items()):
        if name.startswith('test_'):
            check()
            print('ok', name)
