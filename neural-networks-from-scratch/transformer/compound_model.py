"""Encoder-decoder transformer over compound steps (compound.py), plus loss, metrics and sampling.

Input: each step is the sum of one embedding per field plus a position embedding.
Output: one head per field, chained so a note stays coherent. The step type is read
from the decoder state alone; beats and position also see the type; chord and pitch
also see the position; duration and velocity also see the pitch. In training the
heads get the true earlier fields (the target, shifted like teacher forcing); when
generating they get the values sampled so far, field by field.
"""
import numpy as np
import tensorflow as tf

import compound as cp
import tokenization as tk
from transformer import DecoderLayer, EncoderLayer


class StepEmbedding(tf.keras.layers.Layer):
    """Sum of one embedding per field and a learned position embedding: [B, T, 7] -> [B, T, d]."""

    def __init__(self, max_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.fields = [tf.keras.layers.Embedding(size, d_model) for size in cp.FIELD_SIZES]
        self.positions = tf.keras.layers.Embedding(max_len, d_model)

    def call(self, steps):
        steps = tf.cast(steps, tf.int32)
        x = self.positions(tf.range(tf.shape(steps)[1]))
        for i, embedding in enumerate(self.fields):
            x = x + embedding(steps[..., i])
        return x


def gelu(x):
    """Exact GELU written with erf: Keras' 'gelu' uses erfc, which ONNX has no operator for."""
    return 0.5 * x * (1.0 + tf.math.erf(x * 0.7071067811865476))


class ChainedHeads(tf.keras.layers.Layer):
    """Logits of every field from the decoder state and the given earlier fields."""

    def __init__(self, d_model, **kwargs):
        super().__init__(**kwargs)
        self.given = [tf.keras.layers.Embedding(cp.FIELD_SIZES[f], d_model) for f in (cp.TYPE, cp.POSITION, cp.PITCH)]
        self.mix = [tf.keras.layers.Dense(d_model, activation=gelu) for _ in range(3)]
        # float32 logits keep the softmax/loss stable under a mixed_float16 policy
        self.out = [tf.keras.layers.Dense(size, dtype='float32') for size in cp.FIELD_SIZES]

    def call(self, hidden, given):
        given = tf.cast(given, tf.int32)
        g1 = self.mix[0](tf.concat([hidden, self.given[0](given[..., cp.TYPE])], -1))
        g2 = self.mix[1](tf.concat([g1, self.given[1](given[..., cp.POSITION])], -1))
        g3 = self.mix[2](tf.concat([g2, self.given[2](given[..., cp.PITCH])], -1))
        source = {cp.TYPE: hidden, cp.BEATS: g1, cp.POSITION: g1, cp.CHORD: g2, cp.PITCH: g2,
                  cp.DURATION: g3, cp.VELOCITY: g3}
        return {name: self.out[i](source[i]) for i, name in enumerate(cp.FIELDS)}


def _step_mask(steps):
    """[B, 1, T] True where the step is not padding, for attention_mask."""
    return tf.expand_dims(tf.not_equal(tf.cast(steps, tf.int32)[..., cp.TYPE], cp.PAD), axis=1)


def build_compound_transformer(d_model=256, num_heads=4, dff=1024, num_layers=2, dropout=0.1):
    """(model, encoder, decoder, heads), all sharing one set of weights.

    model maps (melody, decoder_in, target) to {field: logits} for training. For generation
    the same layers are split: encoder runs once per melody, decoder gives the state of
    every step, and heads turn a state plus the fields sampled so far into logits.
    """
    n = len(cp.FIELDS)
    melody = tf.keras.Input((None, n), dtype='int32', name='melody')
    decoder_in = tf.keras.Input((None, n), dtype='int32', name='decoder_in')
    target = tf.keras.Input((None, n), dtype='int32', name='target')
    encoder_out = tf.keras.Input((None, d_model), name='encoder_out')
    hidden_in = tf.keras.Input((None, d_model), name='hidden')
    given = tf.keras.Input((None, n), dtype='int32', name='given')

    mask = tf.keras.layers.Lambda(_step_mask)
    enc_embedding = StepEmbedding(cp.ENCODER_LENGTH, d_model)
    dec_embedding = StepEmbedding(cp.DECODER_LENGTH, d_model)
    enc_layers = [EncoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
    dec_layers = [DecoderLayer(d_model, num_heads, dff, dropout) for _ in range(num_layers)]
    heads = ChainedHeads(d_model)

    def decode(enc_out, mel, dec):
        enc_mask, dec_mask = mask(mel), mask(dec)
        x = dec_embedding(dec)
        for layer in dec_layers:
            x = layer(x, enc_out, dec_mask=dec_mask, enc_mask=enc_mask)
        return x

    enc_mask = mask(melody)
    enc_x = enc_embedding(melody)
    for layer in enc_layers:
        enc_x = layer(enc_x, mask=enc_mask)

    model = tf.keras.Model([melody, decoder_in, target], heads(decode(enc_x, melody, decoder_in), target))
    encoder = tf.keras.Model(melody, enc_x, name='encoder')
    decoder = tf.keras.Model([encoder_out, melody, decoder_in], decode(encoder_out, melody, decoder_in),
                             name='decoder')
    heads_model = tf.keras.Model([hidden_in, given], heads(hidden_in, given), name='heads')
    return model, encoder, decoder, heads_model


_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')


def masked_loss(y_true, y_pred):
    """Cross-entropy of one field over the steps that use it (class 0 = unused or padding)."""
    y_true = tf.cast(y_true, tf.int32)
    mask = tf.cast(y_true != 0, tf.float32)
    return tf.reduce_sum(_loss_fn(y_true, y_pred) * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def masked_accuracy(y_true, y_pred):
    y_true = tf.cast(y_true, tf.int32)
    mask = tf.cast(y_true != 0, tf.float32)
    match = tf.cast(tf.equal(y_true, tf.argmax(y_pred, axis=-1, output_type=tf.int32)), tf.float32)
    return tf.reduce_sum(match * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def field_accuracy(model, ds):
    """{field: accuracy} over a dataset, plus 'all' = correct / used fields over every field."""
    correct, used = np.zeros(len(cp.FIELDS)), np.zeros(len(cp.FIELDS))
    for inputs, labels in ds:
        logits = model(inputs, training=False)
        for i, name in enumerate(cp.FIELDS):
            y = labels[name].numpy()
            correct[i] += ((logits[name].numpy().argmax(-1) == y) & (y != 0)).sum()
            used[i] += (y != 0).sum()
    result = {name: correct[i] / max(used[i], 1) for i, name in enumerate(cp.FIELDS)}
    result['all'] = correct.sum() / used.sum()
    return result


def _sample(logits, allowed, rng, top_k, temperature):
    """Sample one class among the allowed ones, from the top_k of them."""
    logits = np.asarray(logits, np.float64).reshape(-1) / temperature
    logits[~allowed] = -np.inf
    if top_k:
        cut = np.sort(logits)[-min(top_k, int(allowed.sum()))]
        logits[logits < cut] = -np.inf
    p = np.exp(logits - logits.max())
    return int(rng.choice(len(p), p=p / p.sum()))


def generate(encoder, decoder, heads, melody_rows, rng=None, top_k=20, temperature=1.0, max_steps=cp.DECODER_LENGTH):
    """Accompaniment steps (ending with END) for one melody given as compound.bar_steps rows.

    Sampling keeps the step grammar: the piano gets exactly the melody's bars with their
    lengths, every bar opens with a chord on its first sixteenth, positions never go back
    within a bar and stay inside it, a chord change needs a later sixteenth than the last
    chord (as in the data), and each step only fills the fields of its type.
    The encoder runs once; each step runs the decoder once and the small heads up to 4 times.
    """
    rng = rng or np.random.default_rng()
    melody = tf.constant(np.asarray(melody_rows, np.int32)[None])
    bar_beats = [int(r[cp.BEATS]) for r in melody_rows if r[cp.TYPE] == cp.BAR_STEP]
    enc_out = encoder(melody, training=False)
    steps, bar, position, chord_at = [cp.START_ROW], -1, 0, -1

    def allowed(field, values):
        mask = np.zeros(cp.FIELD_SIZES[field], bool)
        mask[list(values)] = True
        return mask

    while len(steps) < max_steps:
        hidden = decoder([enc_out, melody, tf.constant([steps], tf.int32)], training=False)[:, -1:]
        given = np.zeros((1, 1, len(cp.FIELDS)), np.int32)
        pick = lambda field, values: _sample(heads([hidden, tf.constant(given)])[cp.FIELDS[field]][0, 0].numpy(),
                                             allowed(field, values), rng, top_k, temperature)
        last_type = steps[-1][cp.TYPE]
        bar_end = min(bar_beats[bar] * tk.STEPS_PER_BEAT, tk.MAX_POSITION) if bar >= 0 else 0
        next_chord = max(position, chord_at + 1)  # earliest sixteenth for a chord change
        if last_type == cp.START:
            types = [cp.BAR_STEP]
        elif last_type == cp.BAR_STEP:
            types = [cp.CHORD_STEP]
        else:
            types = [cp.NOTE_STEP, cp.BAR_STEP if bar + 1 < len(bar_beats) else cp.END]
            if next_chord < bar_end:
                types.append(cp.CHORD_STEP)
        step_type = pick(cp.TYPE, types)
        if step_type == cp.END:
            steps.append(cp.END_ROW)
            break
        if step_type == cp.BAR_STEP:
            bar, position, chord_at = bar + 1, 0, -1
            steps.append(cp.step_row(cp.BAR_STEP, beats=bar_beats[bar]))
            continue
        given[..., cp.TYPE] = step_type
        if last_type == cp.BAR_STEP:
            positions = [1]
        else:
            positions = range((next_chord if step_type == cp.CHORD_STEP else position) + 1, bar_end + 1)
        given[..., cp.POSITION] = pick(cp.POSITION, positions)
        position = int(given[0, 0, cp.POSITION]) - 1
        if step_type == cp.CHORD_STEP:
            chord_at = position
            steps.append(cp.step_row(cp.CHORD_STEP, position=position + 1,
                                 chord=pick(cp.CHORD, range(1, cp.FIELD_SIZES[cp.CHORD]))))
            continue
        given[..., cp.PITCH] = pick(cp.PITCH, range(1, cp.FIELD_SIZES[cp.PITCH]))
        steps.append(cp.step_row(cp.NOTE_STEP, position=position + 1, pitch=given[0, 0, cp.PITCH],
                             duration=pick(cp.DURATION, range(1, cp.FIELD_SIZES[cp.DURATION])),
                             velocity=pick(cp.VELOCITY, range(1, cp.FIELD_SIZES[cp.VELOCITY]))))
    return np.asarray(steps[1:], np.int32)
