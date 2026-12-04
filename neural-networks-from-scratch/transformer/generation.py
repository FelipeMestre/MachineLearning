"""Autoregressive decoding and a small additive synth to listen to the result."""
import numpy as np
import pretty_midi
import tensorflow as tf

from tokenization import END_OF_SENTENCE, START_OF_SENTENCE


def greedy_decode(model, mel, max_len):
    dec_tokens = tf.fill([1, 1], START_OF_SENTENCE)  # [1,1]
    for _ in range(max_len - 1):
        logits = model([mel, dec_tokens], training=False)
        next_token = tf.argmax(logits[:, -1, :], axis=-1, output_type=tf.int32)
        next_token = tf.cast(next_token, tf.float32)
        dec_tokens = tf.concat([dec_tokens, next_token[:, None]], axis=1)
        if int(next_token.numpy()[0]) == int(END_OF_SENTENCE):
            break
    return dec_tokens


def sample_decode(model, mel, max_len, top_k=20, temperature=1.0):
    """Like greedy_decode, but samples among the top_k tokens.

    Greedy decoding keeps picking the most frequent token (a time shift), so it
    tends to output only silence followed by END_OF_SENTENCE.
    """
    dec_tokens = tf.fill([1, 1], START_OF_SENTENCE)
    for _ in range(max_len - 1):
        logits = model([mel, dec_tokens], training=False)[:, -1, :] / temperature
        top_logits, top_ids = tf.math.top_k(logits, k=top_k)
        choice = tf.random.categorical(top_logits, 1)  # index into the top_k ids
        next_token = tf.cast(tf.gather(top_ids, choice, batch_dims=1), tf.float32)
        dec_tokens = tf.concat([dec_tokens, next_token], axis=1)
        if int(next_token.numpy()[0, 0]) == int(END_OF_SENTENCE):
            break
    return dec_tokens


def notes_to_pretty_midi(notes, program=0, name='PIANO'):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=program, name=name)
    inst.notes = notes
    pm.instruments.append(inst)
    return pm


def notes_to_frequencies(notes):
    return 2 ** ((np.array(notes) - 69) / 12) * 440


def _synthesize_note(frequency, duration, velocity, sample_rate):
    n_samples = max(1, int(duration * sample_rate))
    time = np.linspace(0, duration, n_samples, endpoint=False).astype(np.float32)

    wave = (
        np.sin(2 * np.pi * frequency * time)
        + 0.5 * np.sin(2 * np.pi * 2 * frequency * time)
        + 0.25 * np.sin(2 * np.pi * 3 * frequency * time)
    )

    attack_samples = min(n_samples, max(1, int(0.01 * sample_rate)))
    release_samples = min(n_samples, max(1, int(0.02 * sample_rate)))
    envelope = np.ones(n_samples, dtype=np.float32)
    envelope[:attack_samples] = np.linspace(0, 1, attack_samples, dtype=np.float32)
    if release_samples > 1:
        envelope[-release_samples:] = np.linspace(1, 0, release_samples, dtype=np.float32)

    decay = np.exp(-3.0 * time / max(duration, 1e-6)).astype(np.float32)
    wave = wave * envelope * decay

    return wave * (velocity / 127.0)


def midi_to_audio(midi_data, sample_rate=44100):
    total_samples = int(midi_data.get_end_time() * sample_rate) + 1
    audio = np.zeros(total_samples, dtype=np.float32)

    for instrument in midi_data.instruments:
        for note in instrument.notes:
            start = int(note.start * sample_rate)
            end = int(note.end * sample_rate)
            if end <= start or start >= total_samples:
                continue
            end = min(end, total_samples)
            duration = (end - start) / sample_rate
            frequency = float(notes_to_frequencies(note.pitch))
            note_wave = _synthesize_note(frequency, duration, note.velocity, sample_rate)
            audio[start:start + note_wave.size] += note_wave[: end - start]

    return audio


def normalize_audio(audio):
    peak = np.max(np.abs(audio)) if audio.size else 0
    return audio / peak if peak > 0 else audio
