"""Turn POP909 songs into aligned (melody, accompaniment) token examples.

Pure numpy/pretty_midi code, so it can be tested without TensorFlow.
`processor` is always the dataset's own `MidiEventProcessor`.
"""
from fractions import Fraction

import numpy as np
import pretty_midi

PADDING_TOKEN = np.float32(0.0)
WINDOWS_LENGTH = 1024    # max tokens per sequence; longer segments are truncated
SEGMENT_SECONDS = 16.0   # melody and piano are cut on the same time grid
HOP_SECONDS = 4.0
MAX_VOCABULARY = 388     # MidiEventProcessor().max_vocab with its default settings
START_OF_SENTENCE = np.float32(MAX_VOCABULARY + 1)
END_OF_SENTENCE = np.float32(MAX_VOCABULARY + 2)
VOCABULARY_SIZE = MAX_VOCABULARY + 3

MIN_PIANO_PITCH = 21
MAX_PIANO_PITCH = 108


def all_transpositions(pm):
    """Every semitone shift that keeps the whole song inside the piano range."""
    pitches = [note.pitch for inst in pm.instruments for note in inst.notes]
    if not pitches:
        return [0]
    low = MIN_PIANO_PITCH - int(np.min(pitches))
    high = MAX_PIANO_PITCH - int(np.max(pitches))
    return list(range(low, high + 1))


def _to_ticks(seconds):
    # The processor floors every time gap to 10 ms, so float times lose ~5 ms per
    # event and the denser track drifts ahead. Exact 10 ms ticks avoid that.
    return Fraction(int(round(float(seconds) * 100)), 100)


def segment_tokens(processor, notes, t0, t1, semitones, max_tokens):
    # Times are made relative to t0, so the leading time-shift tokens keep both
    # tracks aligned inside the segment.
    segment = [
        pretty_midi.Note(velocity=n.velocity, pitch=n.pitch + semitones,
                         start=_to_ticks(n.start - t0), end=_to_ticks(min(n.end, t1) - t0))
        for n in notes if t0 <= n.start < t1
    ]
    tokens = np.asarray(processor.encode(segment), dtype=np.int64)
    # The processor emits max_vocab itself for velocities >= 126, which would
    # collide with START_OF_SENTENCE after the +1 shift.
    tokens = np.minimum(tokens, MAX_VOCABULARY - 1) + 1  # shifted because padding is 0
    return tokens[:max_tokens]


def _pad(tokens, length=WINDOWS_LENGTH):
    padded = np.full(length, PADDING_TOKEN, dtype=np.float32)
    padded[:len(tokens)] = tokens
    return padded


def song_to_examples(processor, melody_notes, piano_notes, end_time, semitones=0):
    """One example per time segment: (melody, decoder input, decoder target).

    Each array has shape [n_segments, WINDOWS_LENGTH]. Notes that started before
    a segment and are still sounding inside it are dropped.
    """
    mel, dec_in, dec_out = [], [], []
    for t0 in np.arange(0.0, end_time, HOP_SECONDS):
        t1 = t0 + SEGMENT_SECONDS
        melody = segment_tokens(processor, melody_notes, t0, t1, semitones, WINDOWS_LENGTH)
        piano = segment_tokens(processor, piano_notes, t0, t1, semitones, WINDOWS_LENGTH - 1)
        if len(melody) == 0 or len(piano) == 0:
            continue
        mel.append(_pad(melody))
        dec_in.append(_pad(np.concatenate([[START_OF_SENTENCE], piano])))
        dec_out.append(_pad(np.concatenate([piano, [END_OF_SENTENCE]])))
    shape = (-1, WINDOWS_LENGTH)
    return (np.asarray(mel, np.float32).reshape(shape),
            np.asarray(dec_in, np.float32).reshape(shape),
            np.asarray(dec_out, np.float32).reshape(shape))


def tokens_to_notes(processor, tokens):
    """Inverse of the tokenization: drops padding/BOS/EOS and undoes the +1 shift."""
    clean = [int(t) - 1 for t in tokens if 1 <= int(t) <= MAX_VOCABULARY]
    return processor.decode(clean)
