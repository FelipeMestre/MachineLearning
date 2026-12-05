"""Compound-step tokenization: one step per bar, chord or note, each a row of fields.

The REMI tokenizer (tokenization.py) spends 3-4 tokens on every note. Here a note is a
single step whose columns hold its position, pitch, duration and velocity, so a window
is 3-4 times shorter and the model emits a whole note per decoding step. In every
column 0 means "this step does not use the field", which also pads the sequence.

The encoder gets the melody only (bar and note steps). The decoder target also has
chord steps: each bar opens with the chord sounding at its start and adds one at every
change, so the model infers and plans the harmony before writing the notes over it.

Pure numpy/pretty_midi code, so it can be tested without TensorFlow.
"""
import numpy as np
import pretty_midi

import tokenization as tk

FIELDS = ('type', 'beats', 'position', 'pitch', 'duration', 'velocity', 'chord')
TYPE, BEATS, POSITION, PITCH, DURATION, VELOCITY, CHORD = range(len(FIELDS))
PAD, START, END, BAR_STEP, CHORD_STEP, NOTE_STEP = range(6)  # values of the type column

# Classes per column: 0 plus beats 1..8, position+1, pitch+1, duration 1..32, velocity bin+1,
# chord_value (1..96 chords, 97 no chord)
FIELD_SIZES = (6, tk.MAX_BAR_BEATS + 1, tk.MAX_POSITION + 1, 128 + 1, tk.MAX_DURATION + 1,
               tk.VELOCITY_BINS + 1, 12 * len(tk.QUALITIES) + 2)

SEGMENT_BARS = 8       # validation/test windows; training draws MIN_SEGMENT_BARS..SEGMENT_BARS
MIN_SEGMENT_BARS = 4
HOP_BARS = 4
# Over POP909's 8-bar windows: melody median 42 steps (99.9% <= 109), piano with chords
# median 121 (99.9% <= 326); the same piano bars take a median of 368 REMI tokens.
ENCODER_LENGTH = 128
DECODER_LENGTH = 384

NOTE_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')


def chord_value(root, quality, semitones=0):
    """Chord column value: tokenization.chord_token moved to 1..97 (97 = no chord)."""
    return tk.chord_token(root, quality, semitones) - tk.CHORD_OFFSET + 1


def step_row(step_type, **fields):
    row = [0] * len(FIELDS)
    row[TYPE] = step_type
    for name, value in fields.items():
        row[FIELDS.index(name)] = int(value)
    return row


START_ROW, END_ROW = step_row(START), step_row(END)


def bar_steps(q, starts, first_bar, n_bars, chords=None, semitones=0):
    """Step rows of bars [first_bar, first_bar + n_bars), one BAR step per bar even if empty.

    Same events and order as tokenization.bar_tokens (it shares tokenization.bar_events).
    semitones shifts the chord roots only; q comes already transposed.
    """
    rows = []
    for b in range(first_bar, min(first_bar + n_bars, len(starts) - 1)):
        beats, events = tk.bar_events(q, starts, b, chords)
        rows.append(step_row(BAR_STEP, beats=min(max(beats, 1), tk.MAX_BAR_BEATS)))
        for p, kind, values in events:
            if kind == 0:
                rows.append(step_row(CHORD_STEP, position=p + 1, chord=chord_value(*values, semitones)))
            else:
                pitch, duration, velocity = values
                rows.append(step_row(NOTE_STEP, position=p + 1, pitch=pitch + 1, duration=duration,
                                 velocity=tk.velocity_bin(velocity) + 1))
    return rows


def _pad(rows, length):
    padded = np.zeros((length, len(FIELDS)), dtype=np.int32)
    if rows:
        padded[:len(rows)] = rows
    return padded


def prepared_to_examples(song, source='melody', semitones=0, rng=None):
    """(encoder input, decoder input, decoder target) of every window where source and piano play.

    song comes from tokenization.prepare_song. Without rng the windows are fixed
    (SEGMENT_BARS every HOP_BARS); with rng they get a random offset and length.
    Shapes are [n_windows, ENCODER_LENGTH, 7] and [n_windows, DECODER_LENGTH, 7].
    """
    shift = np.array([0, semitones, 0, 0])
    lead, piano = song[source] + shift, song['piano'] + shift
    starts = song['starts']
    enc, dec_in, target = [], [], []
    for first_bar, n_bars in tk.song_windows(len(starts) - 1, rng, SEGMENT_BARS, MIN_SEGMENT_BARS, HOP_BARS):
        lo, hi = starts[first_bar], starts[min(first_bar + n_bars, len(starts) - 1)]
        if not (((lead[:, 0] >= lo) & (lead[:, 0] < hi)).any()
                and ((piano[:, 0] >= lo) & (piano[:, 0] < hi)).any()):
            continue
        piano_rows = bar_steps(piano, starts, first_bar, n_bars, song['chords'], semitones)[:DECODER_LENGTH - 1]
        enc.append(_pad(bar_steps(lead, starts, first_bar, n_bars)[:ENCODER_LENGTH], ENCODER_LENGTH))
        dec_in.append(_pad([START_ROW] + piano_rows, DECODER_LENGTH))
        target.append(_pad(piano_rows + [END_ROW], DECODER_LENGTH))
    return (np.asarray(enc, np.int32).reshape(-1, ENCODER_LENGTH, len(FIELDS)),
            np.asarray(dec_in, np.int32).reshape(-1, DECODER_LENGTH, len(FIELDS)),
            np.asarray(target, np.int32).reshape(-1, DECODER_LENGTH, len(FIELDS)))


def steps_to_notes(steps, seconds_per_beat=0.5):
    """Inverse of bar_steps for listening: notes of the NOTE steps, placed by the BAR steps.

    shortcut: the tempo is constant.
    """
    notes, bar_start, bar_length = [], 0, 0
    step_seconds = seconds_per_beat / tk.STEPS_PER_BEAT
    for row in np.asarray(steps, dtype=np.int64):
        if row[TYPE] == BAR_STEP:
            bar_start += bar_length
            bar_length = int(row[BEATS]) * tk.STEPS_PER_BEAT
        elif row[TYPE] == NOTE_STEP and row[PITCH] and row[DURATION]:
            start = (bar_start + int(row[POSITION]) - 1) * step_seconds
            velocity = (int(row[VELOCITY]) - 1) * (128 // tk.VELOCITY_BINS) + 8
            notes.append(pretty_midi.Note(velocity=velocity, pitch=int(row[PITCH]) - 1, start=start,
                                          end=start + int(row[DURATION]) * step_seconds))
    return notes


def chord_label(value):
    if value == chord_value(-1, 0):
        return 'N'
    root, quality = divmod(int(value) - 1, len(tk.QUALITIES))
    return f'{NOTE_NAMES[root]}:{tk.QUALITIES[quality]}'


def steps_to_chords(steps, seconds_per_beat=0.5):
    """(start in seconds, label) of every CHORD step, e.g. (2.0, 'A:min')."""
    chords, bar_start, bar_length = [], 0, 0
    step_seconds = seconds_per_beat / tk.STEPS_PER_BEAT
    for row in np.asarray(steps, dtype=np.int64):
        if row[TYPE] == BAR_STEP:
            bar_start += bar_length
            bar_length = int(row[BEATS]) * tk.STEPS_PER_BEAT
        elif row[TYPE] == CHORD_STEP and row[CHORD]:
            chords.append(((bar_start + int(row[POSITION]) - 1) * step_seconds, chord_label(row[CHORD])))
    return chords
