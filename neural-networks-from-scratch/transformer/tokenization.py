"""Turn POP909 songs into aligned (melody, accompaniment) beat-relative token examples.

REMI-style events on a sixteenth-note grid taken from the song's beat annotations:
every bar starts with a BAR token that carries its length in beats, and each
note is [POSITION] VELOCITY PITCH DURATION (POSITION only when it changes, so a
chord shares one). Times never appear in seconds, so the model sees the pulse
directly instead of guessing it from 10 ms time shifts. Bar lengths matter:
POP909 has 2, 3, 5 and 6-beat bars, and the melody's BAR tokens tell the
decoder how long each accompaniment bar is.

Pure numpy/pretty_midi code, so it can be tested without TensorFlow.
"""
import numpy as np
import pretty_midi

STEPS_PER_BEAT = 4       # sixteenth notes
MAX_BAR_BEATS = 8
MAX_POSITION = MAX_BAR_BEATS * STEPS_PER_BEAT
MAX_DURATION = 32        # in sixteenths: two 4/4 bars
VELOCITY_BINS = 8

PADDING_TOKEN = np.float32(0.0)
BAR_OFFSET = 1                                  # bar of k beats (1..MAX_BAR_BEATS) -> offset + k - 1
POSITION_OFFSET = BAR_OFFSET + MAX_BAR_BEATS
PITCH_OFFSET = POSITION_OFFSET + MAX_POSITION
DURATION_OFFSET = PITCH_OFFSET + 128            # duration d (1..MAX_DURATION) -> offset + d - 1
VELOCITY_OFFSET = DURATION_OFFSET + MAX_DURATION
START_OF_SENTENCE = np.float32(VELOCITY_OFFSET + VELOCITY_BINS)
END_OF_SENTENCE = START_OF_SENTENCE + 1
VOCABULARY_SIZE = int(END_OF_SENTENCE) + 1

WINDOWS_LENGTH = 512     # max tokens per sequence: 4 POP909 bars stay under ~450
SEGMENT_BARS = 4         # melody and piano are cut on the same bars
HOP_BARS = 2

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


def to_steps(seconds, beat_times):
    """Seconds -> (fractional) sixteenth index; past the last beat the last beat length is kept."""
    seconds = np.asarray(seconds, dtype=np.float64)
    beats = np.interp(seconds, beat_times, np.arange(len(beat_times)))
    after = seconds > beat_times[-1]
    last_beat = beat_times[-1] - beat_times[-2]
    beats[after] = len(beat_times) - 1 + (seconds[after] - beat_times[-1]) / last_beat
    before = seconds < beat_times[0]
    beats[before] = (seconds[before] - beat_times[0]) / (beat_times[1] - beat_times[0])
    return beats * STEPS_PER_BEAT


def bar_starts(downbeats, n_beats, last_step):
    """First sixteenth of every bar, plus one past the end.

    A pickup before the first downbeat becomes its own short bar; past the last
    annotated beat, bars of four beats are added until every note is covered.
    """
    starts = [int(b) * STEPS_PER_BEAT for b in downbeats]
    if not starts or starts[0] > 0:
        starts.insert(0, 0)
    end = max(n_beats * STEPS_PER_BEAT, last_step + 1)
    while starts[-1] < end:
        starts.append(starts[-1] + 4 * STEPS_PER_BEAT)
    return np.asarray(starts)


def quantize(notes, beat_times, semitones=0):
    """Notes -> int array of (start_step, pitch, duration_steps, velocity), sorted by start then pitch."""
    if not notes:
        return np.zeros((0, 4), dtype=np.int64)
    starts = np.round(to_steps([n.start for n in notes], beat_times)).astype(np.int64)
    ends = np.round(to_steps([n.end for n in notes], beat_times)).astype(np.int64)
    q = np.stack([starts,
                  [n.pitch + semitones for n in notes],
                  np.clip(ends - starts, 1, MAX_DURATION),
                  [n.velocity for n in notes]], axis=1)
    q = q[q[:, 0] >= 0]  # notes before the first beat have no bar
    return q[np.lexsort((q[:, 1], q[:, 0]))]


def bar_token(beats):
    """BAR token of a bar with this many beats; longer bars share the last token."""
    return BAR_OFFSET + min(max(int(beats), 1), MAX_BAR_BEATS) - 1


def is_bar(token):
    return BAR_OFFSET <= int(token) < POSITION_OFFSET


def bar_tokens(q, starts, first_bar, n_bars):
    """Tokens of bars [first_bar, first_bar + n_bars), one BAR token per bar even if empty."""
    tokens = []
    for b in range(first_bar, min(first_bar + n_bars, len(starts) - 1)):
        tokens.append(bar_token((starts[b + 1] - starts[b]) // STEPS_PER_BEAT))
        position = None
        in_bar = q[(q[:, 0] >= starts[b]) & (q[:, 0] < starts[b + 1])]
        for start, pitch, duration, velocity in in_bar:
            p = min(int(start - starts[b]), MAX_POSITION - 1)
            if p != position:
                tokens.append(POSITION_OFFSET + p)
                position = p
            tokens += [VELOCITY_OFFSET + min(int(velocity) * VELOCITY_BINS // 128, VELOCITY_BINS - 1),
                       PITCH_OFFSET + int(pitch),
                       DURATION_OFFSET + int(duration) - 1]
    return tokens


def _pad(tokens, length=WINDOWS_LENGTH):
    padded = np.full(length, PADDING_TOKEN, dtype=np.float32)
    padded[:len(tokens)] = tokens
    return padded


def song_to_examples(melody_notes, piano_notes, beat_times, downbeats, semitones=0):
    """One example per SEGMENT_BARS window: (melody, decoder input, decoder target).

    beat_times are the song's beat onsets in seconds and downbeats the indices of
    the beats that start a bar. Each array has shape [n_segments, WINDOWS_LENGTH].
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    melody = quantize(melody_notes, beat_times, semitones)
    piano = quantize(piano_notes, beat_times, semitones)
    last_step = int(max([0] + [q[:, 0].max() for q in (melody, piano) if len(q)]))
    starts = bar_starts(downbeats, len(beat_times), last_step)

    mel, dec_in, dec_out = [], [], []
    for first_bar in range(0, len(starts) - 1, HOP_BARS):
        lo, hi = starts[first_bar], starts[min(first_bar + SEGMENT_BARS, len(starts) - 1)]
        if not (((melody[:, 0] >= lo) & (melody[:, 0] < hi)).any()
                and ((piano[:, 0] >= lo) & (piano[:, 0] < hi)).any()):
            continue
        piano_tokens = bar_tokens(piano, starts, first_bar, SEGMENT_BARS)[:WINDOWS_LENGTH - 1]
        mel.append(_pad(bar_tokens(melody, starts, first_bar, SEGMENT_BARS)[:WINDOWS_LENGTH]))
        dec_in.append(_pad([START_OF_SENTENCE] + piano_tokens))
        dec_out.append(_pad(piano_tokens + [END_OF_SENTENCE]))
    shape = (-1, WINDOWS_LENGTH)
    return (np.asarray(mel, np.float32).reshape(shape),
            np.asarray(dec_in, np.float32).reshape(shape),
            np.asarray(dec_out, np.float32).reshape(shape))


def tokens_to_notes(tokens, seconds_per_beat=0.5):
    """Inverse of the tokenization, for listening: drops special tokens.

    Bars take the length their BAR token says. shortcut: the tempo is constant.
    """
    notes, bar_start, bar_steps, position, velocity, pitch = [], 0, 0, 0, 64, None
    step_seconds = seconds_per_beat / STEPS_PER_BEAT
    for token in (int(t) for t in tokens):
        if is_bar(token):
            bar_start += bar_steps
            bar_steps = (token - BAR_OFFSET + 1) * STEPS_PER_BEAT
            position = 0
        elif POSITION_OFFSET <= token < PITCH_OFFSET:
            position = token - POSITION_OFFSET
        elif VELOCITY_OFFSET <= token < START_OF_SENTENCE:
            velocity = (token - VELOCITY_OFFSET) * (128 // VELOCITY_BINS) + 8
        elif PITCH_OFFSET <= token < DURATION_OFFSET:
            pitch = token - PITCH_OFFSET
        elif DURATION_OFFSET <= token < VELOCITY_OFFSET and pitch is not None:
            start = (bar_start + position) * step_seconds
            end = start + (token - DURATION_OFFSET + 1) * step_seconds
            notes.append(pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end))
            pitch = None
    return notes
