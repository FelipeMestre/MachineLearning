"""Turn POP909 songs into aligned (melody, accompaniment) beat-relative token examples.

REMI-style events on a sixteenth-note grid taken from the song's beat annotations:
every bar starts with a BAR token that carries its length in beats, and each
note is [POSITION] VELOCITY PITCH DURATION (POSITION only when it changes, so a
chord shares one). Times never appear in seconds, so the model sees the pulse
directly instead of guessing it from 10 ms time shifts. Bar lengths matter:
POP909 has 2, 3, 5 and 6-beat bars, and the melody's BAR tokens tell the
decoder how long each accompaniment bar is.

The encoder side also carries the annotated chords: every bar states the chord
sounding at its start, plus a CHORD token wherever it changes.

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
CHORD_OFFSET = VELOCITY_OFFSET + VELOCITY_BINS   # root * len(QUALITIES) + quality
QUALITIES = ('maj', 'min', 'dim', 'aug', 'sus', '7', 'maj7', 'min7')
NO_CHORD = CHORD_OFFSET + 12 * len(QUALITIES)
START_OF_SENTENCE = np.float32(NO_CHORD + 1)
END_OF_SENTENCE = START_OF_SENTENCE + 1
VOCABULARY_SIZE = int(END_OF_SENTENCE) + 1

WINDOWS_LENGTH = 512     # max tokens per sequence: 4 POP909 bars stay under ~450
SEGMENT_BARS = 4         # melody and piano are cut on the same bars
MIN_SEGMENT_BARS = 2     # random windows (training) take 2..SEGMENT_BARS bars
HOP_BARS = 2

_ROOTS = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_QUALITY_OF = {'maj': 'maj', 'maj6': 'maj', 'min': 'min', 'min6': 'min', 'minmaj7': 'min',
               'dim': 'dim', 'dim7': 'dim', 'hdim7': 'dim', 'aug': 'aug',
               'sus2': 'sus', 'sus4': 'sus', 'sus4(b7)': '7', '7': '7', 'maj7': 'maj7', 'min7': 'min7'}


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


def parse_chord(label):
    """'C#:min7/b3' -> (root pitch class, quality index); 'N' -> (-1, 0). Inversions are dropped."""
    if label == 'N':
        return -1, 0
    name, quality = label.split('/')[0].split(':')
    root = _ROOTS[name[0]] + name.count('#') - name.count('b')
    return root % 12, QUALITIES.index(_QUALITY_OF.get(quality, 'maj'))


def quantize_chords(chords, beat_times):
    """(start_sec, end_sec, label) rows -> int array of (start_step, root, quality), one row per change."""
    rows = []
    for start, _, label in chords:
        step = max(int(np.round(to_steps([start], beat_times)[0])), 0)
        chord = parse_chord(label)
        if rows and rows[-1][0] == step:
            rows.pop()  # several changes in one sixteenth: keep the last
        if not rows or tuple(rows[-1][1:]) != chord:
            rows.append((step, *chord))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3)


def chord_token(root, quality, semitones=0):
    return NO_CHORD if root < 0 else CHORD_OFFSET + (root + semitones) % 12 * len(QUALITIES) + quality


def bar_token(beats):
    """BAR token of a bar with this many beats; longer bars share the last token."""
    return BAR_OFFSET + min(max(int(beats), 1), MAX_BAR_BEATS) - 1


def is_bar(token):
    return BAR_OFFSET <= int(token) < POSITION_OFFSET


def velocity_bin(velocity):
    return min(int(velocity) * VELOCITY_BINS // 128, VELOCITY_BINS - 1)


def bar_events(q, starts, b, chords=None):
    """(beats, events) of bar b; events are (position, kind, values) in playing order.

    A chord (kind 0, values (root, quality)) opens the bar with the one sounding at its
    start and comes back at every change, before the notes that share its position;
    notes are kind 1, values (pitch, duration, velocity). q must be sorted by start.
    """
    lo, hi = int(starts[b]), int(starts[b + 1])
    events = []
    if chords is not None and len(chords):
        first = max(int(np.searchsorted(chords[:, 0], lo, side='right')) - 1, 0)
        last = int(np.searchsorted(chords[:, 0], hi))
        for step, root, quality in chords[first:last]:
            events.append((max(int(step), lo), 0, (int(root), int(quality))))
    a, z = np.searchsorted(q[:, 0], [lo, hi])
    for start, pitch, duration, velocity in q[a:z]:
        events.append((int(start), 1, (int(pitch), int(duration), int(velocity))))
    events.sort(key=lambda e: e[:2])
    return (hi - lo) // STEPS_PER_BEAT, [(min(s - lo, MAX_POSITION - 1), kind, values) for s, kind, values in events]


def bar_tokens(q, starts, first_bar, n_bars, chords=None, semitones=0):
    """Tokens of bars [first_bar, first_bar + n_bars), one BAR token per bar even if empty.

    q must be sorted by start (quantize does it). With chords (quantize_chords rows), each
    bar opens with the chord sounding at its start and adds one at every change; a chord
    goes before the notes that share its position. semitones shifts the chord roots only.
    """
    tokens = []
    for b in range(first_bar, min(first_bar + n_bars, len(starts) - 1)):
        beats, events = bar_events(q, starts, b, chords)
        tokens.append(bar_token(beats))
        position = None
        for p, kind, values in events:
            if p != position:
                tokens.append(POSITION_OFFSET + p)
                position = p
            if kind == 0:
                tokens.append(chord_token(*values, semitones))
            else:
                pitch, duration, velocity = values
                tokens += [VELOCITY_OFFSET + velocity_bin(velocity), PITCH_OFFSET + pitch,
                           DURATION_OFFSET + duration - 1]
    return tokens


def _pad(tokens, length=WINDOWS_LENGTH):
    padded = np.full(length, PADDING_TOKEN, dtype=np.float32)
    padded[:len(tokens)] = tokens
    return padded


def prepare_song(melody_notes, piano_notes, beat_times, downbeats, chords=(), bridge_notes=()):
    """Quantize a song once: dict of melody/bridge/piano notes, chords and bar starts (in steps).

    chords are (start_sec, end_sec, label) rows from chord_midi.txt.
    """
    beat_times = np.asarray(beat_times, dtype=np.float64)
    song = {name: quantize(notes, beat_times)
            for name, notes in (('melody', melody_notes), ('bridge', bridge_notes), ('piano', piano_notes))}
    song['chords'] = quantize_chords(chords, beat_times)
    last_step = int(max([0] + [q[:, 0].max() for q in song.values() if len(q)]))
    song['starts'] = bar_starts(downbeats, len(beat_times), last_step)
    return song


def song_windows(n_bars, rng=None, bars=SEGMENT_BARS, min_bars=MIN_SEGMENT_BARS, hop=HOP_BARS):
    """(first_bar, bars) of each segment: fixed `bars` every `hop`, or with rng a random
    first offset and a random length of min_bars..bars bars."""
    if rng is None:
        return [(b, bars) for b in range(0, n_bars, hop)]
    return [(b, int(rng.integers(min_bars, bars + 1)))
            for b in range(int(rng.integers(0, hop)), n_bars, hop)]


def prepared_to_examples(song, source='melody', semitones=0, rng=None, use_chords=True):
    """(encoder input, decoder input, decoder target) of every segment where source and piano play.

    source is the encoder track ('melody' or 'bridge'); every pitch and chord root moves by semitones.
    use_chords=False leaves the chord tokens out, for a model that only hears the melody.
    Each array has shape [n_segments, WINDOWS_LENGTH].
    """
    shift = np.array([0, semitones, 0, 0])
    lead, piano = song[source] + shift, song['piano'] + shift
    starts = song['starts']
    mel, dec_in, dec_out = [], [], []
    for first_bar, n_bars in song_windows(len(starts) - 1, rng):
        lo, hi = starts[first_bar], starts[min(first_bar + n_bars, len(starts) - 1)]
        if not (((lead[:, 0] >= lo) & (lead[:, 0] < hi)).any()
                and ((piano[:, 0] >= lo) & (piano[:, 0] < hi)).any()):
            continue
        piano_tokens = bar_tokens(piano, starts, first_bar, n_bars)[:WINDOWS_LENGTH - 1]
        lead_tokens = bar_tokens(lead, starts, first_bar, n_bars, song['chords'] if use_chords else None, semitones)
        mel.append(_pad(lead_tokens[:WINDOWS_LENGTH]))
        dec_in.append(_pad([START_OF_SENTENCE] + piano_tokens))
        dec_out.append(_pad(piano_tokens + [END_OF_SENTENCE]))
    shape = (-1, WINDOWS_LENGTH)
    return (np.asarray(mel, np.float32).reshape(shape),
            np.asarray(dec_in, np.float32).reshape(shape),
            np.asarray(dec_out, np.float32).reshape(shape))


def song_to_examples(melody_notes, piano_notes, beat_times, downbeats, semitones=0, chords=()):
    """Fixed-window examples of one song; see prepare_song and prepared_to_examples."""
    song = prepare_song(melody_notes, piano_notes, beat_times, downbeats, chords)
    return prepared_to_examples(song, 'melody', semitones)


def tokens_to_notes(tokens, seconds_per_beat=0.5):
    """Inverse of the tokenization, for listening: drops special tokens.

    Bars take the length their BAR token says. shortcut: the tempo is constant.
    Chord tokens are skipped.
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
        elif VELOCITY_OFFSET <= token < CHORD_OFFSET:
            velocity = (token - VELOCITY_OFFSET) * (128 // VELOCITY_BINS) + 8
        elif PITCH_OFFSET <= token < DURATION_OFFSET:
            pitch = token - PITCH_OFFSET
        elif DURATION_OFFSET <= token < VELOCITY_OFFSET and pitch is not None:
            start = (bar_start + position) * step_seconds
            end = start + (token - DURATION_OFFSET + 1) * step_seconds
            notes.append(pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=end))
            pitch = None
    return notes
