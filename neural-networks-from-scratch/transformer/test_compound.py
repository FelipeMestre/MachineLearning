"""Checks for compound.py. Run with `pytest` or `python test_compound.py`."""
import numpy as np

import compound as cp
import tokenization as tk
from test_tokenization import SECONDS_PER_BEAT, STEP, _note, _random_track, _song


def _decoded(steps):
    """(step, pitch, duration, velocity bin) of every decoded note."""
    return sorted((round(n.start / STEP), n.pitch, round((n.end - n.start) / STEP),
                   (n.velocity - 8) * tk.VELOCITY_BINS // 128)
                  for n in cp.steps_to_notes(steps, SECONDS_PER_BEAT))


def _expected(notes, first_bar, n_bars, semitones=0):
    lo, hi = 16 * first_bar, 16 * (first_bar + n_bars)
    return sorted((s - lo, n.pitch + semitones, round((n.end - n.start) / STEP), n.velocity * tk.VELOCITY_BINS // 128)
                  for n in notes for s in [round((n.start - 0.3) / STEP)] if lo <= s < hi)


def _types(steps):
    return [int(t) for t in steps[:, cp.TYPE] if t != cp.PAD]


def test_round_trip_keeps_every_note_on_its_bar_and_step():
    rng = np.random.default_rng(3)
    beat_times, downbeats = _song(16)
    melody = _random_track(rng, 60, 60, 16 * 16)
    piano = _random_track(rng, 300, 30, 16 * 16)
    song = tk.prepare_song(melody, piano, beat_times, downbeats)

    enc, dec_in, target = cp.prepared_to_examples(song, semitones=2)

    assert enc.shape == (4, cp.ENCODER_LENGTH, len(cp.FIELDS))
    assert dec_in.shape == target.shape == (4, cp.DECODER_LENGTH, len(cp.FIELDS))
    for k, first_bar in enumerate(range(0, 16, cp.HOP_BARS)):
        n_bars = min(cp.SEGMENT_BARS, 16 - first_bar)
        assert _decoded(enc[k]) == _expected(melody, first_bar, n_bars, 2)
        assert _decoded(target[k]) == _expected(piano, first_bar, n_bars, 2)
        assert _types(enc[k]).count(cp.BAR_STEP) == _types(target[k]).count(cp.BAR_STEP) == n_bars


def test_decoder_plans_the_chords_and_the_encoder_never_sees_them():
    beat_times, downbeats = _song(8)
    seconds = lambda step: 0.3 + step * STEP
    chords = [(0.0, seconds(40), 'A:min'), (seconds(40), 99.0, 'F:maj7')]  # changes in bar 2, on beat 3
    notes = [_note(0, 69), _note(40, 65), _note(40, 72)]
    song = tk.prepare_song(notes, notes, beat_times, downbeats, chords)

    enc, _, target = cp.prepared_to_examples(song, semitones=-1)

    assert cp.CHORD_STEP not in _types(enc[0])
    rows = target[0][target[0, :, cp.TYPE] != cp.PAD]
    a_min, f_maj7 = (cp.chord_value(9, tk.QUALITIES.index('min'), -1),
                     cp.chord_value(5, tk.QUALITIES.index('maj7'), -1))
    assert tk.chord_token(9, tk.QUALITIES.index('min'), -1) - tk.CHORD_OFFSET + 1 == a_min
    bars = np.flatnonzero(rows[:, cp.TYPE] == cp.BAR_STEP)
    for b in bars:  # every bar opens with the chord sounding at its first sixteenth
        assert rows[b + 1, cp.TYPE] == cp.CHORD_STEP and rows[b + 1, cp.POSITION] == 1
    assert [r[cp.CHORD] for r in rows if r[cp.TYPE] == cp.CHORD_STEP][:4] == [a_min, a_min, a_min, f_maj7]
    third = rows[bars[2]:bars[3]]
    assert third[:, cp.TYPE].tolist() == [cp.BAR_STEP, cp.CHORD_STEP, cp.CHORD_STEP, cp.NOTE_STEP, cp.NOTE_STEP]
    assert third[2, cp.POSITION] == third[3, cp.POSITION] == 8 + 1  # the change goes before its notes
    assert [c for _, c in cp.steps_to_chords(target[0])][:2] == ['G#:min', 'G#:min']


def test_note_steps_carry_every_field_and_other_steps_leave_them_empty():
    beat_times, downbeats = _song(4)
    song = tk.prepare_song([_note(6, 60, duration=100, velocity=127)], [_note(0, 48)], beat_times, downbeats)
    enc, _, _ = cp.prepared_to_examples(song)
    bar, note = enc[0, 0], enc[0, 1]
    assert bar.tolist() == [cp.BAR_STEP, 4, 0, 0, 0, 0, 0]
    assert note.tolist() == [cp.NOTE_STEP, 0, 6 + 1, 60 + 1, tk.MAX_DURATION, tk.VELOCITY_BINS, 0]
    assert all(enc[0].max(0) < cp.FIELD_SIZES)


def test_teacher_forcing_is_shifted_by_one_and_padded_with_empty_steps():
    rng = np.random.default_rng(4)
    beat_times, downbeats = _song(12)
    piano = _random_track(rng, 200, 30, 16 * 12)
    song = tk.prepare_song(piano, piano, beat_times, downbeats, [(0.0, 99.0, 'C:maj')])
    _, dec_in, target = cp.prepared_to_examples(song)
    for k in range(len(dec_in)):
        end = int((target[k, :, cp.TYPE] == cp.END).argmax())
        assert dec_in[k, 0].tolist() == [cp.START, 0, 0, 0, 0, 0, 0]
        assert (dec_in[k, 1:end + 1] == target[k, :end]).all()
        assert (target[k, end + 1:] == 0).all() and (dec_in[k, end + 1:] == 0).all()


def test_training_windows_are_four_to_eight_bars_and_start_anywhere_in_the_hop():
    rng = np.random.default_rng(5)
    offsets = set()
    for _ in range(50):
        windows = tk.song_windows(40, rng, cp.SEGMENT_BARS, cp.MIN_SEGMENT_BARS, cp.HOP_BARS)
        offsets.add(windows[0][0])
        assert all(cp.MIN_SEGMENT_BARS <= n <= cp.SEGMENT_BARS for _, n in windows)
        assert [b for b, _ in windows] == list(range(windows[0][0], 40, cp.HOP_BARS))
    assert offsets == set(range(cp.HOP_BARS))
    assert tk.song_windows(12, None, 8, 4, 4) == [(0, 8), (4, 8), (8, 8)]


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
