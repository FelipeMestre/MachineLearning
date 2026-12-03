"""Checks for tokenization.py. Run with `pytest` or `python test_tokenization.py`."""
import numpy as np
import pretty_midi

import tokenization as tk

SECONDS_PER_BEAT = 0.5
STEP = SECONDS_PER_BEAT / tk.STEPS_PER_BEAT


def _song(n_bars=12):
    """Constant tempo, four beats per bar, first beat at 0.3 s."""
    beat_times = 0.3 + SECONDS_PER_BEAT * np.arange(4 * n_bars)
    downbeats = np.arange(0, 4 * n_bars, 4)
    return beat_times, downbeats


def _note(step, pitch, duration=2, velocity=80, offset=0.3, jitter=0.0):
    start = offset + step * STEP + jitter
    return pretty_midi.Note(velocity=velocity, pitch=pitch, start=start, end=start + duration * STEP)


def _random_track(rng, n_notes, lowest_pitch, n_steps):
    return [_note(int(s), lowest_pitch + int(rng.integers(0, 24)), int(rng.integers(1, 9)),
                  int(rng.integers(1, 128)))
            for s in rng.integers(0, n_steps, n_notes)]


def _decoded(tokens):
    """(step, pitch, duration, velocity bin) of every decoded note."""
    return sorted((round(n.start / STEP), n.pitch, round((n.end - n.start) / STEP),
                   (n.velocity - 8) * tk.VELOCITY_BINS // 128)
                  for n in tk.tokens_to_notes(tokens, SECONDS_PER_BEAT))


def _expected(notes, first_bar):
    lo, hi = 16 * first_bar, 16 * (first_bar + tk.SEGMENT_BARS)
    return sorted((s - lo, n.pitch, round((n.end - n.start) / STEP), n.velocity * tk.VELOCITY_BINS // 128)
                  for n in notes for s in [round((n.start - 0.3) / STEP)] if lo <= s < hi)


def test_round_trip_keeps_every_note_on_its_bar_and_step():
    rng = np.random.default_rng(3)
    beat_times, downbeats = _song()
    melody = _random_track(rng, 40, 60, 16 * 12)
    piano = _random_track(rng, 250, 30, 16 * 12)  # much denser than the melody

    mel, dec_in, dec_out = tk.song_to_examples(melody, piano, beat_times, downbeats)

    assert mel.shape == dec_in.shape == dec_out.shape == (6, tk.WINDOWS_LENGTH)
    for k in range(len(mel)):
        first_bar = k * tk.HOP_BARS
        assert _decoded(mel[k]) == _expected(melody, first_bar)
        assert _decoded(dec_out[k]) == _expected(piano, first_bar)


def test_teacher_forcing_is_shifted_by_one():
    rng = np.random.default_rng(4)
    beat_times, downbeats = _song()
    piano = _random_track(rng, 200, 30, 16 * 12)
    _, dec_in, dec_out = tk.song_to_examples(piano, piano, beat_times, downbeats)
    for k in range(len(dec_in)):
        end = int((dec_out[k] == tk.END_OF_SENTENCE).argmax())
        assert dec_in[k, 0] == tk.START_OF_SENTENCE
        assert (dec_in[k, 1:end + 1] == dec_out[k, :end]).all()
        assert (dec_out[k, end + 1:] == tk.PADDING_TOKEN).all()
        assert dec_out[k, :end].max() < tk.START_OF_SENTENCE


def test_off_grid_notes_snap_and_chords_share_one_position():
    beat_times, downbeats = _song(4)
    chord = [_note(6, p, jitter=0.02) for p in (60, 64, 67)]  # 20 ms late, under half a sixteenth
    tokens = tk.bar_tokens(tk.quantize(chord, beat_times), tk.bar_starts(downbeats, 16, 6), 0, 2)

    positions = [t for t in tokens if tk.POSITION_OFFSET <= t < tk.PITCH_OFFSET]
    assert positions == [tk.POSITION_OFFSET + 6]
    assert tokens.count(tk.bar_token(4)) == 2  # the empty second bar still has its BAR


def test_pickup_becomes_a_short_bar_and_notes_before_the_first_beat_are_dropped():
    beat_times, _ = _song(4)
    downbeats = np.arange(2, 16, 4)  # two pickup beats
    notes = [_note(-4, 50), _note(1, 60), _note(9, 62)]
    starts = tk.bar_starts(downbeats, 16, 9)
    q = tk.quantize(notes, beat_times)

    assert starts[:3].tolist() == [0, 8, 24]
    assert q[:, :2].tolist() == [[1, 60], [9, 62]]
    tokens = tk.bar_tokens(q, starts, 0, 2)
    assert tokens[0] == tk.bar_token(2) and tokens[1] == tk.POSITION_OFFSET + 1
    assert tokens.index(tk.bar_token(4)) < tokens.index(tk.PITCH_OFFSET + 62)


def test_bar_tokens_carry_the_bar_length_and_decoding_uses_it():
    beat_times, _ = _song(4)
    downbeats = np.array([0, 4, 10])  # bars of 4, 6 and 4 beats
    notes = [_note(0, 60), _note(36, 62), _note(40, 64)]  # the second one is 20 sixteenths into the 6-beat bar
    tokens = tk.bar_tokens(tk.quantize(notes, beat_times), tk.bar_starts(downbeats, 14, 40), 0, 3)

    assert [t for t in tokens if tk.is_bar(t)] == [tk.bar_token(4), tk.bar_token(6), tk.bar_token(4)]
    decoded = sorted((round(n.start / STEP), n.pitch) for n in tk.tokens_to_notes(tokens, SECONDS_PER_BEAT))
    assert decoded == [(0, 60), (36, 62), (40, 64)]  # nothing from the long bar lands on the next one
    assert tk.bar_token(12) == tk.bar_token(tk.MAX_BAR_BEATS) < tk.POSITION_OFFSET


def test_loud_and_long_notes_stay_in_their_token_ranges():
    beat_times, downbeats = _song(4)
    notes = [_note(0, 60, duration=100, velocity=127)]
    tokens = tk.bar_tokens(tk.quantize(notes, beat_times), tk.bar_starts(downbeats, 16, 0), 0, 1)
    assert tokens[-1] == tk.DURATION_OFFSET + tk.MAX_DURATION - 1
    assert tokens[-3] == tk.VELOCITY_OFFSET + tk.VELOCITY_BINS - 1
    assert max(tokens) < tk.START_OF_SENTENCE


def test_transposition_shifts_every_pitch():
    beat_times, _ = _song(2)
    q = tk.quantize([_note(0, 60), _note(4, 72)], beat_times, semitones=-3)
    assert q[:, 1].tolist() == [57, 69]


def test_long_segments_are_truncated_and_empty_songs_give_no_examples():
    beat_times, downbeats = _song(4)
    dense = [_note(s, 30 + p) for s in range(64) for p in range(0, 48, 4)]
    _, dec_in, dec_out = tk.song_to_examples(dense, dense, beat_times, downbeats)
    assert dec_out[0, -1] == tk.END_OF_SENTENCE
    assert dec_in[0, -1] != tk.PADDING_TOKEN

    empty = tk.song_to_examples([], [], beat_times, downbeats)
    assert all(a.shape == (0, tk.WINDOWS_LENGTH) for a in empty)


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
