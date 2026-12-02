"""Checks for tokenization.py. Run with `pytest` or `python test_tokenization.py`."""
import numpy as np
import pretty_midi

import tokenization as tk


class FakeProcessor:
    """Same event arithmetic as POP909's MidiEventProcessor.encode."""
    max_vocab = tk.MAX_VOCABULARY

    def encode(self, notes):
        events = []
        for n in notes:
            events.append((n.start, n.pitch, "on", n.velocity))
            events.append((n.end, n.pitch, "off", None))
        events.sort(key=lambda e: e[1])
        events.sort(key=lambda e: e[0])
        tokens, previous_time, current_velocity = [], 0, 0
        for time, pitch, name, velocity in events:
            gap = int((time - previous_time) * 100)
            while gap >= 100:
                tokens.append(256 + 99)
                gap -= 100
            if gap > 0:
                tokens.append(256 + gap - 1)
            if velocity is not None and velocity != current_velocity:
                current_velocity = velocity
                tokens.append(356 + int(round(velocity * 32 / 128)))
            tokens.append((0 if name == "on" else 128) + pitch)
            previous_time = time
        return tokens


def _onsets(tokens):
    """(tick, pitch) of every note-on in a token sequence."""
    tick, onsets = 0, []
    for token in tokens:
        event = int(token) - 1
        if 0 <= event < 128:
            onsets.append((tick, event))
        elif 256 <= event < 356:
            tick += event - 255
    return onsets


def _random_track(rng, notes_per_second, lowest_pitch, seconds=60):
    starts = np.sort(rng.uniform(0, seconds - 1, int(notes_per_second * seconds)))
    return [
        pretty_midi.Note(velocity=int(rng.integers(30, 128)),
                         pitch=lowest_pitch + int(rng.integers(0, 24)),
                         start=float(s), end=float(s + rng.uniform(0.1, 0.6)))
        for s in starts
    ]


def test_tracks_stay_aligned_and_teacher_forcing_is_shifted_by_one():
    rng = np.random.default_rng(3)
    melody_notes = _random_track(rng, 2, 60)
    piano_notes = _random_track(rng, 12, 30)  # much denser than the melody

    mel, dec_in, dec_out = tk.song_to_examples(FakeProcessor(), melody_notes, piano_notes, 60.0)

    assert mel.shape == dec_in.shape == dec_out.shape == (15, tk.WINDOWS_LENGTH)
    for k in range(len(mel)):
        t0 = k * tk.HOP_SECONDS
        end = int((dec_out[k] == tk.END_OF_SENTENCE).argmax())
        for notes, tokens in ((melody_notes, mel[k]), (piano_notes, dec_out[k])):
            expected = sorted(
                (int(round((n.start - t0) * 100)), n.pitch)
                for n in notes if t0 <= n.start < t0 + tk.SEGMENT_SECONDS
            )
            assert sorted(_onsets(tokens)) == expected  # every onset on its exact tick
        assert dec_in[k, 0] == tk.START_OF_SENTENCE
        assert (dec_in[k, 1:end + 1] == dec_out[k, :end]).all()
        assert (dec_out[k, end + 1:] == tk.PADDING_TOKEN).all()
        assert dec_out[k, :end].max() < tk.START_OF_SENTENCE


def test_loud_notes_do_not_produce_the_start_token():
    loud = [pretty_midi.Note(velocity=127, pitch=60, start=0.0, end=1.0)]
    tokens = tk.segment_tokens(FakeProcessor(), loud, 0.0, 16.0, 0, tk.WINDOWS_LENGTH)
    assert tokens.max() <= tk.MAX_VOCABULARY


def test_long_segments_are_truncated_and_empty_songs_give_no_examples():
    dense = [pretty_midi.Note(velocity=80, pitch=60, start=i * 0.01, end=i * 0.01 + 0.005)
             for i in range(1500)]
    _, dec_in, dec_out = tk.song_to_examples(FakeProcessor(), dense, dense, 4.0)
    assert dec_in.shape[1] == tk.WINDOWS_LENGTH
    assert dec_out[0, -1] == tk.END_OF_SENTENCE

    empty = tk.song_to_examples(FakeProcessor(), [], [], 10.0)
    assert all(a.shape == (0, tk.WINDOWS_LENGTH) for a in empty)


if __name__ == "__main__":
    for name, check in list(globals().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
