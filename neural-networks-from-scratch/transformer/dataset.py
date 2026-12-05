"""POP909 download, train/val/test split and tf.data input pipeline."""
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pretty_midi
import tensorflow as tf

import compound as cp
import tokenization as tk

POP909_URL = 'https://github.com/music-x-lab/POP909-Dataset/archive/refs/heads/master.zip'
SHUFFLE_BUFFER = 10_000  # examples


def download_pop909(datasets_dir):
    """Download and extract POP909 once; returns the extracted repository folder."""
    datasets_dir = Path(datasets_dir)
    datasets_dir.mkdir(parents=True, exist_ok=True)
    zip_path = datasets_dir / 'POP909.zip'
    extract_dir = datasets_dir / 'POP909-Dataset-master'

    if not extract_dir.exists():
        if not zip_path.exists():
            print('Downloading POP909...')
            urllib.request.urlretrieve(POP909_URL, zip_path)
        print('Extracting POP909...')
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(datasets_dir)
    return extract_dir


def split_paths(root_dir, seed=123, train_ratio=0.8, val_ratio=0.1):
    # Only the main file of each song (NNN/NNN.mid). Each song also has a versions/
    # folder with alternate arrangements; including them would put the same song
    # in more than one split.
    midi_files = sorted(p.as_posix() for p in Path(root_dir).glob('*/*.mid'))

    random.seed(seed)
    random.shuffle(midi_files)

    train_size = int(len(midi_files) * train_ratio)
    val_size = int(len(midi_files) * val_ratio)

    train_paths = midi_files[:train_size]
    val_paths = midi_files[train_size:train_size + val_size]
    test_paths = midi_files[train_size + val_size:]
    return train_paths, val_paths, test_paths


def _song_dir(midi_path):
    song_dir = Path(midi_path).parent
    # alternate arrangements in versions/ share the song's beat and chord annotations
    return song_dir.parent if song_dir.name == 'versions' else song_dir


def load_beats(midi_path):
    """(beat times in seconds, indices of the beats that start a bar) from the song's beat_midi.txt.

    Its columns are time, a 2-beat flag and a downbeat flag; bars follow the last one.
    """
    beats = np.loadtxt(_song_dir(midi_path) / 'beat_midi.txt', ndmin=2)
    return beats[:, 0], np.flatnonzero(beats[:, 2] == 1)


def load_chords(midi_path):
    """(start_sec, end_sec, label) rows of the song's chord_midi.txt."""
    rows = (line.split('\t') for line in (_song_dir(midi_path) / 'chord_midi.txt').read_text().splitlines())
    return [(float(start), float(end), label.strip()) for start, end, label in rows]


def load_song(midi_path):
    """MELODY, PIANO and BRIDGE (secondary melody) notes of a song.

    Track names are matched case-insensitively: the versions/ files mix 'Piano' and 'PIANO'.
    """
    midi_file = pretty_midi.PrettyMIDI(str(midi_path))
    notes = {'MELODY': [], 'PIANO': [], 'BRIDGE': []}
    for instrument in midi_file.instruments:
        if instrument.name.upper() in notes:
            notes[instrument.name.upper()].extend(instrument.notes)
    return notes['MELODY'], notes['PIANO'], notes['BRIDGE']


def aligned_versions(song_paths, max_grid_error=0.05):
    """Alternate arrangements (NNN/versions/*.mid) of these songs that fit the song's beat grid.

    Use them for training only: they are the same songs, so in another split they would leak.
    About a fifth of the versions follow a different timing (median onset ~0.3 sixteenths
    off the grid) and are skipped, as are the ones without MELODY and PIANO tracks.
    """
    kept = []
    for song in song_paths:
        beat_times, _ = load_beats(song)
        for version in sorted((Path(song).parent / 'versions').glob('*.mid')):
            melody, piano, _ = load_song(version)
            if not melody or not piano:
                continue
            steps = tk.to_steps([n.start for n in melody + piano], beat_times)
            if np.median(np.abs(steps - np.round(steps))) < max_grid_error:
                kept.append(version.as_posix())
    return kept


def prepare_songs(midi_paths):
    """Parse and quantize every song once (tokenization.prepare_song), so epochs only cut windows."""
    songs = []
    for path in midi_paths:
        melody, piano, bridge = load_song(path)
        songs.append(tk.prepare_song(melody, piano, *load_beats(path), load_chords(path), bridge))
    return songs


def build_dataset(songs, batch_size, train=False, max_semitones=0, use_bridge=False, use_chords=True, seed=123):
    """Batches of ((encoder input, decoder input), decoder target) from prepare_songs output.

    train=False gives fixed windows, melody only and no transposition, cached, so the
    metric is comparable between runs. train=True draws new examples every epoch: one
    random key shift in [-max_semitones, max_semitones] per song, random windows and,
    with use_bridge, a second copy of each song with the BRIDGE track as the encoder input.
    use_chords=False drops the chord tokens from the encoder input.
    """
    spec = tf.TensorSpec([tk.WINDOWS_LENGTH], tf.float32)
    return _windows_dataset(
        songs, lambda song, source, semitones, rng: tk.prepared_to_examples(song, source, semitones, rng, use_chords),
        (spec, spec, spec), lambda mel, dec_in, dec_out: ((mel, dec_in), dec_out),
        batch_size, train, max_semitones, use_bridge, seed)


def build_compound_dataset(songs, batch_size, train=False, max_semitones=0, use_bridge=False, seed=123):
    """Like build_dataset, for compound.py steps.

    Each element is ((encoder, decoder input, target), {field name: target column}). The
    model takes the target as an input too: its output heads condition each field on the
    true values of the fields predicted before it (see compound_model).
    """
    n = len(cp.FIELDS)
    enc_spec = tf.TensorSpec([cp.ENCODER_LENGTH, n], tf.int32)
    dec_spec = tf.TensorSpec([cp.DECODER_LENGTH, n], tf.int32)
    return _windows_dataset(
        songs, cp.prepared_to_examples, (enc_spec, dec_spec, dec_spec),
        lambda enc, dec_in, target: ((enc, dec_in, target),
                                     {name: target[..., i] for i, name in enumerate(cp.FIELDS)}),
        batch_size, train, max_semitones, use_bridge, seed)


def _windows_dataset(songs, to_examples, signature, to_model, batch_size, train, max_semitones, use_bridge, seed):
    """Shared tf.data pipeline: to_examples(song, source, semitones, rng) gives aligned
    window arrays; to_model maps a batch of them to the (inputs, targets) Keras expects."""
    rng = np.random.default_rng(seed)  # created once: every epoch keeps drawing new keys and windows
    sources = ['melody', 'bridge'] if train and use_bridge else ['melody']

    def examples():
        for i in (rng.permutation(len(songs)) if train else range(len(songs))):
            semitones = int(rng.integers(-max_semitones, max_semitones + 1)) if train else 0
            for source in sources:
                yield from zip(*to_examples(songs[i], source, semitones, rng if train else None))

    ds = tf.data.Dataset.from_generator(examples, output_signature=signature)
    if train:
        ds = ds.shuffle(SHUFFLE_BUFFER, seed=seed, reshuffle_each_iteration=True)
    else:
        ds = ds.cache()
    ds = ds.batch(batch_size, drop_remainder=True)
    return ds.map(to_model, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
