"""POP909 download, train/val/test split and tf.data input pipeline."""
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pretty_midi
import tensorflow as tf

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


def load_beats(midi_path):
    """(beat times in seconds, indices of the beats that start a bar) from the song's beat_midi.txt.

    Its columns are time, a 2-beat flag and a downbeat flag; bars follow the last one.
    """
    beats = np.loadtxt(Path(midi_path).parent / 'beat_midi.txt', ndmin=2)
    return beats[:, 0], np.flatnonzero(beats[:, 2] == 1)


def load_song(midi_path):
    """MELODY and PIANO notes of a song (the BRIDGE sub-melody is not used)."""
    midi_file = pretty_midi.PrettyMIDI(str(midi_path))
    notes = {'MELODY': [], 'PIANO': []}
    for instrument in midi_file.instruments:
        if instrument.name in notes:
            notes[instrument.name].extend(instrument.notes)
    return notes['MELODY'], notes['PIANO']


def _parse_to_examples(path, semitones):
    def _py(path_bytes, t):
        midi_path = path_bytes.numpy().decode('utf-8')
        return tk.song_to_examples(*load_song(midi_path), *load_beats(midi_path), int(t.numpy()))

    tensors = tf.py_function(_py, [path, semitones], [tf.float32] * 3)
    for tensor in tensors:
        tensor.set_shape([None, tk.WINDOWS_LENGTH])
    return tuple(tensors)  # a list would be stacked into one tensor by from_tensor_slices


def build_dataset(midi_files, batch_size, shuffle=False, seed=123,
                  use_key_transposition=False, max_semitones=None, cache=True):
    """Batches of ((melody, decoder_input), decoder_target)."""
    if use_key_transposition:
        # max_semitones caps the shifts: the full piano range can mean ~40 copies per song
        pairs = [(path, t) for path in midi_files
                 for t in tk.all_transpositions(pretty_midi.PrettyMIDI(path))
                 if max_semitones is None or abs(t) <= max_semitones]
    else:
        pairs = [(path, 0) for path in midi_files]

    paths, semitones = zip(*pairs)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(semitones)))

    ds = ds.interleave(
        lambda p, t: tf.data.Dataset.from_tensor_slices(_parse_to_examples(p, t)),
        cycle_length=tf.data.AUTOTUNE,
        block_length=1,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=False
    )

    # Cache the parsed examples, then shuffle: caching after the shuffle would
    # replay the same batches every epoch.
    if cache:
        ds = ds.cache()
    if shuffle:
        ds = ds.shuffle(buffer_size=SHUFFLE_BUFFER, seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size, drop_remainder=True)
    ds = ds.map(lambda mel, dec_in, dec_out: ((mel, dec_in), dec_out),
                num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    return ds
