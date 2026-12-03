"""Checks for generation.sample_decode. Run with `pytest` or `python test_generation.py`."""
import numpy as np
import tensorflow as tf

import generation
from tokenization import END_OF_SENTENCE, START_OF_SENTENCE, VOCABULARY_SIZE


def _fake_model(favourite_tokens, steps_before_end):
    """Equal logits for favourite_tokens, END_OF_SENTENCE once the sequence is long enough."""
    def model(inputs, training=False):
        dec = inputs[1]
        logits = np.full((1, dec.shape[1], VOCABULARY_SIZE), -1e9, dtype=np.float32)
        if dec.shape[1] > steps_before_end:
            logits[:, -1, int(END_OF_SENTENCE)] = 0.0
        else:
            logits[:, -1, favourite_tokens] = 0.0
        return tf.constant(logits)
    return model


def test_samples_only_among_the_top_k_and_stops_at_end_token():
    tf.random.set_seed(0)
    mel = tf.zeros([1, 8])
    tokens = generation.sample_decode(_fake_model([7, 9], steps_before_end=50), mel,
                                      max_len=1024, top_k=2)[0].numpy().astype(int)

    assert tokens[0] == START_OF_SENTENCE and tokens[-1] == END_OF_SENTENCE
    assert len(tokens) == 52
    body = set(tokens[1:-1])
    assert body <= {7, 9}
    assert body == {7, 9}  # it samples, unlike greedy decoding


def test_stops_at_max_len():
    tokens = generation.sample_decode(_fake_model([7], steps_before_end=10_000), tf.zeros([1, 8]),
                                      max_len=16, top_k=1)
    assert tokens.shape == (1, 16)


if __name__ == '__main__':
    test_samples_only_among_the_top_k_and_stops_at_end_token()
    test_stops_at_max_len()
    print('ok')
