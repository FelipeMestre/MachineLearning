"""Encoder-decoder Transformer for melody -> piano accompaniment, plus masked loss/metric."""
import tensorflow as tf

from tokenization import PADDING_TOKEN


class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, vocab_size, max_len, d_model):
        super().__init__()
        self.token_emb = tf.keras.layers.Embedding(vocab_size, d_model, mask_zero=True)
        self.pos_emb = tf.keras.layers.Embedding(max_len, d_model)

    def call(self, x):
        length = tf.shape(x)[1]
        positions = tf.range(length)
        token_ids = tf.cast(x, tf.int32)
        return self.token_emb(token_ids) + self.pos_emb(positions)


def make_padding_mask(tokens):
    tokens = tf.cast(tokens, tf.float32)
    mask = tf.not_equal(tokens, PADDING_TOKEN)   # [B, T] bool
    return tf.expand_dims(mask, axis=1)


class EncoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, dropout=0.1):
        super().__init__()
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads
        )
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(dff, activation="relu"),
            tf.keras.layers.Dense(d_model),
        ])
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.drop2 = tf.keras.layers.Dropout(dropout)

    def call(self, x, training=None, mask=None):
        attn = self.mha(x, x, attention_mask=mask)
        x = self.ln1(x + self.drop1(attn, training=training))
        ffn = self.ffn(x)
        x = self.ln2(x + self.drop2(ffn, training=training))
        return x


class DecoderLayer(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads, dff, dropout=0.1):
        super().__init__()
        self.self_mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads
        )
        self.cross_mha = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=d_model // num_heads
        )
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(dff, activation="relu"),
            tf.keras.layers.Dense(d_model),
        ])
        self.ln1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ln2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ln3 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = tf.keras.layers.Dropout(dropout)
        self.drop2 = tf.keras.layers.Dropout(dropout)
        self.drop3 = tf.keras.layers.Dropout(dropout)

    def call(self, x, enc_out, training=None, dec_mask=None, enc_mask=None):
        attn1 = self.self_mha(
            x, x, attention_mask=dec_mask, use_causal_mask=True
        )
        x = self.ln1(x + self.drop1(attn1, training=training))

        attn2 = self.cross_mha(
            x, enc_out, attention_mask=enc_mask
        )
        x = self.ln2(x + self.drop2(attn2, training=training))

        ffn = self.ffn(x)
        x = self.ln3(x + self.drop3(ffn, training=training))
        return x


def build_transformer(vocab_size, max_len, d_model=128, num_heads=4, dff=512, num_layers=2, dropout=0.1):
    enc_in = tf.keras.Input(shape=(None,), dtype=tf.float32, name="melody")
    dec_in = tf.keras.Input(shape=(None,), dtype=tf.float32, name="decoder_in")

    enc_mask = tf.keras.layers.Lambda(make_padding_mask)(enc_in)
    dec_mask = tf.keras.layers.Lambda(make_padding_mask)(dec_in)

    enc_x = PositionalEmbedding(vocab_size, max_len, d_model)(enc_in)
    for _ in range(num_layers):
        enc_x = EncoderLayer(d_model, num_heads, dff, dropout)(enc_x, mask=enc_mask)

    dec_x = PositionalEmbedding(vocab_size, max_len, d_model)(dec_in)
    for _ in range(num_layers):
        dec_x = DecoderLayer(d_model, num_heads, dff, dropout)(
            dec_x, enc_x, dec_mask=dec_mask, enc_mask=enc_mask
        )

    # float32 logits keep the softmax/loss stable under a mixed_float16 policy
    logits = tf.keras.layers.Dense(vocab_size, dtype="float32")(dec_x)
    return tf.keras.Model([enc_in, dec_in], logits)


_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction="none")


def masked_loss(y_true, y_pred):
    y_true_int = tf.cast(y_true, tf.int32)
    mask = tf.cast(tf.cast(y_true, tf.float32) != PADDING_TOKEN, tf.float32)
    loss = _loss_fn(y_true_int, y_pred) * mask
    return tf.reduce_sum(loss) / tf.reduce_sum(mask)


def masked_accuracy(y_true, y_pred):
    y_true_int = tf.cast(y_true, tf.int32)
    preds = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    mask = tf.cast(tf.cast(y_true, tf.float32) != PADDING_TOKEN, tf.float32)
    match = tf.cast(tf.equal(y_true_int, preds), tf.float32) * mask
    return tf.reduce_sum(match) / tf.reduce_sum(mask)
