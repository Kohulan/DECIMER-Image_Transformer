"""Export helper (needs TensorFlow; not part of the pip package).

Pure-TF rebuild of DECIMER/Transformer_decoder.py:Decoder (inference only), from weights
dumped out of the v2 SavedModel. Positional encodings copied verbatim from the repo.
LayerNorm written as in the saved graph (moments + batchnorm formula, eps 1e-6)."""
import numpy as np
import tensorflow as tf

D, H, DEPTH, NL = 512, 8, 64, 6


def get_angles(pos, i, d_model):
    angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates


def positional_encoding_1d(position, d_model):
    angle_rads = get_angles(np.arange(position)[:, np.newaxis], np.arange(d_model)[np.newaxis, :], d_model)
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    return angle_rads[np.newaxis, ...].astype(np.float32)


def positional_encoding_2d(row, col, d_model):
    row_pos = np.repeat(np.arange(row), col)[:, np.newaxis]
    col_pos = np.repeat(np.expand_dims(np.arange(col), 0), row, axis=0).reshape(-1, 1)
    angle_rads_row = get_angles(row_pos, np.arange(d_model // 2)[np.newaxis, :], d_model // 2)
    angle_rads_col = get_angles(col_pos, np.arange(d_model // 2)[np.newaxis, :], d_model // 2)
    angle_rads_row[:, 0::2] = np.sin(angle_rads_row[:, 0::2])
    angle_rads_row[:, 1::2] = np.cos(angle_rads_row[:, 1::2])
    angle_rads_col[:, 0::2] = np.sin(angle_rads_col[:, 0::2])
    angle_rads_col[:, 1::2] = np.cos(angle_rads_col[:, 1::2])
    return np.concatenate([angle_rads_row, angle_rads_col], axis=1)[np.newaxis, ...].astype(np.float32)


def dump_weights(m):
    """Weights by attribute path of the restored SavedModel object."""
    t = m.DECIMER.transformer
    w = {"emb": t.embedding.embeddings.numpy(), "final.k": t.final_layer.kernel.numpy(), "final.b": t.final_layer.bias.numpy()}
    for i in range(NL):
        L = t.dec_layers[i]
        for a in ("mha1", "mha2"):
            for d in ("wq", "wk", "wv", "dense"):
                o = getattr(getattr(L, a), d)
                w[f"L{i}.{a}.{d}.k"] = o.kernel.numpy()
                w[f"L{i}.{a}.{d}.b"] = o.bias.numpy()
        for j in (0, 1):
            o = getattr(L.ffn, f"layer_with_weights-{j}")
            w[f"L{i}.ffn{j}.k"] = o.kernel.numpy()
            w[f"L{i}.ffn{j}.b"] = o.bias.numpy()
        for j in (1, 2, 3):
            o = getattr(L, f"layernorm{j}")
            w[f"L{i}.ln{j}.g"] = o.gamma.numpy()
            w[f"L{i}.ln{j}.b"] = o.beta.numpy()
    return w


class Dec:
    def __init__(self, w, max_len=302):
        # numpy; tf.constant() is created inside the traced fn so weights become ONNX initializers
        self.wn = dict(w)
        self.pe1n = positional_encoding_1d(max_len, D)
        self.pe2n = positional_encoding_2d(16, 16, D)
        self.V = w["final.k"].shape[1]

    def c(self, k):
        return tf.constant(self.wn[k])

    def dense(self, x, name):  # x (..., in); Keras Dense on rank-3 = tensordot
        return tf.tensordot(x, self.c(name + ".k"), axes=[[-1], [0]]) + self.c(name + ".b")

    def ln(self, x, name):
        mean = tf.reduce_mean(x, axis=-1, keepdims=True)
        var = tf.reduce_mean(tf.math.squared_difference(x, mean), axis=-1, keepdims=True)
        inv = tf.math.rsqrt(var + 1e-6) * self.c(name + ".g")
        return x * inv + (self.c(name + ".b") - mean * inv)

    @staticmethod
    def split(x):  # (1, T, 512) -> (1, 8, T, 64)
        return tf.transpose(tf.reshape(x, (1, -1, H, DEPTH)), [0, 2, 1, 3])

    @staticmethod
    def attend(q, k, v, mask=None):
        s = tf.matmul(q, k, transpose_b=True) / tf.math.sqrt(tf.constant(float(DEPTH)))
        if mask is not None:
            s += mask * -1e9
        o = tf.matmul(tf.nn.softmax(s, axis=-1), v)
        return tf.reshape(tf.transpose(o, [0, 2, 1, 3]), (1, -1, D))

    def head(self, x_last):
        logits = tf.matmul(x_last, self.c("final.k")) + self.c("final.b")
        return logits, tf.nn.softmax(logits, axis=-1)

    # ---- full sequence, no cache: literal equivalent of the SavedModel loop body
    def full(self, tokens, enc):
        T = tf.shape(tokens)[1]
        look = 1.0 - tf.linalg.band_part(tf.ones((T, T)), -1, 0)
        pad = tf.cast(tf.equal(tokens, 0), tf.float32)[:, None, None, :]
        mask = tf.maximum(pad, look)
        dec_pos = tf.constant(self.pe1n)[:, :T, :]
        x = tf.gather(self.c("emb"), tokens) * tf.math.sqrt(tf.constant(float(D)))
        for i in range(NL):
            p = f"L{i}."
            q = self.dense(x, p + "mha1.wq") + dec_pos
            k = self.dense(x, p + "mha1.wk") + dec_pos
            v = self.dense(x, p + "mha1.wv")
            a = self.dense(self.attend(self.split(q), self.split(k), self.split(v), mask), p + "mha1.dense")
            o1 = self.ln(a + x, p + "ln1")
            q = self.dense(o1, p + "mha2.wq") + dec_pos
            k = self.dense(enc, p + "mha2.wk") + tf.constant(self.pe2n)
            v = self.dense(enc, p + "mha2.wv")
            a = self.dense(self.attend(self.split(q), self.split(k), self.split(v)), p + "mha2.dense")
            o2 = self.ln(a + o1, p + "ln2")
            f = self.dense(tf.nn.relu(self.dense(o2, p + "ffn0")), p + "ffn1")
            x = self.ln(f + o2, p + "ln3")
        return self.head(x[:, -1, :])

    # ---- KV cache
    def cross_kv(self, enc):  # -> (6,1,8,256,64) x2
        ks, vs = [], []
        for i in range(NL):
            ks.append(self.split(self.dense(enc, f"L{i}.mha2.wk") + tf.constant(self.pe2n)))
            vs.append(self.split(self.dense(enc, f"L{i}.mha2.wv")))
        return tf.stack(ks), tf.stack(vs)

    def step(self, token, pos, past_k, past_v, ck, cv, pad_mask):
        """token (1,1) int32, pos (1,) int32, past_k/v (6,1,8,P,64), ck/cv (6,1,8,256,64),
        pad_mask (1,1,1,P+1) float32: 1.0 where the token at that position is <pad> (id 0),
        as the pad mask of the full-sequence decoder. All zeros adds -0.0: no change.
        Returns logits, probs (1,V), new_k/new_v (6,1,8,1,64)."""
        dec_pos = tf.gather(tf.constant(self.pe1n)[0], pos)[None]  # (1,1,512)
        x = tf.gather(self.c("emb"), token) * tf.math.sqrt(tf.constant(float(D)))
        nks, nvs = [], []
        for i in range(NL):
            p = f"L{i}."
            q = self.dense(x, p + "mha1.wq") + dec_pos
            kn = self.split(self.dense(x, p + "mha1.wk") + dec_pos)
            vn = self.split(self.dense(x, p + "mha1.wv"))
            nks.append(kn)
            nvs.append(vn)
            k = tf.concat([past_k[i], kn], axis=2)
            v = tf.concat([past_v[i], vn], axis=2)
            a = self.dense(self.attend(self.split(q), k, v, pad_mask), p + "mha1.dense")
            o1 = self.ln(a + x, p + "ln1")
            q = self.dense(o1, p + "mha2.wq") + dec_pos
            a = self.dense(self.attend(self.split(q), ck[i], cv[i]), p + "mha2.dense")
            o2 = self.ln(a + o1, p + "ln2")
            f = self.dense(tf.nn.relu(self.dense(o2, p + "ffn0")), p + "ffn1")
            x = self.ln(f + o2, p + "ln3")
        logits, probs = self.head(x[:, -1, :])
        return logits, probs, tf.stack(nks), tf.stack(nvs)
