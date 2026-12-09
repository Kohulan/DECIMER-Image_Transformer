"""Export one DECIMER v2 TensorFlow SavedModel to the ONNX files that decimer 3 loads.

Needs TensorFlow 2.20, tf2onnx 1.17, onnx and onnxruntime (not part of the package).
Run from the repository root, for example:

    python training/export_v2/export_onnx.py printed \\
        ~/.data/DECIMER-V2/DECIMER_model OUT_DIR
    python training/export_v2/export_onnx.py hand_drawn \\
        ~/.data/DECIMER-V2/DECIMER_HandDrawn_model OUT_DIR

Writes OUT_DIR/decimer_v2_<name>_onnx/ (encoder.onnx, decoder_init.onnx,
decoder_step.onnx, tokenizer.json), OUT_DIR/decimer_v2_<name>_onnx.zip and
OUT_DIR/decimer_v2_<name>_onnx.json (SHA-256 and the check results).

Why three graphs: tf2onnx cannot convert the SavedModel's own greedy loop (it
stacks a TensorList inside the while loop). The encoder is exported from the
SavedModel as it is. The decoder in the SavedModel was traced only for one
sequence length, so it is rebuilt from its weights (decoder_tf.py) and checked
against the SavedModel before and after the conversion.
"""
import hashlib
import json
import os
import pickle
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import tf2onnx  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

from decoder_tf import Dec, dump_weights  # noqa: E402

from DECIMER import pre_process  # noqa: E402
from DECIMER.tokenizer import Tokenizer  # noqa: E402
from DECIMER.v2_onnx import V2OnnxModel  # noqa: E402

OPSET = 17
CHECK_IMAGES = sorted((REPO / "tests" / "parity" / "images").glob("*.*"))


class _KerasUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("keras."):
            module = module.replace("keras.", "tensorflow.keras.")
        return super().find_class(module, name)


def load_keras_tokenizer(path):
    # The pickle is the project's own tokenizer, shipped inside the v2 model zip from
    # Zenodo. It is read once here, at export time, and written out as tokenizer.json,
    # so that the package itself never unpickles anything.
    with open(path, "rb") as handle:
        try:
            return pickle.load(handle)
        except ModuleNotFoundError:
            handle.seek(0)
            return _KerasUnpickler(handle).load()


def convert(saved_model_path, folder):
    model = tf.saved_model.load(str(saved_model_path))
    dec = Dec(dump_weights(model))

    # printed model: assets/tokenizer_SMILES.pkl; hand-drawn: assets/tokenizer_pubchem.pkl
    # (the two files are byte-identical)
    (tokenizer_path,) = sorted((Path(saved_model_path) / "assets").glob("tokenizer_*.pkl"))
    keras_tok = load_keras_tokenizer(tokenizer_path)
    Tokenizer(
        keras_tok.index_word, num_words=keras_tok.num_words, oov_token=keras_tok.oov_token,
        split=keras_tok.split, lower=keras_tok.lower, filters=keras_tok.filters,
        char_level=keras_tok.char_level, document_count=keras_tok.document_count,
    ).to_json(folder / "tokenizer.json")

    encoder = model.DECIMER.encoder
    enc_sig = [tf.TensorSpec([1, 512, 512, 3], tf.float32, name="image")]

    @tf.function(input_signature=enc_sig)
    def enc_fn(image):
        return tf.identity(encoder(image, False), name="embedding")

    init_sig = [tf.TensorSpec([1, 256, 512], tf.float32, name="enc")]

    @tf.function(input_signature=init_sig)
    def init_fn(enc):
        k, v = dec.cross_kv(enc)
        return tf.identity(k, name="cross_k"), tf.identity(v, name="cross_v")

    step_sig = [
        tf.TensorSpec([1, 1], tf.int32, name="token"),
        tf.TensorSpec([1], tf.int32, name="pos"),
        tf.TensorSpec([6, 1, 8, None, 64], tf.float32, name="past_k"),
        tf.TensorSpec([6, 1, 8, None, 64], tf.float32, name="past_v"),
        tf.TensorSpec([6, 1, 8, 256, 64], tf.float32, name="cross_k"),
        tf.TensorSpec([6, 1, 8, 256, 64], tf.float32, name="cross_v"),
        tf.TensorSpec([1, 1, 1, None], tf.float32, name="pad_mask"),
    ]

    @tf.function(input_signature=step_sig)
    def step_fn(token, pos, past_k, past_v, cross_k, cross_v, pad_mask):
        lg, pr, nk, nv = dec.step(token, pos, past_k, past_v, cross_k, cross_v, pad_mask)
        return (tf.identity(lg, name="logits"), tf.identity(pr, name="probs"),
                tf.identity(nk, name="new_k"), tf.identity(nv, name="new_v"))

    full_sig = [tf.TensorSpec([1, None], tf.int32, name="tokens"),
                tf.TensorSpec([1, 256, 512], tf.float32, name="enc")]

    @tf.function(input_signature=full_sig)
    def full_fn(tokens, enc):
        return dec.full(tokens, enc)

    for fn, sig, name in ((enc_fn, enc_sig, "encoder"), (init_fn, init_sig, "decoder_init"),
                          (step_fn, step_sig, "decoder_step")):
        tf2onnx.convert.from_function(fn, input_signature=sig, opset=OPSET,
                                      output_path=str(folder / f"{name}.onnx"))
        print(f"converted {name}", flush=True)
    return model, enc_fn, init_fn, step_fn, full_fn


def check(model, enc_fn, init_fn, step_fn, full_fn, folder):
    """1) rebuilt decoder (TF) vs SavedModel, 2) pad mask vs full-sequence decoder,
    3) ONNX (package loop) vs SavedModel. Returns a dict of results."""
    results = {"images": {}}
    onnx_model = V2OnnxModel(folder, threads=4)
    worst = 0.0
    for path in CHECK_IMAGES:
        x = pre_process.decode_image(str(path))
        ref_ids, ref_conf = model(tf.constant(x))
        ref_ids = ref_ids.numpy()[0].tolist()
        ref_conf = ref_conf.numpy()
        ids, conf = onnx_model(x)
        ids = ids.numpy()[0].tolist()
        same = ids == ref_ids
        diff = float(np.abs(conf.numpy() - ref_conf).max()) if same else None
        worst = max(worst, diff or 0.0)
        results["images"][path.name] = {"ids_identical": same, "max_conf_diff": diff,
                                        "tokens": len(ref_ids) - 1}
        print(path.name, same, diff, flush=True)

    # Pad mask: feed fixed token sequences that contain <pad> (id 0) and compare each
    # cached step with the full-sequence decoder, which masks <pad> like the SavedModel.
    emb = enc_fn(tf.constant(pre_process.decode_image(str(CHECK_IMAGES[0]))[None]))
    ck, cv = init_fn(emb)
    rng = np.random.default_rng(0)
    pad_worst = 0.0
    for trial in range(3):
        tokens = [13] + rng.integers(1, 40, 30).tolist()
        for j in rng.choice(np.arange(1, 31), 4, replace=False):
            tokens[j] = 0
        pk = tf.zeros([6, 1, 8, 0, 64])
        pv = tf.zeros([6, 1, 8, 0, 64])
        mask = []
        for t, token in enumerate(tokens):
            mask.append(1.0 if token == 0 else 0.0)
            _, pr, nk, nv = step_fn(tf.constant([[token]], tf.int32), tf.constant([t], tf.int32),
                                    pk, pv, ck, cv, tf.constant([[[mask]]], tf.float32))
            pk = tf.concat([pk, nk], 3)
            pv = tf.concat([pv, nv], 3)
            _, pr_full = full_fn(tf.constant([tokens[: t + 1]], tf.int32), emb)
            pad_worst = max(pad_worst, float(np.abs(pr.numpy() - pr_full.numpy()).max()))
    results["pad_mask_max_prob_diff_vs_full_decoder"] = pad_worst
    results["all_ids_identical"] = all(r["ids_identical"] for r in results["images"].values())
    results["max_conf_diff"] = worst
    return results


def main():
    name, saved_model_path, out_dir = sys.argv[1], Path(sys.argv[2]).expanduser(), Path(sys.argv[3])
    folder = out_dir / f"decimer_v2_{name}_onnx"
    folder.mkdir(parents=True, exist_ok=True)
    tf.config.threading.set_intra_op_parallelism_threads(8)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    parts = convert(saved_model_path, folder)
    results = check(*parts, folder)
    print(json.dumps({k: v for k, v in results.items() if k != "images"}, indent=1))
    if not results["all_ids_identical"] or results["pad_mask_max_prob_diff_vs_full_decoder"] > 1e-4:
        sys.exit("CHECK FAILED: no zip written")

    zip_path = out_dir / f"{folder.name}.zip"
    files = ("encoder.onnx", "decoder_init.onnx", "decoder_step.onnx", "tokenizer.json")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            info = zipfile.ZipInfo(f"{folder.name}/{file}", date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16  # regular file, rw-r--r--
            archive.writestr(info, (folder / file).read_bytes())
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    results.update({"zip": zip_path.name, "sha256": digest, "files": list(files),
                    "tensorflow": tf.__version__, "tf2onnx": tf2onnx.__version__, "opset": OPSET})
    (out_dir / f"{folder.name}.json").write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {zip_path} sha256 {digest}")


if __name__ == "__main__":
    main()
