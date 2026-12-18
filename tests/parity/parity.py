"""Parity harness: check that the current code predicts exactly what decimer 2.8.1 did.

For every image in tests/parity/images/ (and a few numpy-array inputs) it records:
- the SHA-256 of the preprocessed image tensor (pre_process.decode_image),
- the SMILES and the per-token confidence values of the printed-structure model,
- the SMILES and the per-token confidence values of the hand-drawn model,
- that predict_SMILES(model="v2") without confidence gives the same SMILES.

Confidence values are stored as exact float hex strings, so the default check is
bit-for-bit. The reference file golden_2.8.1.json was written with the unchanged
2.8.1 code (TensorFlow 2.20, CPU). Results depend on the runtime, Pillow and OpenCV
versions and on the CPU, so the bit-for-bit check is only valid on the machine and
environment that wrote the reference file.

With --tolerance, SMILES and confidence tokens must still be identical, but each
confidence value may differ by up to the given amount, and a different preprocess
SHA-256 is only a warning. Use it for a different runtime (ONNX Runtime) or machine.

--backend tf runs the DECIMER 2 models on TensorFlow (the original SavedModels,
pip install decimer[tf]), which is the environment of golden_2.8.1.json: there the
default bit-for-bit check applies. --backend onnx (default) needs --tolerance.

Usage (from the repository root):
    python tests/parity/parity.py --tolerance 1e-4   # ONNX Runtime, tolerance mode
    python tests/parity/parity.py --backend tf       # TensorFlow, bit-for-bit
    python tests/parity/parity.py --write FILE       # write a new reference file
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

import PIL  # noqa: E402
try:  # TensorFlow is optional: decimer 3 runs without it.
    import tensorflow as tf  # noqa: E402
except ImportError:
    tf = None

import DECIMER  # noqa: E402
from DECIMER import pre_process  # noqa: E402
from DECIMER import predict_SMILES  # noqa: E402

GOLDEN = HERE / "golden_2.8.1.json"

# Intended changes since 2.8.1. Each entry: (case, key) -> check(expected, actual).
# A cut-off prediction (no end token, issue #127) lost its last confidence value
# in 2.8.1; now every predicted token keeps its value. The old values must be an
# exact prefix and exactly one value is added.
def _kept_last_token(expected, actual, tolerance=None):
    """An output cut at the maximum length now keeps its last token (one more entry);
    the entries before it are unchanged (within tolerance, if one is given)."""
    if actual is None or len(actual) != len(expected) + 1:
        return False
    if tolerance is None:
        return actual[: len(expected)] == expected
    return _confidence_close(expected, actual[: len(expected)], tolerance) is None


INTENDED_CHANGES = {
    ("rdkit_long_peptide.png", "hand_drawn_confidence"): _kept_last_token,
}


def inputs():
    """Yield (case name, image input) in a fixed order."""
    for path in sorted((HERE / "images").iterdir()):
        yield path.name, str(path)
    caffeine = Image.open(HERE / "images" / "caffeine.png")
    yield "numpy_rgb:caffeine", np.asarray(caffeine.convert("RGB"))
    yield "numpy_gray:caffeine", np.asarray(caffeine.convert("L"))
    yield "numpy_rgba:aspirin_transparent", np.asarray(
        Image.open(HERE / "images" / "rdkit_aspirin_transparent.png").convert("RGBA")
    )


def exact(values):
    return [[token, float(np.float32(value)).hex()] for token, value in values]


def run(backend="onnx"):
    results = {}
    for name, image in inputs():
        start = time.time()
        tensor = pre_process.decode_image(image)
        array = np.asarray(tensor)
        record = {
            "preprocess_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
            "preprocess_shape": list(array.shape),
            "preprocess_dtype": str(array.dtype),
        }
        for model, hand_drawn in (("printed", False), ("hand_drawn", True)):
            smiles, confidence = predict_SMILES(
                image, confidence=True, hand_drawn=hand_drawn, backend=backend
            )
            record[f"{model}_smiles"] = smiles
            record[f"{model}_confidence"] = exact(confidence)
        record["printed_plain_smiles_equal"] = (
            predict_SMILES(image, model="v2", backend=backend) == record["printed_smiles"]
        )
        results[name] = record
        print(
            f"{name}: {time.time() - start:.1f} s  {record['printed_smiles'][:70]}",
            flush=True,
        )
    return results


def environment():
    return {
        "decimer": DECIMER.__version__,
        "python": platform.python_version(),
        "tensorflow": tf.__version__ if tf is not None else None,
        "pillow": PIL.__version__,
        "numpy": np.__version__,
        "machine": platform.machine(),
    }


def _confidence_close(expected, actual, tolerance):
    """Same tokens, and each value within tolerance. Returns a message or None."""
    if actual is None or len(expected) != len(actual):
        return f"length {len(expected)} != {None if actual is None else len(actual)}"
    worst = 0.0
    for (token_e, value_e), (token_a, value_a) in zip(expected, actual):
        if token_e != token_a:
            return f"token {token_e!r} != {token_a!r}"
        worst = max(worst, abs(float.fromhex(value_e) - float.fromhex(value_a)))
    if worst > tolerance:
        return f"max confidence difference {worst:.3g} > {tolerance:g}"
    return None


def compare(golden, results, tolerance=None):
    failures = []
    if set(golden) != set(results):
        failures.append(
            f"case names differ: missing {sorted(set(golden) - set(results))}, "
            f"extra {sorted(set(results) - set(golden))}"
        )
    for name in sorted(set(golden) & set(results)):
        for key, expected in golden[name].items():
            actual = results[name].get(key)
            intended = INTENDED_CHANGES.get((name, key))
            if intended is not None and intended(expected, actual, tolerance):
                print(f"intended change: {name} / {key}")
                continue
            if tolerance is not None and key.endswith("_confidence"):
                problem = _confidence_close(expected, actual, tolerance)
                if problem:
                    failures.append(f"{name} / {key}: {problem}")
                continue
            if tolerance is not None and key == "preprocess_sha256":
                if actual != expected:
                    print(f"WARNING: {name}: preprocess SHA-256 differs")
                continue
            if actual != expected:
                failures.append(f"{name} / {key}: expected {expected!r}, got {actual!r}")
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", metavar="FILE", help="write a reference file")
    parser.add_argument("--golden", default=str(GOLDEN), help="reference file")
    parser.add_argument("--tolerance", type=float, default=None,
                        help="allowed confidence difference (default: bit-for-bit)")
    parser.add_argument("--backend", choices=("onnx", "tf"), default="onnx",
                        help="runtime of the DECIMER 2 models (default onnx)")
    args = parser.parse_args()

    results = run(args.backend)
    if args.write:
        data = {"environment": environment(), "cases": results}
        Path(args.write).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print(f"wrote {len(results)} cases to {args.write}")
        return 0

    golden = json.loads(Path(args.golden).read_text())
    expected_env = dict(golden["environment"])
    actual_env = environment()
    expected_env.pop("decimer", None)
    actual_env.pop("decimer", None)
    if expected_env != actual_env:
        print(f"WARNING: environment differs from the reference:\n"
              f"  reference: {expected_env}\n  now:       {actual_env}")
    failures = compare(golden["cases"], results, args.tolerance)
    for failure in failures:
        print("PARITY FAIL:", failure)
    print(
        f"PARITY {'FAILED' if failures else 'OK'}: {len(results)} cases, "
        f"{len(failures)} differences"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
