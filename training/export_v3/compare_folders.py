"""Compare two DECIMER 3 ONNX model folders: token ids and text of DECIMER.v3.model.V3OnnxModel on the same images.

    PYTHONDONTWRITEBYTECODE=1 python training/export_v3/compare_folders.py FOLDER_A FOLDER_B \\
        (--check-tfrecord DIR | --check-images DIR) [--check-n 16] [--threads 4]

Needs only the DECIMER package requirements (no jax, no DECIMER_V3). Exit code 1 if any image differs.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import v3export as vx  # noqa: E402
from DECIMER.v3.model import V3OnnxModel  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder_a", help="first ONNX model folder")
    ap.add_argument("folder_b", help="second ONNX model folder")
    chk = ap.add_mutually_exclusive_group(required=True)
    chk.add_argument("--check-tfrecord", help="folder of benchmark *.tfrecord files (decimer3_jax image records)")
    chk.add_argument("--check-images", help="folder of image files (package preprocessing: trim_image)")
    ap.add_argument("--check-n", type=int, default=16, help="number of check images")
    ap.add_argument("--threads", type=int, default=4, help="onnxruntime threads")
    a = ap.parse_args(argv)
    ma, mb = V3OnnxModel(a.folder_a, threads=a.threads), V3OnnxModel(a.folder_b, threads=a.threads)
    for key in ("tokens", "pad_id", "start_id", "end_id", "coord_block_first_id", "max_decode_steps"):
        if ma.config[key] != mb.config[key]:
            print(f"decimer3.json differs in {key}")
    size = ma.config.get("image_size", 512)
    inputs = (vx.tfrecord_inputs(a.check_tfrecord, a.check_n, size) if a.check_tfrecord
              else vx.image_inputs(a.check_images, a.check_n))
    same = 0
    for name, x in inputs:
        ia, ib = ma.decode_ids(x[0]), mb.decode_ids(x[0])
        ok = bool(np.array_equal(ia, ib))
        same += ok
        print(json.dumps({"image": name, "same_ids": ok, "tokens": len(ia), "text": ma.text(ia)}, ensure_ascii=False))
    print(f"SAME IDS {same}/{len(inputs)}")
    return 0 if same == len(inputs) else 1


if __name__ == "__main__":
    sys.exit(main())
