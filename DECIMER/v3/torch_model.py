"""The DECIMER 3 model on PyTorch: the optional backend of predict_SMILES(backend="torch").

Needs torch and safetensors (pip install decimer[torch]); they are imported only when
a V3TorchModel is created. The network itself is in DECIMER.v3._torch_net.

A model folder holds:
- model.safetensors: the weights in PyTorch layout (converted from the decimer3_jax
  checkpoint by training/export_torch/convert.py); its metadata entry
  "decimer3_arch" is the architecture as JSON (ARCH_KEYS);
- decimer3.json: the same file as in the ONNX model folder of that checkpoint (token
  list, special token ids, decode limit, post-processing rules).

V3TorchModel has the interface of V3OnnxModel, so DECIMER.v3.pipeline uses either.
The greedy loop is the same: start with <start>, argmax over the real vocabulary,
stop after <end> or after max_steps tokens; float32 throughout, batch 1.

Device: the device argument, else DECIMER_DEVICE ("cpu", "cuda", "cuda:1", ...),
else "auto": the first CUDA GPU if torch sees one, else the CPU.
"""
import contextlib
import json
import os
from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np

from DECIMER import runtime
from DECIMER.v3.model import V3ModelBase

WEIGHTS_FILE = "model.safetensors"
ARCH_METADATA = "decimer3_arch"
ARCH_FORMAT = "decimer3-torch-1"
# The fields of the "decimer3_arch" metadata (see training/export_torch/convert.py).
ARCH_KEYS = (
    "format", "image_size", "stem_channels", "group_size", "cnn_stages",
    "enc_width", "enc_depth", "enc_heads", "enc_mlp_dim", "enc_qk_norm", "registers",
    "rope2d_base", "dec_width", "dec_depth", "dec_heads", "dec_mlp_dim", "dec_qk_norm",
    "rope_base", "vocab_padded", "max_len",
)
DEVICE_ENV = "DECIMER_DEVICE"
INSTALL_HINT = "The PyTorch backend of DECIMER needs torch and safetensors: pip install decimer[torch]"


def import_torch():
    """torch, or an ImportError that says how to install it."""
    try:
        import safetensors  # noqa: F401
        import torch
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error
    return torch


def resolve_device(device: Optional[str] = None):
    """The torch.device to run on: the argument, else DECIMER_DEVICE, else "auto"
    (CUDA if available, else CPU). A CUDA device that torch cannot use is an error."""
    torch = import_torch()
    name = (device or os.environ.get(DEVICE_ENV) or "auto").strip().lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        chosen = torch.device(name)
    except RuntimeError as error:
        raise ValueError(f"{DEVICE_ENV}: unknown torch device {name!r}") from error
    if chosen.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device {name!r} was asked for, but this torch build sees no CUDA GPU")
    return chosen


def flax_to_torch(flat: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """decimer3_jax params, flattened with "a/b/c" keys -> the state dict of
    _torch_net.Decimer3 (float32 numpy arrays). Pure numpy.

    - Conv kernel (kh, kw, cin, cout) -> weight (cout, cin, kh, kw)
    - Dense kernel (in, out) -> weight (out, in)
    - DenseGeneral q/k/v kernel (in, heads, hd) -> weight (heads * hd, in), bias
      (heads, hd) -> (heads * hd); "out" kernel (heads, hd, out) -> (out, heads * hd)
    - norm "scale" and embedding "embedding" -> "weight"; the rest keeps its name.
    """
    out = {}
    for key, value in flat.items():
        parts = key.split("/")
        leaf = parts[-1]
        value = np.asarray(value, np.float32)
        if leaf == "kernel":
            if value.ndim == 4:
                value = value.transpose(3, 2, 0, 1)
            elif value.ndim == 3 and parts[-2] == "out":
                value = value.reshape(-1, value.shape[-1]).T
            elif value.ndim == 3:
                value = value.reshape(value.shape[0], -1).T
            elif value.ndim == 2:
                value = value.T
            else:
                raise ValueError(f"unexpected kernel {key} {value.shape}")
            leaf = "weight"
        elif leaf in ("scale", "embedding"):
            leaf = "weight"
        elif leaf == "bias":
            value = value.reshape(-1)
        name = ".".join(parts[:-1] + [leaf])
        if name in out:
            raise ValueError(f"two parameters map to {name}")
        out[name] = np.ascontiguousarray(value)
    return out


def read_arch(path) -> dict:
    """The architecture stored in the metadata of a model.safetensors file."""
    import_torch()
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        meta = handle.metadata() or {}
    if ARCH_METADATA not in meta:
        raise ValueError(f"{path} has no {ARCH_METADATA!r} metadata: not a DECIMER 3 torch model")
    arch = json.loads(meta[ARCH_METADATA])
    if arch.get("format") != ARCH_FORMAT:
        raise ValueError(f"{path}: model format {arch.get('format')!r}, this version of decimer "
                         f"reads {ARCH_FORMAT!r}")
    missing = [k for k in ARCH_KEYS if k not in arch]
    if missing:
        raise ValueError(f"{path}: architecture without {missing}")
    return arch


def build_network(arch: dict):
    """An uninitialised _torch_net.Decimer3 for an architecture dict."""
    import_torch()
    from DECIMER.v3._torch_net import Decimer3

    return Decimer3(arch)


class V3TorchModel(V3ModelBase):
    """DECIMER 3 on PyTorch: model input (512, 512, 3) float32 in [-1, 1] -> record text.

    threads: torch.set_num_threads (default: DECIMER_NUM_THREADS, else at most 4). This
    is a setting of the whole process, so it also applies to other torch code in it.
    device: see resolve_device (default: DECIMER_DEVICE, else CUDA if available).
    """

    def __init__(self, folder, threads: Optional[int] = None, device: Optional[str] = None):
        torch = import_torch()
        from safetensors.torch import load_file

        super().__init__(folder)
        torch.set_num_threads(runtime.num_threads(threads))
        path = self.folder / WEIGHTS_FILE
        self.arch = read_arch(path)
        if self.arch["image_size"] != self.config.get("image_size", self.arch["image_size"]):
            raise ValueError(f"{path}: image size {self.arch['image_size']}, decimer3.json says "
                             f"{self.config['image_size']}")
        if self.max_steps > self.arch["max_len"]:
            raise ValueError(f"{path}: RoPE table for {self.arch['max_len']} positions, decimer3.json "
                             f"decodes {self.max_steps}")
        net = build_network(self.arch)
        net.load_state_dict(load_file(str(path)), strict=True)
        self.device = resolve_device(device)
        self.net = net.to(self.device).eval()
        self._torch = torch

    def _encode(self, model_input: np.ndarray):
        """KV caches of the decoder for one model input, on self.device."""
        image = np.asarray(model_input, dtype=np.float32)
        if image.ndim == 3:
            image = image[None]
        x = self._torch.from_numpy(np.ascontiguousarray(image)).permute(0, 3, 1, 2)
        with self._no_tf32_convolutions():
            return self.net.dec.init_cache(self.net.img(x.to(self.device)), self.max_steps)

    def _no_tf32_convolutions(self):
        """On CUDA, run the convolutions in full float32. cuDNN uses TF32 for them on
        A100 and newer GPUs by default, and on the 5,088 hand-drawn images that
        changed 5 predictions. Only the cuDNN switches of this call change; the
        caller's settings come back afterwards."""
        if self.device.type != "cuda":
            return contextlib.nullcontext()
        cudnn = self._torch.backends.cudnn
        return cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                           deterministic=cudnn.deterministic, allow_tf32=False)

    def decode_ids(self, model_input: np.ndarray) -> np.ndarray:
        """Greedy token ids for one model input; ends with <end> unless cut off."""
        torch = self._torch
        ids = []
        with torch.inference_mode():
            caches = self._encode(model_input)
            dec = self.net.dec
            token = torch.tensor([self.start_id], dtype=torch.long, device=self.device)
            for pos in range(self.max_steps):
                logits = dec.step(token, pos, caches)
                # torch.argmax, like np.argmax, returns the first id of a tie
                nxt = int(torch.argmax(logits[0, :self.vocab_size]))
                ids.append(nxt)
                if nxt == self.end_id:
                    break
                token[0] = nxt
        return np.array(ids, np.int32)

    def step_function(self, model_input: np.ndarray):
        """The steps of decode_ids() for decode_with_block(): same caches, same step;
        returns the logits row of each step as float32 numpy (np.argmax and torch.argmax
        both take the first id of a tie, so the greedy choices are the same)."""
        torch = self._torch
        with torch.inference_mode():
            caches = self._encode(model_input)
        dec = self.net.dec

        def step(tok: int, pos: int) -> np.ndarray:
            with torch.inference_mode():
                token = torch.tensor([tok], dtype=torch.long, device=self.device)
                return dec.step(token, pos, caches)[0].float().cpu().numpy()

        return step

    def step0_logits(self, model_input: np.ndarray) -> np.ndarray:
        """The logits of the first decode step (after <start>), all padded ids; for checks."""
        torch = self._torch
        with torch.inference_mode():
            caches = self._encode(model_input)
            token = torch.tensor([self.start_id], dtype=torch.long, device=self.device)
            return self.net.dec.step(token, 0, caches)[0].cpu().numpy().copy()
