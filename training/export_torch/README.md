# Convert a DECIMER 3 checkpoint to the PyTorch backend

`convert.py` turns a decimer3_jax training checkpoint into the model folder that
`DECIMER/v3/torch_model.py` (`V3TorchModel`, `predict_SMILES(..., backend="torch")`) loads,
checks it against the JAX model, and packs it as a zip with its SHA-256. It is not part of
the pip package. It is the PyTorch counterpart of `training/export_v3/export_onnx.py`, and both use the
same building blocks in `training/export_v3/v3export.py` (config, params restore,
`decimer3.json`, JAX reference decode, check images, the check loop, zip and SHA-256).

## What it needs

- The DECIMER_V3 source tree on `PYTHONPATH` (it provides `decimer3_jax`). Nothing in it
  is changed.
- Python 3.11 with jax and jaxlib 0.10.2, flax 0.12.8, orbax-checkpoint 0.12.9 (to read
  the checkpoint and run the JAX reference), torch (CPU build; 2.16.0 used so far),
  safetensors (0.8.0), plus the DECIMER package requirements. onnxruntime only for
  `--compare-onnx`.
- The training run's `run_config.json`, its orbax checkpoint step folder (or a params
  `.npz` with flattened `a/b/c` keys), and its base vocabulary JSON.
- Normally the `decimer3.json` of the ONNX export of the same checkpoint
  (`--decimer3-json`), so that both backends use the same token list and the same
  post-processing rules. Its token list, special ids, decode limit and image size are
  checked against `--vocab` and `--run-config`. Without it, `decimer3.json` is built from
  `--postprocess`, `--m7-rules`, `--postprocess-note`, `--model-note` and
  `--checkpoint-label` exactly as `export_onnx.py` builds it.
- Check images: decimer3_jax benchmark tfrecords (`--check-tfrecord`) or image files
  (`--check-images`, package preprocessing).
- About 5 minutes on 12 cores.

Always run with `PYTHONDONTWRITEBYTECODE=1` (the script also sets
`sys.dont_write_bytecode`).

## Output

`OUT/<name>/` with

- `model.safetensors`: the 811 float32 tensors (211.07 M parameters) in the layout of
  `DECIMER/v3/_torch_net.py` (`DECIMER.v3.torch_model.flax_to_torch`: conv kernels
  `(kh, kw, cin, cout)` to `(cout, cin, kh, kw)`, dense kernels transposed, the q/k/v/out
  `DenseGeneral` kernels flattened over (heads, head dim), norm `scale` and `embedding`
  renamed to `weight`). The tied embedding is stored once. The safetensors metadata entry
  `decimer3_arch` holds the architecture as JSON (`convert.arch_from_cfg`), which the
  package reads to build the network; it holds no library versions, so the bytes depend
  only on the weights and the architecture.
- `decimer3.json`: a copy of `--decimer3-json` (or built as above).

Before anything is written, the converted names and shapes must equal the network's state
dict exactly. `arch_from_cfg` refuses configurations that `_torch_net.py` does not
implement (it implements the one architecture of the DECIMER 3 release models: EfficientNetV2
stem with multi-scale fusion, ViT with registers, 2D RoPE, QK-norm and LayerScale, the
decimer3 decoder without Mamba layers, no bond or coordinate head).

The built-in check runs `V3TorchModel` on the new folder and the JAX float32 greedy decode
(`v3export.jax_greedy`) on `--check-n` images (default 16). It fails unless every image
gets exactly the same token ids and the step-0 logits differ by at most `--max-logit-diff`
(default 0.01). With `--compare-onnx FOLDER` it also decodes the check images with that
ONNX folder and reports whether the ids agree (report only). A failed check exits with
code 1 and writes `OUT/<name>.check_failed.json` and no zip.

After a passing check the tool writes:

- `OUT/<name>.zip`: the folder `<name>/` with the 2 files, fixed date 2026-01-01 and
  mode 0644;
- `OUT/<name>.zip.sha256`;
- `OUT/<name>.json`: summary with the architecture, the check rows, sizes, versions and
  arguments.

## Commands used for the decimer 3.0 models

The default model (`model="v3"`, folder `decimer_v3_torch`, "DECIMER v3 open": checkpoint
m7_opentwin_us_rv3 step 853000):

```
A=/home/kohulan/DECIMER_v3_release_artifacts
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/kohulan/DECIMER_V3 JAX_PLATFORMS=cpu \
taskset -c 40-55 python training/export_torch/convert.py \
  --checkpoint $A/ckpt_m7_opentwin_us_rv3_853000/853000 \
  --run-config $A/ckpt_m7_opentwin_us_rv3_853000/run_config.json \
  --vocab $A/v3_onnx_dev/vocab_chembl37_mg4.json \
  --decimer3-json $A/v3_package_open_twin853/decimer_v3_onnx/decimer3.json \
  --out $A/torch_port/v3_torch_open_twin853 --name decimer_v3_torch \
  --check-tfrecord $A/bench_ref/tfr/test_trim_hand_drawn --check-n 16 \
  --compare-onnx $A/v3_package_open_twin853/decimer_v3_onnx
```

The non-commercial model (`model="v3-nc"`, folder `decimer_v3_nc_torch`, W(0.25), with
model 7's run_config):

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/kohulan/DECIMER_V3 JAX_PLATFORMS=cpu \
taskset -c 36-47 python training/export_torch/convert.py \
  --checkpoint $A/ckpt_v3_w025/1 \
  --run-config $A/ckpt_m7_v2all_us_rv3_853000/run_config.json \
  --vocab $A/v3_onnx_dev/vocab_chembl37_mg4.json \
  --decimer3-json $A/v3_package_nc_w025/decimer_v3_nc_onnx/decimer3.json \
  --out $A/torch_port/v3_torch_nc_w025 --name decimer_v3_nc_torch \
  --check-tfrecord $A/bench_ref/tfr/test_trim_hand_drawn --check-n 16 \
  --compare-onnx $A/v3_package_nc_w025/decimer_v3_nc_onnx
```

For a new checkpoint with the same architecture: first
export it to ONNX with `export_onnx.py`, then run the command above with the new
`--checkpoint`, `--run-config`, `--decimer3-json` and `--compare-onnx` (the new ONNX
folder), and put the new zip's SHA-256 into the `ModelSpec` in `DECIMER/decimer.py`.

## Precision notes

- GroupNorm and LayerNorm in `_torch_net.py` take two-pass statistics (mean with one
  correction pass, then the variance of the centred values), for the reason given in
  `training/export_v3/README.md` ("Why `accurate_norms` is mandatory"). Measured on 4
  check images of an earlier open checkpoint (OPEN 90, same architecture) against the same network in float64: the image memory is
  0.7-3e-6 (relative) off with two-pass norms, 4e-5-1.6e-4 with torch's native
  `F.group_norm` / `F.layer_norm`, and JAX float32 itself is 4e-5 off. The two-pass norms
  cost about 15 % of the encoder time.
- flax `padding="SAME"` at stride 2 on an even input pads one row and column at the bottom
  and right only; `_torch_net.Conv` reproduces that (`F.pad` then no padding).
- GELU is the tanh approximation (flax `nn.gelu`), all norms use eps 1e-6.

## When the bytes (and the SHA-256) change

The zip SHA-256 changes when the weights, the architecture metadata, or any text in
`decimer3.json` changes. The weights are written as float32 numpy arrays with
`safetensors.numpy`, so torch is not involved in the bytes. Measured for W(0.25): the
folder rebuilt from a params `.npz` (instead of the orbax checkpoint) gave the identical
`model.safetensors` and the identical zip SHA-256. A different safetensors version might
write a different header; compare the SHA-256 after any library update. The `ModelSpec`
in `DECIMER/decimer.py` must name the zip that is actually uploaded.

Results for the decimer 3.0 zips (16 check images each, torch 2.16.0+cpu, 4 threads):

| zip | SHA-256 | check | step-0 logit diff | same ids as ONNX |
|---|---|---|---|---|
| `decimer_v3_torch.zip` (open twin 853k), 785,611,611 bytes | `14738d98cd7a826325de7b5970fd7c19aab90764a83acf607b1eaf7186077cbe` | 16/16 | 4.96e-05 | 16/16 |
| `decimer_v3_nc_torch.zip` (W(0.25)), 785,348,196 bytes | `008f6dda5082d7ad6761755f7d16b945a2eff8ad5ef4a1aa4fb731403a279785` | 16/16 | 4.96e-05 | 16/16 |

The zips on Zenodo are these zips plus a `LICENSE` and a `README.md` in the model folder,
added after the conversion; the model files are unchanged. So the uploaded zips have other
SHA-256 values, and these are the values in `DECIMER/decimer.py`:
`decimer_v3_torch.zip` `21801872cb3950c23610b87d47879471e5ebef16dc2112e16e73a8130be1b4b4`,
`decimer_v3_nc_torch.zip` `2d1400da14c9581a9d9fa4ea3698477e968b57177a5ec056c4c0eac3a55e2e23`.
