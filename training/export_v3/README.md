# Export a DECIMER 3 checkpoint to ONNX

`export_onnx.py` turns a decimer3_jax training checkpoint into the model folder that
`DECIMER/v3/model.py` (`V3OnnxModel`) loads, checks it against the JAX model, and packs
it as a zip with its SHA-256. It is not part of the pip package.

Files:

- `export_onnx.py`: the command line tool (export, check, zip).
- `v3export.py`: the building blocks (config, params restore, `decimer3.json`,
  `accurate_norms`, the exported functions, the JAX reference decode, check images, the
  shared command-line options, the check loop, zip and SHA-256). `training/export_torch/convert.py`
  uses them too.
- `compare_folders.py`: token ids of two model folders on the same images (only needs
  the package requirements).

## What it needs

- The DECIMER_V3 source tree on `PYTHONPATH` (it provides `decimer3_jax`: the config
  presets, the flax model and the coordinate-block tokens). Nothing in it is changed.
- Python 3.11 with jax and jaxlib 0.10.2, flax 0.12.8, orbax-checkpoint 0.12.9,
  jax2onnx 0.19.2, onnx 1.23.2 and onnxruntime 1.32.0 (the versions used so far), plus
  the DECIMER package requirements (pillow, pillow-heif, pystow, rdkit). TensorFlow
  is not needed.
- The training run's `run_config.json`, its orbax checkpoint step folder (or a params
  `.npz` with flattened `a/b/c` keys), and its base vocabulary JSON (mg4 for model 7).
- Check images: a folder of decimer3_jax benchmark tfrecords (`--check-tfrecord`), or a
  folder of image files that go through the package preprocessing (`--check-images`,
  `DECIMER.v3.prep.trim_image` + `to_model_input`).
- About 5 minutes on 8 cores (export 20 s, the rest is the checkpoint restore, the JAX
  compile and the check).

Always run with `PYTHONDONTWRITEBYTECODE=1` (the scripts also set
`sys.dont_write_bytecode`), so that no `__pycache__` is written into DECIMER_V3 or here.

## Output

`OUT/<name>/` with `encoder.onnx`, `encoder.onnx.data`, `step.onnx`, `step.onnx.data` and
`decimer3.json`:

- token list = the base vocabulary + `decimer3_jax.coordtext.TOKENS`, as
  `data.load_vocab` builds it with `data.coord_tokens=True`;
- special ids taken from that list;
- `coord_block_first_id` = size of the base vocabulary (`train.coord_base`);
- `max_decode_steps` = `cfg.data.seq_len` (512), the limit `evaluate.py` decodes to;
- `image_size`, the post-processing rules (`--postprocess`), with `m7` the m7 rules to apply
  (`--m7-rules`, required with `m7`, in `DECIMER.v3.postfix_m7.ORDER` order) and the notes.

The graphs are float32 with batch 1 and a 512-slot key/value cache. `--fp16` stores the
weights as float16 instead (graph inputs and outputs stay float32), and that folder must
pass the same check.

The built-in check runs `V3OnnxModel` on the new folder and the JAX float32 greedy decode
(stock flax model, the `train.greedy_decode` step body, batch 1) on `--check-n` images
(default 16). It fails unless every image gets exactly the same token ids and the step-0
logits differ by at most `--max-logit-diff` (default 0.01; measured about 1e-4). A failed
check exits with code 1 and writes `OUT/<name>.check_failed.json` and no zip.

After a passing check the tool writes:

- `OUT/<name>.zip`: the folder `<name>/` with the 5 files, fixed date 2026-01-01 and
  mode 0644;
- `OUT/<name>.zip.sha256`;
- `OUT/<name>.json`: summary with the check rows, sizes, versions and arguments.

## Commands used for the decimer 3.0 models

The default model (`model="v3"`, folder `decimer_v3_onnx`, "DECIMER v3 open": checkpoint
m7_opentwin_us_rv3 step 853000, openly licensed data only, MIT):

```
cd DECIMER-Image_Transformer
A=/home/kohulan/DECIMER_v3_release_artifacts
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/kohulan/DECIMER_V3 JAX_PLATFORMS=cpu \
taskset -c 40-55 python training/export_v3/export_onnx.py \
  --checkpoint $A/ckpt_m7_opentwin_us_rv3_853000/853000 \
  --run-config $A/ckpt_m7_opentwin_us_rv3_853000/run_config.json \
  --vocab $A/v3_onnx_dev/vocab_chembl37_mg4.json \
  --out $A/v3_package_open_twin853 --name decimer_v3_onnx \
  --postprocess hybrid_c,p2 \
  --postprocess-note "as the cluster clean-up run analysis/pilot8/readout/finals/t7/twin_853000/hybC_p2 (hybrid C + P2, no m7 rules)" \
  --model-note "DECIMER 3 open model (model=\"v3\", the default): m7_opentwin_us_rv3 step 853000, trained on openly licensed data only. MIT licence." \
  --checkpoint-label "m7_opentwin_us_rv3 step 853000" \
  --check-tfrecord $A/bench_ref/tfr/test_trim_hand_drawn --check-n 16
```

It passed the check (16/16 images, step-0 logit diff 5.34e-05); zip SHA-256
`3328be29ae095e247acb30df855233818b614c502aa45814ea68b51b5979513f`. It replaces the earlier
stand-in default (OPEN 90, m7_open90_rv3 step 575000, with the 5 m7 rules), which is not released.

The zips on Zenodo are the exported zips plus a `LICENSE` and a `README.md` in the model
folder, added after the export; the model files are unchanged. So the uploaded zips have other
SHA-256 values, and these are the values in `DECIMER/decimer.py`:
`decimer_v3_onnx.zip` `a2f41d2c36d32ac319f400c92f7e4e4a13bf8293cd80f5f061acd68fd3d0a33f`,
`decimer_v3_nc_onnx.zip` `7f34a652ddd0d241ec7377ad8bbc488a5fd9d662c734e5ab370a1dcc91267a57`.

The non-commercial model (`model="v3-nc"`, folder `decimer_v3_nc_onnx`): the release weight mix
W(0.25) = 0.75 x model 7 (m7_v2all_us_rv3 step 853000) + 0.25 x M7F (hdc8b_m7f_us step 50000).
It has the architecture of model 7, so it uses model 7's run_config:

```
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/kohulan/DECIMER_V3 JAX_PLATFORMS=cpu \
taskset -c 8-15 python training/export_v3/export_onnx.py \
  --checkpoint $A/ckpt_v3_w025/1 \
  --run-config $A/ckpt_m7_v2all_us_rv3_853000/run_config.json \
  --vocab $A/v3_onnx_dev/vocab_chembl37_mg4.json \
  --out $A/v3_package_nc_w025 --name decimer_v3_nc_onnx \
  --postprocess hybrid_c,p2 \
  --postprocess-note "as the cluster clean-up run analysis/pilot8/readout/finals/r2/r2w025full/hybC_p2 (hybrid C + P2, no m7 rules)" \
  --model-note "DECIMER 3 non-commercial model (model=\"v3-nc\"), release W(0.25) = 0.75 x model 7 (m7_v2all_us_rv3 step 853000) + 0.25 x M7F (hdc8b_m7f_us step 50000), weight mix. Its training data includes a CC BY-NC-SA dataset: see the licence of the model download." \
  --checkpoint-label "v3_w025 (0.75 m7_v2all_us_rv3@853000 + 0.25 hdc8b_m7f_us@50000)" \
  --check-tfrecord $A/bench_ref/tfr/test_trim_hand_drawn --check-n 16
```

Both passed the check (16/16 images, step-0 logit diff 5.34e-05 for each model). The earlier
non-commercial export of model 7 alone (step 853000) is replaced by W(0.25).

To compare a new export with an earlier folder:

```
PYTHONDONTWRITEBYTECODE=1 python training/export_v3/compare_folders.py \
  $A/v3_package/decimer_v3_onnx $A/v3_package_export/decimer_v3_onnx \
  --check-tfrecord $A/bench_ref/tfr/test_trim_hand_drawn --check-n 16
```

## Why `accurate_norms` is mandatory

jax2onnx lowers flax's `GroupNorm` and `LayerNorm` to one `ReduceMean` over all reduced
axes and uses flax's default "fast" variance, E[x²] − E[x]². In onnxruntime's float32
`ReduceMean` this loses precision when a group's mean is much larger than its spread.
White image backgrounds cause exactly that, and a stage-1 GroupNorm group in the
EfficientNet stem has 256·256·8 = 524k values.

- With the real 853k weights the stock export was 0.2–1.7 % off in the encoder, and the
  first-step logits were 0.02–0.04 off.
- Exporting with the two-pass variance alone still left 0.07 %.
- With random weights (the first feasibility test) the problem does not show.

`accurate_norms` replaces both norms during the export with plain-jnp versions. They have
the same parameters and the same maths, but the means are taken one axis at a time (with
one correction pass) and the variance is two-pass. With it the ONNX encoder is 5e-7
(relative) from a float64 JAX reference, closer than JAX float32 itself (3.5e-5).

The tool has no option to turn this off.

## jax2onnx appends to an existing `.data` file

If `encoder.onnx.data` or `step.onnx.data` already exists, jax2onnx appends the new
weights to it instead of replacing it. The model still loads, because the offsets point to
the new bytes, but the file doubles in size. `export_onnx.py` therefore deletes the 5 model
files, the zip, its `.sha256`, the summary and any `.check_failed.json` of the same name
before it exports.

## When the bytes (and the SHA-256) change

Measured for the 853k model:

- **Same tool, same library versions: the ONNX files are reproduced byte for byte.** Two
  exports with this tool, one from the orbax checkpoint and one from a params `.npz`, gave
  identical `encoder.onnx`, `encoder.onnx.data`, `step.onnx` and `step.onnx.data`.
- **Against the earlier development export** (`v3_package/decimer_v3_onnx`, made with a
  different script), only `encoder.onnx.data` was identical:
  - `encoder.onnx` and `step.onnx` differed (node and value names);
  - `step.onnx.data` was 4,325,376 bytes smaller here, exactly one copy of the tied
    1408 × 768 embedding. Guess: that script passed numpy params, while this tool passes
    jax arrays, which lets jax2onnx store the twice-used embedding once.
  - Both folders give the same token ids on the 16 check images.

So the zip SHA-256 changes whenever any of these change: the exporter code, the jax,
flax or jax2onnx version, or any text in `decimer3.json` (notes, rules). The `ModelSpec`
in `DECIMER/runtime.py` must name the zip that is actually uploaded. Use
`compare_folders.py` to check that two exports decode the same.
