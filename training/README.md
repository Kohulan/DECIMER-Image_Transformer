# Training and export scripts

These scripts trained the DECIMER 2 models and export the DECIMER 2 and DECIMER 3 models
to the files that `pip install decimer` downloads. They are not part of the pip package
(up to decimer 2.8.1 the DECIMER 2 code was in the `DECIMER/` package folder).

Every script:

- needs a source checkout with the `DECIMER` package importable (`pip install -e .` or
  `PYTHONPATH=.`); the export scripts put the repository on `sys.path` themselves;
- has a docstring at the top that says what it needs, how to run it and what it writes;
- should run with `PYTHONDONTWRITEBYTECODE=1`, so that no `__pycache__` is written.

## DECIMER 2 (TensorFlow)

Run these from this folder (or put it on `sys.path`) so that `decimer_v2_model` imports.
Paths to data, tokenizers and checkpoints are set inside each script.

- `decimer_v2_model/`: the v2 model definitions (`config.py`, `Efficient_Net_encoder.py`,
  `Transformer_decoder.py`, `efficientnetv2/`). Up to decimer 2.8.1 they were
  `DECIMER.config` etc.; since 3.0 the pip package has no TensorFlow code.
  `efficientnetv2/` is Google Research code (Apache 2.0), kept as it is.
  `predictor.py` builds the model from a training checkpoint and holds the greedy decoder
  that the two checkpoint scripts below share.
- `DECIMER_EfficinetNetV2_Transfomer_Trainer.py`: training on a TPU (also needs
  matplotlib).
- `Repack_model.py`: export a checkpoint as a SavedModel.
- `Predictor_usingCheckpoints.py`: predict with the training checkpoints
  (TensorFlow <= 2.10).
- `Utils/`: tokenizer and TFRecord creation.
- `export_v2/export_onnx.py`: export a v2 SavedModel to the ONNX files that decimer 3
  downloads (needs TensorFlow 2.20, tf2onnx 1.17, onnx, onnxruntime). It checks the
  result against the SavedModel and writes a zip with its SHA-256.

## DECIMER 3 (JAX checkpoints)

Both tools need the DECIMER_V3 source tree on `PYTHONPATH` (for `decimer3_jax`) and share
the building blocks in `export_v3/v3export.py`. Each checks its result against the JAX
model and writes a zip with its SHA-256 only if the check passes.

- `export_v3/export_onnx.py`: the ONNX model folder (encoder + one decoder step,
  `decimer3.json`). It always uses the accurate GroupNorm/LayerNorm. See
  `export_v3/README.md`.
- `export_torch/convert.py`: the PyTorch model folder (`model.safetensors`,
  `decimer3.json`) for `backend="torch"`. See `export_torch/README.md`.
- `export_v3/compare_folders.py`: token ids of two ONNX model folders on the same images.
