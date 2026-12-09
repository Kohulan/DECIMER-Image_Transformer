# Training and export scripts

These scripts were used to train the DECIMER 2 models and to export them as the
TensorFlow SavedModels that `pip install decimer` downloads. They are not part of the
pip package (up to decimer 2.8.1 they were in the `DECIMER/` package folder).

They need TensorFlow, a source checkout with the `DECIMER` package importable
(`pip install -e .` or `PYTHONPATH=.`), and extra packages such as `matplotlib`.
Run them from this folder (or put it on `sys.path`) so that `decimer_v2_model` imports.
Paths to data, tokenizers and checkpoints are set inside each script.

- `decimer_v2_model/`: the v2 model definitions (`config.py`, `Efficient_Net_encoder.py`,
  `Transformer_decoder.py`, `efficientnetv2/`). Up to decimer 2.8.1 they were
  `DECIMER.config` etc.; since 3.0 the pip package has no TensorFlow code.
- `export_v2/export_onnx.py`: export a v2 SavedModel to the ONNX files that decimer 3
  downloads (needs TensorFlow 2.20, tf2onnx 1.17, onnx, onnxruntime). It checks the
  result against the SavedModel and writes a zip with its SHA-256.
- `export_v3/export_onnx.py`: export a DECIMER 3 checkpoint (JAX/Flax, from the DECIMER_V3
  code) to the ONNX model folder that decimer 3 downloads (encoder + one decoder step,
  decimer3.json). It always uses the accurate GroupNorm/LayerNorm, checks the ONNX ids
  against the JAX decode and writes the zip with its SHA-256. See `export_v3/README.md`.

- `DECIMER_EfficinetNetV2_Transfomer_Trainer.py`: training on TPU
- `Repack_model.py`: export a checkpoint as a SavedModel
- `Predictor_usingCheckpoints.py`: predict with the training checkpoints (TensorFlow <= 2.10)
- `Utils/`: tokenizer and TFRecord creation
