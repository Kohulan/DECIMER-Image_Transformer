# Training and export scripts

These scripts were used to train the DECIMER 2 models and to export them as the
TensorFlow SavedModels that `pip install decimer` downloads. They are not part of the
pip package (up to decimer 2.8.1 they were in the `DECIMER/` package folder).

They need a source checkout with the `DECIMER` package importable
(`pip install -e .` or `PYTHONPATH=.`), and extra packages such as `matplotlib`.
Paths to data, tokenizers and checkpoints are set inside each script.

- `DECIMER_EfficinetNetV2_Transfomer_Trainer.py`: training on TPU
- `Repack_model.py`: export a checkpoint as a SavedModel
- `Predictor_usingCheckpoints.py`: predict with the training checkpoints (TensorFlow <= 2.10)
- `Utils/`: tokenizer and TFRecord creation
