<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kohulan/DECIMER-Image_Transformer/master/docs/_static/decimer_title_dark.svg">
    <img src="https://raw.githubusercontent.com/Kohulan/DECIMER-Image_Transformer/master/docs/_static/decimer_title_light.svg" alt="DECIMER" width="860">
  </picture>
</p>

<h3 align="center">Deep learning for chemical image recognition</h3>

<p align="center">
  An image-to-text Transformer (convolutional stem + Vision Transformer encoder, Transformer decoder)<br>
  that reads a picture of a chemical structure and writes it as SMILES or CXSMILES.
</p>

<p align="center">
  <a href="https://pypi.org/project/decimer/"><img src="https://img.shields.io/pypi/v/decimer?style=flat-square&label=PyPI&labelColor=1b1e25&color=e31823" alt="PyPI"></a>
  <a href="https://pypi.org/project/decimer/"><img src="https://img.shields.io/badge/Python-3.11%2B-e31823?style=flat-square&labelColor=1b1e25" alt="Python 3.11+"></a>
  <a href="https://onnxruntime.ai"><img src="https://img.shields.io/badge/runs_on-ONNX_Runtime_(CPU)-e31823?style=flat-square&labelColor=1b1e25" alt="Runs on ONNX Runtime (CPU)"></a>
  <a href="https://github.com/Kohulan/DECIMER-Image_Transformer/blob/master/LICENSE"><img src="https://img.shields.io/badge/code-MIT-e31823?style=flat-square&labelColor=1b1e25" alt="Code licence: MIT"></a>
  <a href="https://decimer-image-transformer.readthedocs.io/en/latest/"><img src="https://img.shields.io/readthedocs/decimer-image-transformer?style=flat-square&label=docs&labelColor=1b1e25&color=e31823" alt="Documentation"></a>
  <a href="https://zenodo.org/badge/latestdoi/293572361"><img src="https://img.shields.io/badge/DOI-Zenodo-e31823?style=flat-square&labelColor=1b1e25" alt="DOI on Zenodo"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#how-decimer-3-works">How it works</a> ·
  <a href="#citation">Citation</a> ·
  <a href="https://decimer.ai">decimer.ai</a>
</p>

---

DECIMER (Deep lEarning for Chemical ImagE Recognition) turns an image of a chemical structure into a
machine-readable string. Give it a printed or a hand-drawn structure; it gives you SMILES, or CXSMILES with
R-group labels. Version 3 brings a new model, DECIMER 3, with the same one-line API as before. It runs on a
normal CPU with ONNX Runtime: no TensorFlow, no GPU, no OpenCV.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Kohulan/DECIMER-Image_Transformer/master/docs/_static/how_it_works_dark.svg">
    <img src="https://raw.githubusercontent.com/Kohulan/DECIMER-Image_Transformer/master/docs/_static/how_it_works_light.svg" alt="How DECIMER works: the image is cleaned up and scaled to 512 × 512 pixels, a convolutional stem and Vision Transformer encode it, a Transformer decoder writes the structure token by token, and RDKit rules give the final SMILES." width="860">
  </picture>
</p>

## Install

```bash
pip install decimer
```

This installs the default backend, ONNX Runtime, which runs every model on the CPU. Two backends are optional:

```bash
pip install "decimer[torch]"   # PyTorch, for DECIMER 3, on the CPU or an NVIDIA GPU
pip install "decimer[tf]"      # TensorFlow, for the DECIMER 2 models as in decimer 2.x
```

Python 3.11 or newer. The model files are not in the pip package: they are downloaded from Zenodo the first
time they are needed (see "Model files and offline use" below).

## Quick start

```python
from DECIMER import predict_SMILES

SMILES = predict_SMILES("path/to/structure.png")
print(SMILES)
```

The same from the command line:

```shell
decimer structure.png
decimer structure.png --output cxsmiles
decimer structure.png --hand-drawn --model v2 --no-postprocess
decimer structure.png --backend torch
decimer structure.png --coordinates > structure.mol
decimer structure.png --no-second-look
```

### Options

All options are keywords with defaults, so code written for decimer 2.x keeps working.

| Option | Values | What it does |
|---|---|---|
| `model` | `"auto"` (default), `"v3"`, `"v3-nc"`, `"v2"` | Which model reads the image. See [Models](#models). |
| `output` | `"smiles"` (default), `"cxsmiles"` | CXSMILES keeps R-group labels and other extensions in the `\|...\|` field. Plain SMILES writes R-group atoms as `*`. |
| `postprocess` | `True` (default), `False` | DECIMER 3 only. Runs the model's RDKit rules: a second preprocessing pass when the first prediction needs it, and abbreviations written out as atoms. |
| `second_look` | `True` (default), `False` | DECIMER 3 only. Reads the image again when one reading may not be enough. `False` is faster and gives the predictions of decimer 3.0. See [Second look](#second-look). |
| `hand_drawn` | `False` (default), `True` | Kept for decimer 2.x code. DECIMER 3 reads hand-drawn structures too; with `model="v2"` it selects the DECIMER 2 hand-drawn model. |
| `backend` | `"onnx"` (default), `"torch"`, `"tf"` | How the model runs. `"torch"` runs DECIMER 3 on PyTorch and gives the same predictions as ONNX Runtime. It uses an NVIDIA GPU if PyTorch finds one (see `DECIMER_DEVICE`). `"tf"` runs the DECIMER 2 models on TensorFlow, as decimer 2.8.1 did. Other combinations raise a `ValueError`. |
| `coordinates` | `False` (default), `True` | DECIMER 3 only. Also returns 2D atom coordinates read from the image, as a result object instead of a string. See [Atom coordinates](#atom-coordinates). |
| `confidence` | `False` (default), `True` | Deprecated. Returns per-token confidence values from the DECIMER 2 model, with a `DeprecationWarning`. DECIMER 3 gives no confidence values. |

```python
predict_SMILES("structure.png", output="cxsmiles")   # DECIMER 3, CXSMILES
predict_SMILES("structure.png", model="v2")          # DECIMER 2, as in decimer 2.x
predict_SMILES("structure.png", backend="torch")     # DECIMER 3 on PyTorch
```

### Atom coordinates

DECIMER 3 can also say where each atom is in the drawing. With `coordinates=True`, the model writes a
coordinate block after the SMILES, and `predict_SMILES` returns a `DecimerResult`:

```python
result = predict_SMILES("structure.png", coordinates=True)
result.smiles             # the same string as predict_SMILES("structure.png")
result.molblock           # a MOL block with 2D coordinates (y axis up), or None if RDKit cannot read the prediction
result.coordinate_source  # "image", "image + generated" or "generated"
result.atom_sources       # "image" or "generated", one per atom of the MOL block
```

- `"image"`: every atom has a position from the image that passed the geometry checks (bond lengths, no
  atoms on top of each other). The checks catch gross errors; they do not prove that a position is right.
- `"image + generated"`: the atoms that passed the checks keep their image positions; RDKit places the others
  around them.
- `"generated"`: RDKit lays out the whole molecule.

The SMILES does not change. The call takes a little longer, because the model writes the extra block. It works
with `model="auto"`, `"v3"` and `"v3-nc"` on both `backend="onnx"` and `backend="torch"`. With DECIMER 2,
`confidence=True` or `backend="tf"` it raises a `ValueError`. On the command line, `--coordinates` prints only
the MOL block.

### Second look

One reading is enough for most images. DECIMER 3 reads the image again in two cases, and keeps the best reading:

- **Text stands next to the drawing**, such as a compound number or a name. The model can take it for a second
  small molecule. The image is read once more without the text. Real parts such as HCl or Na⁺ are kept when the
  model is sure of them.
- **The model is not sure.** Two more versions of the image are read, and the three readings vote.

Exact match on the complete benchmark sets, in percent:

| Set (images) | Default model, decimer 3.0 | Default model, second look | `"v3-nc"`, decimer 3.0 | `"v3-nc"`, second look |
|---|---|---|---|---|
| JPO (450) | 81.8 | 89.1 | 90.2 | 91.6 |
| Hand-drawn (5,088) | 78.0 | 81.1 | 83.0 | 84.2 |
| Mean of 8 printed sets (74,670) | 90.1 | 91.3 | 91.8 | 92.0 |

The rules were designed on 2,672 of these images and then tested once on others. Printed sets need 1.1 to 1.4
readings per image on average. JPO, ACS and hand-drawn images need about 2, and one image needs at most 6.
`second_look=False` switches it off, and so does `postprocess=False`. The predictions are then those of decimer
3.0, except for images with a dark or strongly coloured background, which 3.0 often turned into a blank picture.

## Models

| `model=` | Model | Training data | Licence of the model weights |
|---|---|---|---|
| `"auto"`, `"v3"` | DECIMER 3 (default) | openly licensed data only | MIT |
| `"v3-nc"` | DECIMER 3, non-commercial | also includes MolParser-7M | non-commercial, CC BY-NC-SA 4.0 |
| `"v2"` | DECIMER 2 | as in decimer 2.x | CC BY 4.0 |

The default model was trained on openly licensed data only: ChEMBL and PubChem molecules drawn by our
rendering pipeline in many styles (including ChemDraw-like, handwriting-font, abbreviated and R-group drawings),
plus openly licensed real-image sets (USPTO patent images, Stereo-200K, MarkushGrapher data and the AdaptMol
training set). The `"v3-nc"` model also learned from MolParser-7M (CC BY-NC-SA 4.0). It is more accurate, it is
a separate download, and it is used only when you ask for it. Check its licence before you use it in a
commercial setting. The package code itself is MIT licensed.

## How DECIMER 3 works

DECIMER 3 is an image-to-text Transformer. A convolutional stem and a 12-layer Vision Transformer
(width 768, 12 attention heads) encode a 512 × 512 pixel image. A 12-layer Transformer decoder of the same
width then writes the structure as CXSMILES, one token at a time. The model was written in JAX/Flax and
trained from random initialisation on Google Cloud TPUs; no pretrained image encoder was used.

By default the package runs the exported model with ONNX Runtime on the CPU. The optional PyTorch backend
runs the same model, converted from the same checkpoint, on the CPU or on an NVIDIA GPU. Before the model, the image is trimmed,
turned to greyscale and scaled to 512 × 512 pixels. If there is text next to the drawing, or the model is not
sure, the image is read again ([Second look](#second-look)). After it, RDKit-based rules check the result
(`postprocess=True`), and the package returns SMILES or CXSMILES, as you asked.

<details>
<summary><b>Model files and offline use</b></summary>
<br>

`import DECIMER` does not download or load anything. The first `predict_SMILES(...)` call downloads the
DECIMER 3 model (a zip of about 790 MB) if it is missing, loads it and keeps it in memory; later calls reuse it.

- The `"v3-nc"` model (about 790 MB) is downloaded only when you use it.
- The PyTorch backend has its own model files (about 790 MB for each DECIMER 3 model), downloaded only for
  `backend="torch"`.
- The DECIMER 2 models (about 290 MB each) are downloaded only for `model="v2"` or `confidence=True`.
  The DECIMER 2 hand-drawn model also needs the printed one, which holds the shared tokenizer.
- To pay for the download and the loading at a time of your choosing (at server start, or when you build an
  image), call `load_models()` once. `load_models(hand_drawn=True, v2=True)` also loads the DECIMER 2 models.

```python
import DECIMER

DECIMER.load_models()  # optional: download if missing and load now
SMILES = DECIMER.predict_SMILES("path/to/structure.png")
```

The models are stored in `$PYSTOW_HOME/DECIMER-V3/` (`~/.data/DECIMER-V3/` by default). `PYSTOW_HOME` is read
when the models are first needed. Each download is checked against its SHA-256 checksum. A directory that
already holds `decimer_v3_onnx/` (and, for the other models, `decimer_v3_nc_onnx/`, `decimer_v2_printed_onnx/`
and `decimer_v2_hand_drawn_onnx/`; for PyTorch, `decimer_v3_torch/` and `decimer_v3_nc_torch/`) is used as it is, without network access, so an image with pre-installed
models works offline.

| Variable | Effect |
|---|---|
| `PYSTOW_HOME` | Root folder for the model files (`$PYSTOW_HOME/DECIMER-V3/`). |
| `DECIMER_MODEL_DIR` | A directory with the model folders. It is used as it is and never downloaded into. |
| `DECIMER_NUM_THREADS` | CPU threads for each model. Default: the number of CPUs, at most 4. |
| `DECIMER_DEVICE` | Device of the PyTorch backend: `cpu`, `cuda` or `cuda:1`. Default: the first NVIDIA GPU that PyTorch finds (with a CUDA build of PyTorch), else the CPU. It is read when the model is first loaded. |

With `backend="tf"`, the DECIMER 2 SavedModels are stored where decimer 2.x stored them
(`$PYSTOW_HOME/DECIMER-V2/`), so models that decimer 2.x already downloaded are used again.

```bash
export PYSTOW_HOME=/opt/decimer-models   # contains DECIMER-V3/decimer_v3_onnx/encoder.onnx, ...
```

</details>

<details>
<summary><b>Upgrading from decimer 2.x</b></summary>
<br>

- Same function, same arguments, same return type. The predictions come from the new model.
- To keep the old predictions, pass `model="v2"`. To run them on TensorFlow as decimer 2.8.1 did, install
  `decimer[tf]` and also pass `backend="tf"`. You can also stay on decimer 2.8.x (`pip install "decimer<3"`).
- Python 3.11 or newer is needed.
- TensorFlow is no longer installed by default (it is the optional `decimer[tf]` backend).
- Removed from the package: OpenCV and the TensorFlow model code (`DECIMER.config`,
  `DECIMER.Efficient_Net_encoder`, `DECIMER.Transformer_decoder`, `DECIMER.efficientnetv2`). That code is now in
  [`training/decimer_v2_model/`](https://github.com/Kohulan/DECIMER-Image_Transformer/tree/master/training/decimer_v2_model).
- The DECIMER 2 models now run on ONNX Runtime too, and their outputs still have `.numpy()`.
- `import DECIMER` no longer sets `CUDA_VISIBLE_DEVICES` or `TF_CPP_MIN_LOG_LEVEL`.
- `pre_process.decode_image()` returns a numpy array (it returned a `tf.Tensor`).
- The old module names (`from DECIMER.decimer import tokenizer, DECIMER_V2, DECIMER_Hand_drawn`) still work.

</details>

<details>
<summary><b>Training and export</b></summary>
<br>

The [`training/`](https://github.com/Kohulan/DECIMER-Image_Transformer/tree/master/training) folder is not part
of the pip package.

- [`training/export_v3/`](https://github.com/Kohulan/DECIMER-Image_Transformer/tree/master/training/export_v3):
  exports a DECIMER 3 checkpoint (JAX/Flax) to the ONNX model folder that the package downloads, and checks the
  result token by token against the JAX model.
- [`training/export_torch/`](https://github.com/Kohulan/DECIMER-Image_Transformer/tree/master/training/export_torch):
  converts a DECIMER 3 checkpoint to the PyTorch model folder, and checks it token by token against the JAX model.
- [`training/export_v2/`](https://github.com/Kohulan/DECIMER-Image_Transformer/tree/master/training/export_v2):
  the same for the DECIMER 2 models.
- `training/decimer_v2_model/` and the scripts next to it: the TensorFlow training code of DECIMER 2.

The JAX training code of DECIMER 3 will be published with the DECIMER 3 paper.

</details>

## Citation

If DECIMER helps your research, please cite:

1. Rajan, K., et al. "DECIMER.ai - An open platform for automated optical chemical structure identification,
   segmentation and recognition in scientific publications." *Nat. Commun.* 14, 5045 (2023).
2. Rajan, K., et al. "DECIMER 1.0: deep learning for chemical image recognition using transformers."
   *J. Cheminform.* 13, 61 (2021).
3. Rajan, K., et al. "Advancements in hand-drawn chemical structure recognition through an enhanced DECIMER
   architecture." *J. Cheminform.* 16, 78 (2024).

## Acknowledgements

Model training was supported with Cloud TPUs from Google's TPU Research Cloud (TRC).

<p align="center">
  <img src="https://user-images.githubusercontent.com/30716951/220350828-913e6645-6a0a-403c-bcb8-160d061d4606.png" alt="TPU Research Cloud" width="260">
</p>

---

<p align="center">
  <a href="https://cheminf.uni-jena.de">
    <img src="https://github.com/Kohulan/DECIMER-Image-to-SMILES/blob/master/assets/CheminfGit.png?raw=true" alt="Natural Products Cheminformatics Research Group" width="360">
  </a>
</p>

<p align="center">
  Made by <a href="https://kohulanr.com">Kohulan Rajan</a> in the
  <a href="https://cheminf.uni-jena.de">Natural Products Cheminformatics Research Group</a> (Steinbeck group)<br>
  Institute for Inorganic and Analytical Chemistry, Friedrich Schiller University Jena, Germany<br>
  © 2021–2026 Kohulan Rajan · code MIT licensed
</p>

<details>
<summary>Project activity</summary>
<br>

[![Star History Chart](https://api.star-history.com/svg?repos=Kohulan/DECIMER-Image_Transformer&type=Date)](https://star-history.com/#Kohulan/DECIMER-Image_Transformer&Date)

![Repobeats](https://repobeats.axiom.co/api/embed/bf532b7ac0d34137bdea8fbb82986828f86de065.svg "Repobeats analytics image")

</details>
