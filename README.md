<div align="center">

# 🧪 DECIMER Image Transformer 🖼️

### Deep Learning for Chemical Image Recognition using Efficient-Net V2 + Transformer

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/Kohulan/DECIMER-Image_Transformer/blob/master/docs/_static/decimer_title_dark.svg?raw=true">
    <img src="https://github.com/Kohulan/DECIMER-Image_Transformer/blob/master/docs/_static/decimer_title_light.svg?raw=true" alt="DECIMER Logo" width="800">
  </picture>
</p>

[![License](https://img.shields.io/badge/License-MIT%202.0-blue.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg?style=for-the-badge)](https://GitHub.com/Kohulan/DECIMER-Image_Transformer/graphs/commit-activity)
[![GitHub issues](https://img.shields.io/github/issues/Kohulan/DECIMER-Image_Transformer.svg?style=for-the-badge)](https://GitHub.com/Kohulan/DECIMER-Image_Transformer/issues/)
[![GitHub contributors](https://img.shields.io/github/contributors/Kohulan/DECIMER-Image_Transformer.svg?style=for-the-badge)](https://GitHub.com/Kohulan/DECIMER-Image_Transformer/graphs/contributors/)
[![onnxruntime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED.svg?style=for-the-badge&logo=onnx)](https://onnxruntime.ai)
[![Model Card](https://img.shields.io/badge/Model_Card-DECIMER-9cf.svg?style=for-the-badge)](https://zenodo.org/records/8300489)
[![DOI](https://zenodo.org/badge/293572361.svg)](https://zenodo.org/badge/latestdoi/293572361)
[![Documentation Status](https://readthedocs.org/projects/decimer-image-transformer/badge/?version=latest&style=for-the-badge)](https://decimer-image-transformer.readthedocs.io/en/latest/?badge=latest)
[![GitHub release](https://img.shields.io/github/release/Kohulan/DECIMER-Image_Transformer.svg?style=for-the-badge)](https://GitHub.com/Kohulan/DECIMER-Image_Transformer/releases/)
[![PyPI version fury.io](https://badge.fury.io/py/decimer.svg?style=for-the-badge)](https://pypi.python.org/pypi/decimer/)

</div>

---

## 📚 Table of Contents

- [📝 Abstract](#-abstract)
- [💡 Method and Model Changes](#-method-and-model-changes)
- [⚙️ Installation](#️-installation)
- [🚀 Usage](#-usage)
- [✍️ Hand-drawn Model](#️-decimer---hand-drawn-model)
- [📄 Citation](#-citation)
- [🙏 Acknowledgements](#-acknowledgements)
- [👨‍🔬 Author](#-author-kohulan)
- [🌐 Project Website](#-project-website)
- [🏛️ Research Group](#️-research-group)

---

## 📝 Abstract

<div align="center">
  <img src="https://github.com/Kohulan/DECIMER-Image-to-SMILES/raw/master/assets/DECIMER.gif" width="350" align="right">
</div>

> The DECIMER 2.2 project tackles the OCSR (Optical Chemical Structure Recognition) challenge using cutting-edge computational intelligence methods. Our goal? To provide an automated, open-source software solution for chemical image recognition.
> 
> We've supercharged DECIMER with Google's TPU (Tensor Processing Unit) to handle datasets of over 1 million images with lightning speed!

---

## 💡 Method and Model Changes

<table>
  <tr>
    <td width="50%" align="center">
      <h3>🖼️ Image Feature Extraction</h3>
      <p>Now utilizing EfficientNet-V2 for superior image analysis</p>
    </td>
    <td width="50%" align="center">
      <h3>🔮 SMILES Prediction</h3>
      <p>Employing a state-of-the-art transformer model</p>
    </td>
  </tr>
</table>

### 🚀 Training Enhancements

1. **📦 TFRecord Files** - Lightning-fast data reading
2. **☁️ Google Cloud Buckets** - Efficient cloud storage solution
3. **🔄 TensorFlow Data Pipeline** - Optimized data loading
4. **⚡ TPU Strategy** - Harnessing the power of Google's TPUs

---

## ⚙️ Installation

```bash
# Create a conda wonderland
conda create --name DECIMER python=3.11 -y
conda activate DECIMER

# Equip yourself with DECIMER
pip install decimer
```

---

## 🚀 Usage

```python
from DECIMER import predict_SMILES

# Unleash the power of DECIMER
image_path = "path/to/your/chemical/masterpiece.jpg"
SMILES = predict_SMILES(image_path)
print(f"🎉 Decoded SMILES: {SMILES}")
```

### 🆕 decimer 3.0

- `predict_SMILES()` uses the DECIMER 3 model by default. Your code does not change.
- New keyword options, all with defaults:
  - `model="auto"` (default), `"v3"`, `"v3-nc"` or `"v2"`. `"v2"` gives the DECIMER 2 models of decimer 2.x.
    `"v3-nc"` gives a more accurate DECIMER 3 model with a non-commercial licence (see below).
  - `output="smiles"` (default) or `"cxsmiles"`. CXSMILES keeps R-group labels and other extensions in the
    `|...|` field; plain SMILES writes R-group atoms as `*`.
  - `postprocess=True` (default): the post-processing rules of the model (a second preprocessing pass when the
    first prediction needs it, abbreviations written out as atoms). Uses RDKit.
- `hand_drawn=True` also uses DECIMER 3: it is better on hand-drawn images than the DECIMER 2 hand-drawn model
  (exact match on 5,088 hand-drawn images: 75.1 % vs 72.5 %; `"v3-nc"`: 83.0 %). `hand_drawn=True, model="v2"`
  gives the old model.
- `confidence=True` still works: it uses the DECIMER 2 model and gives a `DeprecationWarning`. DECIMER 3 gives no
  confidence values.
- No TensorFlow. All models run on ONNX Runtime (CPU). Python 3.11 or newer.

```python
predict_SMILES("image.png", output="cxsmiles")   # DECIMER 3, CXSMILES
predict_SMILES("image.png", model="v2")          # DECIMER 2, as in decimer 2.x
```

#### The two DECIMER 3 models

| `model=` | Training data | Licence of the model weights | Exact match, 5,088 hand-drawn images |
|---|---|---|---|
| `"auto"`, `"v3"` (default) | openly licensed data only ("OPEN 90") | open (see the Zenodo record) | 75.1 % |
| `"v3-nc"` | includes a CC BY-NC-SA dataset | non-commercial (see the Zenodo record) | 83.0 % |

The package code is MIT licensed. `model="v3-nc"` is a separate download (about 800 MB) and is used only when you
ask for it. Check its licence before you use it in a commercial setting.

The command line takes the same options:

```shell
decimer image.png
decimer image.png --output cxsmiles
decimer image.png --hand-drawn --model v2 --no-postprocess
```

### ⬆️ Upgrading from decimer 2.x

- Same function, same arguments, same return type. The predictions come from the new model.
- To keep the old predictions, pass `model="v2"`, or stay on decimer 2.8.x (`pip install "decimer<3"`).
- Removed from the package: TensorFlow, and the TensorFlow model code (`DECIMER.config`,
  `DECIMER.Efficient_Net_encoder`, `DECIMER.Transformer_decoder`, `DECIMER.efficientnetv2`). It is now in
  `training/decimer_v2_model/` of this repository, for training.
- `import DECIMER` no longer sets `CUDA_VISIBLE_DEVICES` or `TF_CPP_MIN_LOG_LEVEL`.
- `pre_process.decode_image()` returns a numpy array (it returned a `tf.Tensor`).
- The DECIMER 2 models and their outputs still have `.numpy()`, and the old module names
  (`from DECIMER.decimer import tokenizer, DECIMER_V2, DECIMER_Hand_drawn`) still work.

### 📥 Models: downloaded on first use

`import DECIMER` does not download or load anything. The model weights are not part of the pip package; they are
downloaded from Zenodo the first time they are needed and cached afterwards:

- The first `predict_SMILES(...)` call downloads the DECIMER 3 model (about 800 MB) if it is missing, loads it,
  and keeps it in memory. Later calls reuse it.
- A DECIMER 2 model (about 280 MB each) is only downloaded when it is used (`model="v2"` or `confidence=True`).
  The same holds for the `model="v3-nc"` model (about 800 MB).
- To pay for the download and the loading at a time of your choosing (at the start of a server, or when building an
  image), call `load_models()` once. `load_models(hand_drawn=True, v2=True)` also loads the DECIMER 2 models.

```python
import DECIMER

DECIMER.load_models()  # optional: download if missing and load now
SMILES = DECIMER.predict_SMILES("path/to/your/chemical/masterpiece.jpg")
```

The models are ONNX files and run on ONNX Runtime (CPU); TensorFlow is not needed. They are stored in
`$PYSTOW_HOME/DECIMER-V3/` (`~/.data/DECIMER-V3/` by default), where `PYSTOW_HOME` is read when the models are first
needed. A directory that already holds `decimer_v3_onnx/` (and, for the other models, `decimer_v3_nc_onnx/`,
`decimer_v2_printed_onnx/` and `decimer_v2_hand_drawn_onnx/`) is used as it is, without any network access, so an image with pre-installed models
works offline. `DECIMER_MODEL_DIR` points to a directory with these folders that is used as it is and never
downloaded into. `DECIMER_NUM_THREADS` sets the CPU threads of each model (default: up to 4).

```bash
export PYSTOW_HOME=/opt/decimer-models   # contains DECIMER-V3/decimer_v3_onnx/encoder.onnx, ...
```

---

## ✍️ DECIMER - Hand-drawn Model

> 🌟 **New Feature Alert!** 🌟
> 
> Our latest model brings the magic of AI to hand-drawn chemical structures!
> 
> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10781330.svg)](https://doi.org/10.5281/zenodo.10781330)

---

## 📄 Citation

If DECIMER helps your research, please cite:

1. Rajan K, et al. "DECIMER.ai - An open platform for automated optical chemical structure identification, segmentation and recognition in scientific publications." *Nat. Commun.* 14, 5045 (2023).
2. Rajan, K., et al. "DECIMER 1.0: deep learning for chemical image recognition using transformers." *J Cheminform* 13, 61 (2021).
3. Rajan, K., et al. "Advancements in hand-drawn chemical structure recognition through an enhanced DECIMER architecture," *J Cheminform* 16, 78 (2024).

---

## 🙏 Acknowledgements

- A big thank you to [Charles Tapley Hoyt](https://github.com/cthoyt) for his invaluable contributions!
- Powered by Google's TPU Research Cloud (TRC)

<p align="center">
  <img src="https://user-images.githubusercontent.com/30716951/220350828-913e6645-6a0a-403c-bcb8-160d061d4606.png" width="300">
</p>

---

## 👨‍🔬 Author: [Kohulan](https://kohulanr.com)

---

## 🌐 Project Website

Experience DECIMER in action at [decimer.ai](https://decimer.ai), brilliantly implemented by [Otto Brinkhaus](https://github.com/OBrink)!

---

<div align="center">

### 🎓 Maintained by the [Kohulan](https://www.kohulanr.com/#) @ Steinbeck Group

<a href="https://cheminf.uni-jena.de">
<img src="https://github.com/Kohulan/DECIMER-Image-to-SMILES/blob/master/assets/CheminfGit.png" width="400" alt="Cheminformatics Group"/>
</a>

**[Natural Products Cheminformatics Research Group](https://cheminf.uni-jena.de)**  
Institute for Inorganic and Analytical Chemistry  
Friedrich Schiller University Jena, Germany

---
## ⭐ Star History

<div align="center">

[![Star History Chart](https://api.star-history.com/svg?repos=Kohulan/DECIMER-Image_Transformer&type=Date)](https://star-history.com/#Kohulan/DECIMER-Image_Transformer&Date)

</div>

---

<div align="center">

### 📊 Project Analytics

![Repobeats](https://repobeats.axiom.co/api/embed/bf532b7ac0d34137bdea8fbb82986828f86de065.svg "Repobeats analytics image")

</div>

<div align="center">
  
**Made with ❤️ and ☕ for the global chemistry community**

**© 2025 Kohulan @ Steinbeck Lab, Friedrich Schiller University Jena**
---
