# -*- coding: utf-8 -*-
"""
DECIMER Python Package
======================

Deep lEarning for Chemical ImagE Recognition (DECIMER) project
was launched to address the Optical Chemical Structure Recognition (OCSR)
problem using deep learning based methods,
providing an automated open-source software solution.

Typical usage example::

    from DECIMER import predict_SMILES

    # Chemical depiction to SMILES translation
    image_path = "path/to/imagefile"
    SMILES = predict_SMILES(image_path)
    print(SMILES)

Since decimer 3.0, predict_SMILES() uses the DECIMER 3 model; model="v2" gives the
DECIMER 2 models of decimer 2.x.

Importing DECIMER does not download or load any model. The models are downloaded
(if they are missing) and loaded when predict_SMILES() is first called, or earlier
by calling ``load_models()``. They are ONNX files that run on ONNX Runtime (no
TensorFlow), stored in ``$PYSTOW_HOME/DECIMER-V3/`` (``~/.data/DECIMER-V3/`` by
default); a directory that already holds them is used without any network access.
With ``predict_SMILES(..., backend="torch")`` (``pip install decimer[torch]``) DECIMER 3
runs on PyTorch instead, from its own model download; the predictions are the same.
``backend="tf"`` (``pip install decimer[tf]``) runs the DECIMER 2 models (``model="v2"``)
on TensorFlow from the original SavedModels of decimer 2.x, for backwards compatibility.
``predict_SMILES(..., coordinates=True)`` (DECIMER 3) also returns 2D atom coordinates
read from the image, as a ``DecimerResult`` with a MOL block.

For comments, bug reports, or feature ideas,
please raise an issue on the GitHub repository.
"""

__version__ = "3.0.0"

__all__ = [
    "DecimerResult",
    "load_models",
    "predict_SMILES",
]


from .decimer import load_models
from .decimer import predict_SMILES
from .result import DecimerResult
