#!/usr/bin/env python
import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="decimer",
    version="3.0.0",
    author="Kohulan Rajan",
    author_email="kohulan.rajan@uni-jena.de",
    maintainer="Kohulan Rajan, Otto Brinkhaus ",
    maintainer_email="kohulan.rajan@uni-jena.de, otto.brinkhaus@uni-jena.de",
    description="DECIMER: Deep Learning for Chemical Image Recognition using Efficient-Net V2 + Transformer",
    long_description=long_description,
    long_description_content_type="text/markdown",
    entry_points={
        "console_scripts": ["decimer = DECIMER.decimer:main"],
    },
    url="https://github.com/Kohulan/DECIMER-Image_Transformer",
    packages=setuptools.find_packages(),
    license="MIT",
    install_requires=[
        "numpy>=1.24",
        "onnxruntime>=1.17",
        "pillow",
        "pillow-heif",
        "pystow",
        "rdkit",
    ],
    extras_require={
        # the optional PyTorch backend: predict_SMILES(..., backend="torch")
        "torch": ["torch>=2.1", "safetensors>=0.4"],
        # the optional TensorFlow backend for the DECIMER 2 models: backend="tf",
        # with the TensorFlow versions that decimer 2.8.1 required
        "tf": [
            "tensorflow>=2.12.0,<=2.20.0; sys_platform != 'darwin' or platform_machine != 'arm64'",
            "tensorflow-macos>=2.10.0,<=2.20.0; sys_platform == 'darwin' and platform_machine == 'arm64'",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3 :: Only",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.11",
)
