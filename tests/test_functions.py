from pathlib import Path

import pytest

from DECIMER import predict_SMILES

# These tests use the real models (downloaded on first use).
pytestmark = pytest.mark.model
CAFFEINE = str(Path(__file__).resolve().parent / "caffeine.png")


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_imagetosmiles():
    img_path = CAFFEINE
    expected_result = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    actual_result = predict_SMILES(img_path)
    assert expected_result == actual_result


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_imagetosmilesWithConfidence():
    img_path = CAFFEINE
    actual_result = predict_SMILES(img_path, confidence=True)

    for element, confidence in actual_result[1]:
        assert (
            confidence >= 0.9
        ), f"Confidence for element '{element}' is below 0.9 (confidence: {confidence})"


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_imagetosmileshanddrawn():
    img_path = CAFFEINE
    expected_result = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    actual_result = predict_SMILES(img_path, hand_drawn=True)
    assert expected_result == actual_result


def test_imagetosmiles_v3_nc():
    assert predict_SMILES(CAFFEINE, model="v3-nc") == "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
