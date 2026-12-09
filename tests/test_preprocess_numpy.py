"""The numpy preprocessing must give the same model input as the TensorFlow
preprocessing of decimer 2.x."""
import numpy as np
import pytest

from DECIMER._resize import gaussian_resize
from DECIMER import pre_process


def test_gaussian_kernel_weights_match_tensorflow():
    # One bright pixel, same size out: TensorFlow 2.20 gives these float32 weights.
    image = np.zeros((1, 9), dtype=np.float32)
    image[0, 4] = 1.0
    out = gaussian_resize(image, (1, 9))[0]
    expected = [0.0, 0.0, 0.0, 0.10650697350502014, 0.7869859933853149,
                0.10650697350502014, 0.0, 0.0, 0.0]
    assert out.dtype == np.float32
    assert out.tolist() == expected


def test_decode_image_returns_float32_model_input():
    image = np.full((300, 400, 3), 255, dtype=np.uint8)
    image[100:200, 150:250] = 0
    out = pre_process.decode_image(image)
    assert isinstance(out, np.ndarray)
    assert out.shape == (512, 512, 3) and out.dtype == np.float32


@pytest.mark.parametrize(
    "shape", [(512, 512), (600, 700), (2000, 1500), (37, 512), (1, 800), (613, 4000)]
)
def test_gaussian_resize_is_bit_identical_to_tensorflow(shape):
    tf = pytest.importorskip("tensorflow")
    rng = np.random.default_rng(sum(shape))
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    expected = tf.image.resize(
        tf.constant(np.repeat(image[..., None], 3, axis=-1)),
        (512, 512), method="gaussian", antialias=True,
    ).numpy()
    out = gaussian_resize(image, (512, 512))
    assert np.array_equal(out, expected[..., 0])
    assert np.array_equal(gaussian_resize(np.repeat(image[..., None], 3, -1), (512, 512)), expected)
