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


def test_grey_conversion_matches_opencv_values():
    """Values of cv2.cvtColor(..., COLOR_BGR2GRAY) (OpenCV 5.1.0) for RGBA pixels."""
    from DECIMER.pre_process import _bgr_to_grey

    colours = np.array([[[0, 0, 0, 255], [255, 255, 255, 255], [255, 0, 0, 255],
                         [0, 255, 0, 255], [0, 0, 255, 255], [12, 200, 77, 0],
                         [1, 2, 3, 4], [128, 128, 127, 9]]], np.uint8)
    assert _bgr_to_grey(colours).tolist() == [[0, 255, 29, 150, 76, 142, 2, 128]]
    assert _bgr_to_grey(colours[..., :3]).tolist() == [[0, 255, 29, 150, 76, 142, 2, 128]]


def test_grey_conversion_matches_opencv_when_installed():
    cv2 = pytest.importorskip("cv2")
    from DECIMER.pre_process import _bgr_to_grey

    image = np.random.default_rng(0).integers(0, 256, (512, 512, 4), dtype=np.uint8)
    assert np.array_equal(_bgr_to_grey(image), cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
