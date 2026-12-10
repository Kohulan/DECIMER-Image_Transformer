"""numpy copy of tf.image.resize(img, (H, W), method="gaussian", antialias=True).

Follows TensorFlow's ScaleAndTranslate kernel (scale_and_translate_op.cc:
ComputeSpansCore, then rows, then columns) with the Gaussian kernel of
sampling_kernels.h (radius 1.5, sigma 0.5), and repeats its float32 / float64 steps.
Checked bit-identical to TensorFlow 2.20 (CPU) on 22 images from 1 x 800 to
4096 x 4096 (tests/test_preprocess_numpy.py).
"""
import math

import numpy as np

_F = np.float32
_STDDEV = _F(1.5) / _F(3.0)  # CreateGaussianKernel(): GaussianKernelFunc(1.5f / kRadiusMultiplier)
_RADIUS = _F(3.0) * _STDDEV  # Radius() = kRadiusMultiplier * stddev_
_TWO_VAR = 2.0 * float(_STDDEV) * float(_STDDEV)  # double: 2.0 * stddev_ * stddev_


def _gaussian(x):
    """Kernel weights for an array of float32 positions (same steps as TF)."""
    x = np.abs(x.astype(_F))
    numerator = (-x * x).astype(np.float64)  # float -x * x, then divided in double
    # std::exp in double, as TF does; math.exp keeps the C library result.
    weights = np.array([math.exp(v / _TWO_VAR) for v in numerator.ravel()],
                       dtype=np.float64).reshape(x.shape).astype(_F)
    return np.where(x >= _RADIUS, _F(0.0), weights)


def _spans(output_size, input_size, scale):
    """Return (starts, weights[output_size, span_size]) like ComputeSpansCore."""
    inv_scale = _F(1.0 / float(scale))  # const float inv_scale = 1.0 / scale (double divide)
    inv_translate = _F(-inv_scale * _F(0.0))
    kernel_scale = max(inv_scale, _F(1.0))
    one_over_kernel_scale = _F(_F(1.0) / kernel_scale)
    span_size = min(2 * int(np.ceil(_F(_RADIUS * kernel_scale))) + 1, input_size)
    rk = _F(_RADIUS * kernel_scale)

    col_f = np.arange(output_size, dtype=_F) + _F(0.5)
    sample_f = (col_f * inv_scale + inv_translate).astype(_F)
    inside = (sample_f >= 0) & (sample_f <= input_size)
    span_start = np.ceil((sample_f - rk) - _F(0.5)).astype(np.int64)
    span_end = np.floor((sample_f + rk) - _F(0.5)).astype(np.int64)
    span_start = np.clip(span_start, 0, input_size - 1)
    span_end = np.clip(span_end, 0, input_size - 1) + 1

    offsets = np.arange(span_size)
    source = span_start[:, None] + offsets[None, :]
    used = source < span_end[:, None]
    kernel_pos = (source.astype(_F) + _F(0.5)) - sample_f[:, None]
    raw = np.where(used, _gaussian(kernel_pos * one_over_kernel_scale), _F(0.0))
    total = np.zeros(output_size, dtype=_F)
    for i in range(span_size):  # summed in span order, in float32
        total = (total + raw[:, i]).astype(_F)
    keep = inside & (np.abs(total) >= _F(1000.0) * np.finfo(_F).tiny)
    inv_total = np.where(keep, _F(1.0) / np.where(keep, total, _F(1.0)), _F(0.0)).astype(_F)
    weights = np.where(keep[:, None], raw * inv_total[:, None], _F(0.0)).astype(_F)
    starts = np.where(inside, span_start, 0)
    return starts, weights


def _gather(image, starts, weights, axis):
    """Weighted sum along axis (0 = rows, 1 = columns), summed in span order."""
    n_out, span_size = weights.shape
    in_size = image.shape[axis]
    wshape = [1] * image.ndim
    wshape[axis] = n_out
    out = None
    for i in range(span_size):
        idx = starts + i
        # TF stops at the image edge (real_span_size). Past it, use weight 0 on a
        # valid index: adding +0.0 to a sum of non-negative terms changes nothing.
        valid = idx < in_size
        w = np.where(valid, weights[:, i], _F(0.0)).astype(_F).reshape(wshape)
        term = w * np.take(image, np.minimum(idx, in_size - 1), axis=axis)
        if out is None:
            out = term  # 0.0f + term == term
        else:
            out += term
    return out


def gaussian_resize(image, size):
    """image: uint8 or float array (H, W[, C]). size: (out_h, out_w). Returns float32."""
    image = np.asarray(image)
    in_h, in_w = image.shape[:2]
    out_h, out_w = size
    scale_h = _F(_F(out_h) / _F(in_h))
    scale_w = _F(_F(out_w) / _F(in_w))
    col_starts, col_w = _spans(out_w, in_w, scale_w)
    # Square in and out (the usual case): the row spans equal the column spans.
    row_starts, row_w = ((col_starts, col_w) if (out_h, in_h) == (out_w, in_w)
                         else _spans(out_h, in_h, scale_h))
    # TF resamples rows first (intermediate: out_h x in_w), then columns.
    inter = _gather(image.astype(_F), row_starts, row_w, axis=0)
    return _gather(inter, col_starts, col_w, axis=1)
