"""numpy copy of tf.image.resize(img, (H, W), method="gaussian", antialias=True).

Follows TensorFlow's ScaleAndTranslate kernel (scale_and_translate_op.cc:
ComputeSpansCore, then rows, then columns) with the Gaussian kernel of
sampling_kernels.h (radius 1.5, sigma 0.5), and repeats its float32 / float64 steps.
Checked bit-identical to TensorFlow 2.20 (CPU) on 22 images from 1 x 800 to
4096 x 4096 (tests/test_preprocess_numpy.py).
"""
import numpy as np

_F = np.float32
_STDDEV = _F(1.5) / _F(3.0)  # CreateGaussianKernel(): GaussianKernelFunc(1.5f / kRadiusMultiplier)
_RADIUS = _F(3.0) * _STDDEV  # Radius() = kRadiusMultiplier * stddev_
_TWO_VAR = 2.0 * float(_STDDEV) * float(_STDDEV)  # double: 2.0 * stddev_ * stddev_


def _gaussian(x):
    x = np.abs(_F(x))
    if x >= _RADIUS:
        return _F(0.0)
    # float(-x * x) / double, std::exp(double), then cast to float
    return _F(np.exp(float(_F(-x * x)) / _TWO_VAR))


def _spans(output_size, input_size, scale):
    """Return (starts, weights[output_size, span_size]) like ComputeSpansCore."""
    inv_scale = _F(1.0 / float(scale))  # const float inv_scale = 1.0 / scale (double divide)
    inv_translate = _F(-inv_scale * _F(0.0))
    kernel_scale = max(inv_scale, _F(1.0))
    one_over_kernel_scale = _F(_F(1.0) / kernel_scale)
    span_size = min(2 * int(np.ceil(_F(_RADIUS * kernel_scale))) + 1, input_size)
    starts = np.zeros(output_size, dtype=np.int64)
    weights = np.zeros((output_size, span_size), dtype=_F)
    rk = _F(_RADIUS * kernel_scale)
    for x in range(output_size):
        col_f = _F(_F(x) + _F(0.5))
        sample_f = _F(_F(col_f * inv_scale) + inv_translate)
        if sample_f < 0 or sample_f > input_size:
            continue
        span_start = int(np.ceil(_F(_F(sample_f - rk) - _F(0.5))))
        span_end = int(np.floor(_F(_F(sample_f + rk) - _F(0.5))))
        span_start = min(max(span_start, 0), input_size - 1)
        span_end = min(max(span_end, 0), input_size - 1) + 1
        total = _F(0.0)
        temp = []
        for source in range(span_start, span_end):
            kernel_pos = _F(_F(_F(source) + _F(0.5)) - sample_f)
            w = _gaussian(_F(kernel_pos * one_over_kernel_scale))
            total = _F(total + w)
            temp.append(w)
        if abs(total) >= _F(1000.0) * np.finfo(_F).tiny:
            inv_total = _F(_F(1.0) / total)
            for i, w in enumerate(temp):
                weights[x, i] = _F(w * inv_total)
        starts[x] = span_start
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
    row_starts, row_w = _spans(out_h, in_h, scale_h)
    # TF resamples rows first (intermediate: out_h x in_w), then columns.
    inter = _gather(image.astype(_F), row_starts, row_w, axis=0)
    return _gather(inter, col_starts, col_w, axis=1)
