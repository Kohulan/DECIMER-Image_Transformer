"""Image preprocessing of the DECIMER 3 model (no TensorFlow).

Two methods, as in the DECIMER 3 benchmark pipeline:
- trim_image(): the default ("fable_trim"): grey, background to white, far dust specks
  removed, trimmed to the ink, scaled to fill the frame with a 5 % margin but only
  until the strokes are STROKE_MAX px thick, LANCZOS. No contrast or brightness change.
  load_grey() and fit() are its two halves; the second look (DECIMER.v3.looks) uses them.
- dec_image(): the DECIMER 2 steps (pre_process.py), up to the Gaussian resize, rounded
  to uint8. Used when the image is read again (hybrid rule C, the second look).

Both return a 512 x 512 uint8 image. to_model_input() scales it to the model input
(float32, shape (512, 512, 3), range [-1, 1]).

Copied from decimer3_jax/tools/prep_variants.py (_load_grey ... _fable with the
fable_trim defaults) and decimer3_jax/tools/bench_to_tfrecord.py (prep_decimer); only
the input handling changed (a path, a numpy array or a Pillow image), and what happens to
an image that is mostly dark (_dark_background).
"""
from typing import Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from DECIMER import pre_process

SIZE = 512
MARGIN = 0.05  # white margin on each side when the molecule is scaled to fill the frame
STROKE_MAX = 5.0  # px in the 512 output: the upscale stops here

ImageInput = Union[str, np.ndarray, Image.Image]


def _open(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    try:
        return Image.open(image)
    except UnidentifiedImageError:  # HEIF and other formats that need pillow-heif
        pre_process.register_heif_opener()
        return Image.open(image)


def load_grey(image: ImageInput) -> np.ndarray:
    """Any image mode -> uint8 grey (H, W), dark ink on a white (255) background.

    Alpha is put on white; colour uses the darkest channel (coloured ink stays dark); 16/32-bit and float images are
    range-scaled; white-on-black images are inverted; a grey/tinted background is scaled up to white."""
    im = _open(image)
    try:
        im.seek(0)
    except Exception:
        pass
    if im.mode in ("I", "F") or im.mode.startswith("I;16"):
        a = np.asarray(im).astype(np.float64)
        a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(a.min()), float(a.max())
        g = np.full(a.shape, 255, np.uint8) if hi <= lo else np.round((a - lo) / (hi - lo) * 255.0).astype(np.uint8)
    else:
        if im.mode not in ("RGBA", "LA", "P", "RGB", "L", "1", "PA"):
            im = im.convert("RGB")
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        a = np.asarray(im)
        g = np.minimum(np.minimum(a[..., 0], a[..., 1]), a[..., 2])  # faster than .min(axis=2)
    g = np.ascontiguousarray(g, dtype=np.uint8)
    if g.ndim != 2 or g.size == 0:
        return np.full((1, 1), 255, np.uint8)
    bg = float(np.median(g))
    if bg < 128:
        g, bg = _dark_background(g, bg, a)
    if bg < 255:  # grey paper -> white
        g = np.clip(np.round(g.astype(np.float32) * (255.0 / bg)), 0, 255).astype(np.uint8)
    return g


def _dark_background(g: np.ndarray, bg: float, pixels: np.ndarray):
    """(grey, background) of an image whose median grey `bg` is below 128.

    A saturated colour (yellow paper, colour noise) has a dark channel but is not dark: its
    brightness is used. Then the ink can be lighter than the background (a white drawing on
    black: inverted) or darker (black on dark grey: kept); the side with more contrast in
    all is the ink."""
    if pixels.ndim == 3:
        bright = np.round(pixels[..., :3] @ np.array([0.299, 0.587, 0.114])).astype(np.uint8)
        median = float(np.median(bright))
        if median > bg + 20:
            g, bg = bright, median
    contrast = g.astype(np.float32) - bg
    if np.maximum(contrast, 0).sum() > np.maximum(-contrast, 0).sum():
        g, bg = 255 - g, 255.0 - bg
    return g, max(bg, 1.0)


def _ink_threshold(g: np.ndarray) -> float:
    """Ink = clearly darker than the (white) background, relative to the darkest ink."""
    dark = float(np.percentile(g, 0.5)) if g.size > 400 else float(g.min())
    dark = min(dark, float(g.min()) + 60.0)
    return 255.0 - max(20.0, 0.2 * (255.0 - dark))


def _bbox(mask: np.ndarray):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Lengths of all horizontal runs of True, in row-major order."""
    h, w = mask.shape
    p = np.zeros((h, w + 2), np.int8)
    p[:, 1:-1] = mask
    d = np.diff(p, axis=1).ravel()
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def _stroke_width(mask: np.ndarray) -> float:
    """Median over the ink pixels of min(horizontal run, vertical run) through the pixel: the line thickness."""
    n = int(mask.sum())
    if n == 0:
        return 0.0
    lh = _run_lengths(mask)
    hrun = np.zeros(mask.shape, np.int32)
    hrun[mask] = np.repeat(lh, lh)
    mt = np.ascontiguousarray(mask.T)
    lv = _run_lengths(mt)
    vrun = np.zeros(mt.shape, np.int32)
    vrun[mt] = np.repeat(lv, lv)
    v = np.minimum(hrun, vrun.T)[mask]
    m = int(np.median(v))  # interpolated median: the values are integers
    below, at = float((v < m).sum()), float((v == m).sum())
    return m - 0.5 + (0.5 * v.size - below) / max(at, 1.0)


def _drop_far_pieces(mask: np.ndarray, stroke: float) -> np.ndarray:
    """Remove dust specks far to the side of the drawing (no larger than about two stroke widths).

    The ink is cut into blocks at empty column bands (then row bands) wider than the gap limit. The block with the
    most ink is the molecule; another block is dropped only if it is small in both ink and extent. Returns the mask of
    the pixels to keep."""
    keep = np.ones(mask.shape, bool)
    unit = 12.0 * max(stroke, 1.0)  # about one bond length / one line of text
    for axis in (1, 0):  # 1: cut at empty columns, 0: at empty rows
        m = mask & keep
        prof = m.sum(axis=0 if axis == 1 else 1)
        idx = np.flatnonzero(prof > 0)
        if idx.size == 0:
            return keep
        gap = max(1.5 * unit, 0.06 * (idx[-1] - idx[0] + 1))
        cuts = np.flatnonzero(np.diff(idx) > gap)
        if cuts.size == 0:
            continue
        starts = np.concatenate(([idx[0]], idx[cuts + 1]))
        ends = np.concatenate((idx[cuts], [idx[-1]])) + 1
        ink = np.array([prof[a:b].sum() for a, b in zip(starts, ends)])
        main = int(np.argmax(ink))
        for k, (a, b) in enumerate(zip(starts, ends)):
            if k == main:
                continue
            sub = m[:, a:b] if axis == 1 else m[a:b, :]
            bb = _bbox(sub)
            if bb is None:
                continue
            ext_h, ext_w = bb[1] - bb[0], bb[3] - bb[2]
            small = max(ext_h, ext_w) <= max(3.0, 2.0 * stroke) and ink[k] < 0.02 * ink[main]
            if small:
                if axis == 1:
                    keep[:, a:b] = False
                else:
                    keep[a:b, :] = False
    return keep


def _measure(g: np.ndarray):
    """(bbox, stroke px, ink mask) of a grey image from load_grey; bbox None = blank image."""
    mask = g < _ink_threshold(g)
    bb = _bbox(mask)
    if bb is None:
        return None, 0.0, mask
    return bb, _stroke_width(mask[bb[0]:bb[1], bb[2]:bb[3]]), mask


def trim_image(image: ImageInput) -> np.ndarray:
    """The default DECIMER 3 preprocessing ("fable_trim"). Returns uint8 (512, 512)."""
    return fit(load_grey(image))


def fit(g: np.ndarray, margin: float = MARGIN) -> np.ndarray:
    """A grey image from load_grey, trimmed to the ink and scaled into the 512 x 512 frame
    with at least `margin` (a fraction of the frame) left white on each side."""
    bb, stroke, mask = _measure(g)
    out = np.full((SIZE, SIZE), 255, np.uint8)
    if bb is None:  # blank image
        return out
    keep = _drop_far_pieces(mask, stroke)
    if not keep.all() and (mask & keep).any():
        g = np.where(keep, g, 255).astype(np.uint8)
        mask = mask & keep
        bb = _bbox(mask)
    crop = g[bb[0]:bb[1], bb[2]:bb[3]]
    ch, cw = crop.shape
    scale = SIZE * (1.0 - 2.0 * margin) / max(ch, cw)  # fill the frame ...
    if stroke > 0:  # ... but keep the strokes at STROKE_MAX px or below
        scale = max(0.5 * scale, min(scale, STROKE_MAX / stroke))  # (never below half of the frame-filling size)
    scale = min(scale, 8.0)
    im = Image.fromarray(crop, "L")
    nw, nh = max(1, min(SIZE, int(round(cw * scale)))), max(1, min(SIZE, int(round(ch * scale))))
    if (nw, nh) != (cw, ch):
        im = im.resize((nw, nh), Image.LANCZOS)
    out[(SIZE - nh) // 2:(SIZE - nh) // 2 + nh, (SIZE - nw) // 2:(SIZE - nw) // 2 + nw] = np.asarray(im)
    return out


def dec_image(image: ImageInput) -> np.ndarray:
    """The DECIMER 2 preprocessing up to the Gaussian resize, rounded to uint8.
    Returns uint8 (512, 512, 3)."""
    if isinstance(image, Image.Image):
        image = np.asarray(image)
    resized = pre_process._resize_512(pre_process._prepare(image))
    return np.clip(np.round(resized), 0, 255).astype(np.uint8)


def to_model_input(image: np.ndarray) -> np.ndarray:
    """uint8 (512, 512) or (512, 512, 3) -> float32 (512, 512, 3) in [-1, 1]."""
    image = np.asarray(image)
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    return image.astype(np.float32) / np.float32(127.5) - np.float32(1.0)
