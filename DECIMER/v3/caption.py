"""Find text that stands apart from the drawing: compound numbers, names, "(CGM-1)", "... (24)".

DECIMER 3 can read such a caption as a second small molecule, and a caption makes the
molecule smaller in the 512 x 512 picture. without_captions() returns the picture without it.

Pixels only, no text recognition:
1. The ink is cut into pieces (8-connected). The median height of the pieces that look like
   letters is the letter size u.
2. Pieces closer than JOIN u form one block. Atom labels sit close to their bonds, so a
   molecule is one block.
3. The block with the longest bond-like pieces (longer than BIG u) is the drawing. Another
   block is a caption if it has no bond-like piece, or is one line of text with a long dash,
   and no slanted single stroke next to at most two letters ("=O" drawn apart from its atom).

A counter-ion such as HCl or Na+ looks like a caption: the caller decides with two readings,
with and without the text (DECIMER.v3.looks.pick_caption).
"""
from typing import Optional, Tuple

import numpy as np

from DECIMER.v3.prep import _measure

JOIN = 0.9  # letter sizes: pieces closer than this belong together
BIG = 1.9   # letter sizes: a longer piece is a bond or a ring, not a letter
MAX_PIECES = 4000  # more pieces: noise or a filled picture, not a drawing with a caption


def _components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """(labels, n): the 8-connected components of `mask`, numbered 1..n in the order of their
    first pixel (row by row), as scipy.ndimage.label(mask, np.ones((3, 3))) numbers them."""
    h, w = mask.shape
    padded = np.zeros((h, w + 2), np.int8)
    padded[:, 1:-1] = mask
    step = np.diff(padded, axis=1)
    rows, starts = np.nonzero(step == 1)
    ends = np.nonzero(step == -1)[1]  # one past the run
    labels = np.zeros(mask.shape, np.int32)
    runs = rows.size
    if runs == 0:
        return labels, 0
    # Runs of neighbouring rows that touch, corners included: one key per (row, column).
    wide = w + 2
    first = np.searchsorted(rows * wide + ends, (rows + 1) * wide + starts, "left")
    last = np.searchsorted(rows * wide + starts, (rows + 1) * wide + ends, "right")
    count = np.maximum(last - first, 0)
    a = np.repeat(np.arange(runs), count)
    b = np.repeat(first, count) + np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    parent = np.arange(runs)
    while True:  # hook the larger root to the smaller one, then shorten the paths
        pa, pb = parent[a], parent[b]
        open_ = pa != pb
        if not open_.any():
            break
        a, b, pa, pb = a[open_], b[open_], pa[open_], pb[open_]
        np.minimum.at(parent, np.maximum(pa, pb), np.minimum(pa, pb))
        while True:
            shorter = parent[parent]
            if np.array_equal(shorter, parent):
                break
            parent = shorter
    roots, number = np.unique(parent, return_inverse=True)
    labels[mask] = np.repeat(number.reshape(-1) + 1, ends - starts)
    return labels, int(roots.size)


def _boxes(labels: np.ndarray, n: int):
    """Top, bottom, left, right (the last two one past the end) and pixel count per component."""
    ys, xs = np.nonzero(labels)
    at = labels[ys, xs] - 1
    h, w = labels.shape
    top, left = np.full(n, h), np.full(n, w)
    bottom, right = np.zeros(n, int), np.zeros(n, int)
    np.minimum.at(top, at, ys)
    np.maximum.at(bottom, at, ys + 1)
    np.minimum.at(left, at, xs)
    np.maximum.at(right, at, xs + 1)
    return top, bottom, left, right, np.bincount(at, minlength=n)


def _near(mask: np.ndarray, reach: float) -> np.ndarray:
    """The pixels at most `reach` from a pixel of `mask` (Euclidean)."""
    h, w = mask.shape
    column = np.arange(w)
    far = 4 * (h + w)
    left = np.maximum.accumulate(np.where(mask, column, -far), axis=1)
    right = np.minimum.accumulate(np.where(mask, column, far)[:, ::-1], axis=1)[:, ::-1]
    across = np.minimum(column - left, right - column)  # to the next ink in the same row
    across = np.minimum(across, 65535).astype(np.uint16)  # smaller numbers compare faster
    near = np.zeros_like(mask)
    for dy in range(-int(reach), int(reach) + 1):
        width = int(np.sqrt(max(reach * reach - dy * dy, 0.0))) + 1
        while width > 0 and np.sqrt(float(width * width + dy * dy)) > reach:
            width -= 1
        if np.sqrt(float(width * width + dy * dy)) > reach:
            continue
        here = slice(max(0, -dy), min(h, h - dy))
        there = slice(max(0, dy), min(h, h + dy))
        near[here] |= across[there] <= width
    return near


def _slanted(piece: np.ndarray) -> bool:
    """True for a straight stroke that is neither level nor upright: a bond, not a letter."""
    y, x = np.nonzero(piece)
    if y.size < 8:
        return False
    spread, axes = np.linalg.eigh(np.cov(np.stack([x, y]).astype(float)))
    if spread[1] <= 0 or (spread[0] > 0 and spread[1] / max(spread[0], 1e-6) < 30):
        return False
    angle = abs(np.degrees(np.arctan2(axes[1, 1], axes[0, 1]))) % 180
    return bool(min(angle, 180 - angle) > 14 and abs(angle - 90) > 14)


def _caption_mask(grey: np.ndarray) -> Optional[np.ndarray]:
    """The ink of the captions of a grey image (dark on white), or None."""
    box, stroke, mask = _measure(grey)
    if box is None:
        return None
    labels, n = _components(mask)
    if n < 2 or n > MAX_PIECES:
        return None
    top, bottom, left, right, area = _boxes(labels, n)
    height, width = (bottom - top).astype(float), (right - left).astype(float)
    length, thickness = np.maximum(height, width), np.minimum(height, width)
    longest = length.max()
    # Letters: no specks, not the large pieces, no thin lines (a letter fills its box).
    letter = ((length > 3 * stroke) & (length < 0.35 * longest) & (thickness > 1.8 * stroke)
              & (area > 0.12 * height * width))
    if not letter.any():
        return None
    u = min(float(np.median(height[letter])), 0.25 * longest)
    if u <= 0:
        return None
    blocks, m = _components(_near(mask, JOIN * u / 2))
    if m < 2:
        return None
    # the block of a piece: that of its first pixel
    first = np.full(n, labels.size)
    flat = np.flatnonzero(labels)
    np.minimum.at(first, labels.reshape(-1)[flat] - 1, flat)
    block = blocks.reshape(-1)[first]
    big = length > BIG * u
    line = (thickness <= 1.8 * stroke) & (length > 0.9 * u)
    bonds = np.bincount(block, weights=np.where(big, length, 0), minlength=m + 1)
    if bonds.max() > 0:
        drawing = int(np.argmax(bonds))
    else:
        drawing = int(np.argmax(np.bincount(block, weights=area, minlength=m + 1)))
    captions = []
    for b in range(1, m + 1):
        pieces = np.flatnonzero(block == b)
        if b == drawing or pieces.size == 0:
            continue
        letters = int(letter[pieces].sum())
        if big[pieces].any():  # a long dash in a line of text is not a bond
            tall = bottom[pieces].max() - top[pieces].min()
            if not (tall < 2.0 * u and letters >= 4 and big[pieces].sum() <= 0.25 * pieces.size):
                continue
        if line[pieces].sum() > 0.5 * pieces.size and pieces.size < 3 and letters == 0:
            continue  # a loose bond
        if letters <= 2 and any(
            length[i] > 0.8 * u
            and _slanted(labels[top[i]:bottom[i], left[i]:right[i]] == i + 1) for i in pieces
        ):
            continue
        captions.append(b)
    if not captions or not (height[np.isin(block, captions)] > 0.5 * u).any():
        return None  # nothing, or only dust
    return mask & np.isin(blocks, captions)


def _grow(mask: np.ndarray, by: int) -> np.ndarray:
    """`mask` with every pixel grown to a square that reaches `by` pixels to each side."""
    for axis in (0, 1):
        grown = mask.copy()
        for k in range(1, by + 1):
            ahead = [slice(None), slice(None)]
            behind = [slice(None), slice(None)]
            ahead[axis], behind[axis] = slice(k, None), slice(None, -k)
            grown[tuple(ahead)] |= mask[tuple(behind)]
            grown[tuple(behind)] |= mask[tuple(ahead)]
        mask = grown
    return mask


def without_captions(grey: np.ndarray) -> Optional[np.ndarray]:
    """A copy of a grey image (prep.load_grey) with the captions painted white, or None if it
    has none."""
    mask = _caption_mask(grey)
    if mask is None:
        return None
    out = grey.copy()
    out[_grow(mask, 2)] = 255  # with the grey edge pixels of the letters
    return out
