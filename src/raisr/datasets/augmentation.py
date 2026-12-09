"""Lossless geometric augmentation (dihedral group D4) applied identically to LR and HR (spec 10).

A transform t in 0..7 = (transpose?, flip_y?, flip_x?) applied in the order: transpose, flip_y, flip_x.
Hashes and phases are ALWAYS recomputed on the transformed LR image (never reused). `phase_after(p, t)` documents how
an output phase index moves; tests verify it against the actual HR/LR relationship.
"""
from __future__ import annotations

import numpy as np

NAMES = ["identity", "flip_x", "flip_y", "rot180", "transpose", "rot90_cw", "rot90_ccw", "anti_transpose"]
# (transpose, flip_y, flip_x)
_OPS = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1)]


def transform(img: np.ndarray, t: int) -> np.ndarray:
    if not 0 <= t < 8:
        raise ValueError("transform id must be in 0..7")
    tr, fy, fx = _OPS[t]
    a = np.swapaxes(img, 0, 1) if tr else img
    if fy:
        a = a[::-1]
    if fx:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def phase_after(p: int, t: int) -> int:
    """Phase index (py*2+px) that HR pixel with phase p occupies after transform t (2x: a block maps onto a block)."""
    py, px = p >> 1, p & 1
    tr, fy, fx = _OPS[t]
    if tr:
        py, px = px, py
    if fy:
        py = 1 - py
    if fx:
        px = 1 - px
    return py * 2 + px


def transform_pair(lr: np.ndarray, hr: np.ndarray, t: int):
    return transform(lr, t), transform(hr, t)
