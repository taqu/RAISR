"""Explicit separable resampling with a documented pixel-center convention.

    src = (dst + 0.5) / scale - 0.5      (scale = out_size / in_size)

Taps outside the image are clamped to the edge (clamp-to-edge). Bilinear uses
2 taps, bicubic uses the Keys kernel with a = -0.5 (Catmull-Rom) and 4 taps.
No library default is relied upon. Arithmetic is float64.
"""
from __future__ import annotations

import numpy as np

_A = -0.5


def _cubic(t: np.ndarray) -> np.ndarray:
    t = np.abs(t)
    t2, t3 = t * t, t * t * t
    near = (_A + 2) * t3 - (_A + 3) * t2 + 1
    far = _A * t3 - 5 * _A * t2 + 8 * _A * t - 4 * _A
    return np.where(t <= 1, near, np.where(t < 2, far, 0.0))


def axis_taps(n_in: int, n_out: int, method: str):
    """Return (indices, weights) lists, one entry per tap, each of length n_out."""
    if n_in < 1 or n_out < 1:
        raise ValueError("image dimensions must be >= 1")
    scale = n_out / n_in
    src = (np.arange(n_out) + 0.5) / scale - 0.5
    i0 = np.floor(src).astype(np.int64)
    f = src - i0
    if method == "bilinear":
        offs = (0, 1)
        w = [1.0 - f, f]
    elif method == "bicubic":
        offs = (-1, 0, 1, 2)
        w = [_cubic(f + 1), _cubic(f), _cubic(1 - f), _cubic(2 - f)]
    else:
        raise ValueError(f"unknown interpolation method {method!r}")
    idx = [np.clip(i0 + o, 0, n_in - 1) for o in offs]
    return idx, w


def _resample_axis(a: np.ndarray, axis: int, n_out: int, method: str) -> np.ndarray:
    idx, w = axis_taps(a.shape[axis], n_out, method)
    shape = [1] * a.ndim
    shape[axis] = n_out
    out = None
    for i, wi in zip(idx, w):
        term = np.take(a, i, axis=axis) * wi.reshape(shape)
        out = term if out is None else out + term
    return out


def resize(img: np.ndarray, out_h: int, out_w: int, method: str = "bilinear") -> np.ndarray:
    """Resize (H,W) or (H,W,C) to (out_h,out_w[,C]); float64 output."""
    a = np.asarray(img, dtype=np.float64)
    if a.ndim not in (2, 3):
        raise ValueError("expected a 2-D or 3-D array")
    a = _resample_axis(a, 0, out_h, method)
    return _resample_axis(a, 1, out_w, method)


def upscale(img: np.ndarray, scale: int = 2, method: str = "bilinear") -> np.ndarray:
    a = np.asarray(img)
    return resize(a, a.shape[0] * scale, a.shape[1] * scale, method)
