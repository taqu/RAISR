"""Adaptive filter application (vectorized, bounded-memory, HR domain).

out(x,y) = sum_{ky,kx} patch(y+ky-r, x+kx-r) * W[filter_id(x,y)][ky,kx]
The patch is read from the immutable initial image (clamp-to-edge padding).
Tap order is row-major with the center at (r, r) -- correlation, not flipped.
"""
from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def identity_weights(count: int, filter_size: int) -> np.ndarray:
    w = np.zeros((count, filter_size * filter_size), dtype=np.float64)
    w[:, (filter_size * filter_size) // 2] = 1.0
    return w


def apply_filters(init: np.ndarray, filter_ids: np.ndarray, weights_flat: np.ndarray,
                  filter_size: int, tile_rows: int = 32) -> np.ndarray:
    """Apply per-pixel filters. `weights_flat` has shape (filters, size*size)."""
    init = np.asarray(init, dtype=np.float64)
    h, w = init.shape
    r = filter_size // 2
    if tile_rows < 1:
        raise ValueError("tile_rows must be >= 1")
    pad = np.pad(init, r, mode="edge")
    win = sliding_window_view(pad, (filter_size, filter_size))  # (h, w, fs, fs) view
    out = np.empty((h, w), dtype=np.float64)
    wf = np.asarray(weights_flat, dtype=np.float64)
    for y0 in range(0, h, tile_rows):
        y1 = min(h, y0 + tile_rows)
        patches = win[y0:y1].reshape(y1 - y0, w, -1)
        kern = wf[filter_ids[y0:y1]]
        out[y0:y1] = np.einsum("yxk,yxk->yx", patches, kern)
    return out
