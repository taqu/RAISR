"""Bounded-memory training sample extraction."""
from __future__ import annotations

from typing import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def valid_region_mask(h: int, w: int, margin: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    if h > 2 * margin and w > 2 * margin:
        m[margin:h - margin, margin:w - margin] = True
    return m


def select_pixels(h: int, w: int, margin: int, max_pixels: int, rng: np.random.Generator):
    """Return (ys, xs, n_valid): valid pixel coordinates (raster order), optionally
    subsampled without replacement to at most `max_pixels` (0 = all)."""
    flat = np.flatnonzero(valid_region_mask(h, w, margin).ravel())
    n_valid = flat.size
    if max_pixels and n_valid > max_pixels:
        flat = np.sort(rng.choice(flat, size=max_pixels, replace=False))
    return flat // w, flat % w, n_valid


def iter_batches(init: np.ndarray, target: np.ndarray, filter_ids: np.ndarray,
                 ys: np.ndarray, xs: np.ndarray, filter_size: int,
                 batch_size: int) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (X, y, fid): X is (n, fs*fs) float64, row-major patches centered on (ys, xs).

    Only `batch_size` patches are materialized at once; the sliding-window view
    itself allocates nothing.
    """
    r = filter_size // 2
    if ys.size and (ys.min() < r or xs.min() < r or ys.max() >= init.shape[0] - r
                    or xs.max() >= init.shape[1] - r):
        raise ValueError("sample positions closer than the filter radius to the border")
    view = sliding_window_view(init, (filter_size, filter_size))  # index = center - r
    for s in range(0, ys.size, batch_size):
        y, x = ys[s:s + batch_size], xs[s:s + batch_size]
        X = view[y - r, x - r].reshape(y.size, -1).astype(np.float64)
        yield X, target[y, x].astype(np.float64), filter_ids[y, x]
