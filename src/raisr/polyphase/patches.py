"""Bounded LR patch extraction for training and inference."""
from __future__ import annotations

from typing import Iterator

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..patches import select_pixels  # noqa: F401  (shared sampling policy)


def padded_window_view(lr_luma: np.ndarray, filter_size: int):
    """View (H, W, fs, fs) of clamp-to-edge padded LR luma; window [y, x] is centered on LR (y, x)."""
    r = filter_size // 2
    return sliding_window_view(np.pad(lr_luma, r, mode="edge"), (filter_size, filter_size))


def extract_patch(lr_luma: np.ndarray, y: int, x: int, filter_size: int) -> np.ndarray:
    """Row-major flattened (fs*fs,) patch with clamp-to-edge boundary (single position)."""
    return padded_window_view(lr_luma, filter_size)[y, x].reshape(-1).copy()


def hr_targets(hr_luma: np.ndarray) -> np.ndarray:
    """(2H, 2W) HR luma -> (H, W, 4) targets [P0..P3] of every LR pixel."""
    h, w = hr_luma.shape[0] // 2, hr_luma.shape[1] // 2
    return hr_luma[:2 * h, :2 * w].reshape(h, 2, w, 2).transpose(0, 2, 1, 3).reshape(h, w, 4)


def iter_sample_batches(lr_luma: np.ndarray, targets: np.ndarray, hashes: np.ndarray, ys: np.ndarray,
                        xs: np.ndarray, filter_size: int, batch_size: int
                        ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield (X (n,taps), Y (n,4), hash (n,) | (n,4)); one bounded batch of patches at a time."""
    r = filter_size // 2
    h, w = lr_luma.shape
    if ys.size and (ys.min() < r or xs.min() < r or ys.max() >= h - r or xs.max() >= w - r):
        raise ValueError("sample positions closer than the filter radius to the border")
    view = sliding_window_view(lr_luma, (filter_size, filter_size))   # unpadded: index = center - r
    for s in range(0, ys.size, batch_size):
        y, x = ys[s:s + batch_size], xs[s:s + batch_size]
        X = view[y - r, x - r].reshape(y.size, -1).astype(np.float64)
        yield X, targets[y, x].astype(np.float64), hashes[y, x]
