"""Pixel type from ABSOLUTE HR coordinates: type = (y % s) * s + (x % s)."""
from __future__ import annotations

import numpy as np


def pixel_type_map(height: int, width: int, scale: int = 2, y0: int = 0, x0: int = 0) -> np.ndarray:
    """Type map of an (height, width) region whose top-left HR pixel is (y0, x0)."""
    ys = (np.arange(height) + y0) % scale
    xs = (np.arange(width) + x0) % scale
    return (ys[:, None] * scale + xs[None, :]).astype(np.int64)


def pixel_type(x: int, y: int, scale: int = 2) -> int:
    return (y % scale) * scale + (x % scale)
