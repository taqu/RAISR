"""Centered-difference gradients with clamp-to-edge boundaries (float64).

Gx(x,y) = (I(x+1,y) - I(x-1,y)) / 2,  Gy(x,y) = (I(x,y+1) - I(x,y-1)) / 2
Out-of-image taps are clamped, so at the border the difference is one-sided / 2.
The paper does not define the gradient operator; this choice is documented.
"""
from __future__ import annotations

import numpy as np


def gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(img, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("gradients expects a 2-D image")
    p = np.pad(a, 1, mode="edge")
    gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
    gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
    return gx, gy
