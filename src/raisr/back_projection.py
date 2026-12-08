"""Optional iterative back projection (luma).

    residual = LR - Downsample(HR);  HR += beta * Upsample(residual)
Downsample = the configured degradation operator; Upsample = explicit bilinear.
This is a generic formulation (paper Appendix A gives only the objective), not a
verified reproduction of the paper's variant.
"""
from __future__ import annotations

import numpy as np

from .config import DegradationConfig
from .degradation import downsample
from .interpolation import upscale


def back_project(hr: np.ndarray, lr: np.ndarray, scale: int, iterations: int, beta: float,
                 degradation: DegradationConfig) -> np.ndarray:
    est = np.asarray(hr, dtype=np.float64).copy()
    lr = np.asarray(lr, dtype=np.float64)
    for _ in range(iterations):
        residual = lr - downsample(est, scale, degradation)
        est = est + beta * upscale(residual, scale, "bilinear")
    return est
