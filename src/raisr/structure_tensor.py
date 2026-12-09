"""Structure tensor, analytic eigen-analysis, angle / strength / coherence.

J = [[A, B], [B, C]],  A = sum w Gx^2, B = sum w Gx Gy, C = sum w Gy^2
with a normalized (sum = 1) Gaussian window, clamp-to-edge boundaries.

lambda1/2 = (tr +- sqrt((A-C)^2 + 4B^2)) / 2
theta     = 0.5 * atan2(2B, A-C) in [0, pi)   (dominant GRADIENT direction)
strength  = lambda1
coherence = (sqrt(l1) - sqrt(l2)) / (sqrt(l1) + sqrt(l2))
Flat pixels (lambda1 <= flat_epsilon): strength = coherence = angle = 0.
Isotropic pixels (|A-C| and |B| <= tensor_snap_rel * trace): angle = 0 (deterministic; added in Phase 1
after golden testing showed the orientation of an exactly isotropic tensor is rounding noise).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import correlate1d

from .config import FeatureConfig
from .gradients import gradients


def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    r = size // 2
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_window_2d(size: int, sigma: float) -> np.ndarray:
    k = gaussian_kernel_1d(size, sigma)
    return np.outer(k, k)


def window_sum(img: np.ndarray, size: int, sigma: float) -> np.ndarray:
    k = gaussian_kernel_1d(size, sigma)
    t = correlate1d(img, k, axis=0, mode="nearest")
    return correlate1d(t, k, axis=1, mode="nearest")


def structure_tensor(gx: np.ndarray, gy: np.ndarray, cfg: FeatureConfig):
    n, s = cfg.gradient_window, cfg.gaussian_sigma
    return (window_sum(gx * gx, n, s), window_sum(gx * gy, n, s), window_sum(gy * gy, n, s))


def eigen_analysis(A, B, C, cfg: FeatureConfig):
    """Return (lambda1, lambda2, angle, strength, coherence). Raises on invalid tensors."""
    A, B, C = (np.asarray(v, dtype=np.float64) for v in (A, B, C))
    tr = A + C
    tol = 1e-9 * np.maximum(tr, 1e-300)
    if np.any(A < -tol) or np.any(C < -tol):
        raise ValueError("invalid structure tensor: negative diagonal entries")
    if np.any(A * C - B * B < -1e-9 * np.maximum(tr, 1e-300) ** 2):
        raise ValueError("invalid structure tensor: not positive semi-definite")
    # snap rounding noise in B to exactly 0 so axis-aligned structure is deterministic
    snap = cfg.tensor_snap_rel * tr
    B = np.where(np.abs(B) <= snap, 0.0, B)
    isotropic = (np.abs(A - C) <= snap) & (B == 0.0)   # orientation is rounding noise -> deterministic 0
    delta = np.sqrt((A - C) ** 2 + 4.0 * B * B)
    l1 = 0.5 * (tr + delta)
    l2 = np.maximum(0.5 * (tr - delta), 0.0)  # clamp rounding-induced negatives
    flat = l1 <= cfg.flat_epsilon
    theta = 0.5 * np.arctan2(2.0 * B, A - C)
    theta = np.where(theta < 0, theta + np.pi, theta)
    theta = np.where(theta >= np.pi, 0.0, theta)
    theta = np.where(isotropic, 0.0, theta)
    s1, s2 = np.sqrt(l1), np.sqrt(l2)
    den = s1 + s2
    coh = np.where(den > 0, (s1 - s2) / np.where(den > 0, den, 1.0), 0.0)
    strength = np.where(flat, 0.0, l1)
    coh = np.where(flat, 0.0, coh)
    theta = np.where(flat, 0.0, theta)
    return l1, l2, theta, strength, coh


def compute_features(img: np.ndarray, cfg: FeatureConfig) -> dict[str, np.ndarray]:
    gx, gy = gradients(img)
    A, B, C = structure_tensor(gx, gy, cfg)
    l1, l2, angle, strength, coherence = eigen_analysis(A, B, C, cfg)
    return dict(gx=gx, gy=gy, A=A, B=B, C=C, lambda1=l1, lambda2=l2,
                angle=angle, strength=strength, coherence=coherence)
