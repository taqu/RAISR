"""Shader-oriented FP32 reference ("CPU reference mode 3", docs/shader_numerical_validation.md).

Vectorised NumPy that mirrors shaders/RAISR.hlsl operation by operation with float32 arithmetic and the same summation order.
It is NOT a bit-exact emulation of the GPU: NumPy does not fuse multiply-adds, libm atan2f/sqrtf differ from GPU intrinsics and
DXC/driver may reorder or contract expressions. It isolates *algorithmic* and FP32-precision effects from the FP64 reference.
"""
from __future__ import annotations

import math

import numpy as np

F = np.float32
PI = F(3.14159265358979323846)


def luma_fp32(rgb32: np.ndarray, kw=(0.299, 0.587, 0.114)) -> np.ndarray:
    kr, kg, kb = (F(k) for k in kw)
    return kr * rgb32[..., 0] + kg * rgb32[..., 1] + kb * rgb32[..., 2]


def _clamp_shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = a.shape[:2]
    yi = np.clip(np.arange(h) + dy, 0, h - 1)
    xi = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[yi][:, xi]


def gradients_fp32(y: np.ndarray):
    gx = (_clamp_shift(y, 0, 1) - _clamp_shift(y, 0, -1)) * F(0.5)
    gy = (_clamp_shift(y, 1, 0) - _clamp_shift(y, -1, 0)) * F(0.5)
    return gx, gy


def gaussian_weights_fp32(window: int, sigma: float) -> np.ndarray:
    r = window // 2
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-r, r + 1)]
    t = sum(k)
    k = [v / t for v in k]
    return np.array([[a * b for b in k] for a in k], dtype=np.float64).astype(F)


def tensor_fp32(gx, gy, window: int, sigma: float):
    """Second clamp applies to the gradient field coordinates (== reference.scalar.tensor_scalar)."""
    r = window // 2
    w = gaussian_weights_fp32(window, sigma)
    A = np.zeros_like(gx); B = np.zeros_like(gx); C = np.zeros_like(gx)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            u, v = _clamp_shift(gx, j, i), _clamp_shift(gy, j, i)
            wt = w[j + r, i + r]
            A = A + wt * u * u
            B = B + wt * u * v
            C = C + wt * v * v
    return A, B, C


def eigen_fp32(A, B, C, flat_eps: float, snap_rel: float):
    """Same branch structure as RAISRHash.hlsli::ComputeFeatures. Returns lambda1, lambda2, theta, strength, coherence."""
    A, B, C = (np.asarray(v, dtype=F) for v in (A, B, C))
    flat_eps, snap_rel = F(flat_eps), F(snap_rel)
    with np.errstate(all="ignore"):
        tr = A + C
        snap = snap_rel * tr
        b = np.where(np.abs(B) <= snap, F(0), B).astype(F)
        diff = A - C
        iso = (np.abs(diff) <= snap) & (b == 0)
        delta = np.sqrt(diff * diff + F(4) * b * b).astype(F)
        l1 = (F(0.5) * (tr + delta)).astype(F)
        l2 = np.maximum(F(0.5) * (tr - delta), F(0)).astype(F)
        flat = l1 <= flat_eps
        theta = (F(0.5) * np.arctan2(F(2) * b, diff)).astype(F)
        theta = np.where(theta < 0, theta + PI, theta).astype(F)
        theta = np.where((theta >= PI) | iso, F(0), theta).astype(F)
        s1, s2 = np.sqrt(l1).astype(F), np.sqrt(l2).astype(F)
        den = s1 + s2
        coh = np.where(den > 0, (s1 - s2) / np.where(den > 0, den, F(1)), F(0)).astype(F)
    z = F(0)
    return l1, l2, np.where(flat, z, theta).astype(F), np.where(flat, z, l1).astype(F), np.where(flat, z, coh).astype(F)


def quantize_fp32(theta, strength, coherence, angle_bins, s_thr, c_thr):
    """Shader quantisation: bin = count(thresholds <= value) with FP32 thresholds; angle = min(uint((theta / pi) * bins), bins-1)."""
    theta = np.asarray(theta, dtype=F)
    with np.errstate(all="ignore"):
        a = np.minimum(((theta / PI) * F(angle_bins)).astype(np.int64), angle_bins - 1)
    s = sum((np.asarray(strength, dtype=F) >= F(t)).astype(np.int64) for t in s_thr) if len(s_thr) else np.zeros(theta.shape, np.int64)
    c = sum((np.asarray(coherence, dtype=F) >= F(t)).astype(np.int64) for t in c_thr) if len(c_thr) else np.zeros(theta.shape, np.int64)
    return a, s, c


def hash_index(a, s, c, strength_bins: int, coherence_bins: int):
    return (a * strength_bins + s) * coherence_bins + c


def filter_fp32(y32: np.ndarray, hash_map: np.ndarray, weights32: np.ndarray, filter_size: int) -> np.ndarray:
    """result[y,x,:] = sum_tap patch[tap] * w[hash,tap,:]  accumulated tap 0..T-1 in FP32 (no FMA)."""
    h, w = y32.shape
    r = filter_size // 2
    out = np.zeros((h, w, 4), dtype=F)
    for ky in range(filter_size):
        for kx in range(filter_size):
            tap = ky * filter_size + kx
            s = _clamp_shift(y32, ky - r, kx - r)
            out = out + s[..., None] * weights32[hash_map, tap, :]
    return out


def reconstruct_fp32(phases: np.ndarray, rgb32: np.ndarray, kw=(0.299, 0.587, 0.114)):
    """phases (h,w,4) raw luma; returns (hr_rgb_raw (2h,2w,3) unclipped, hr_rgb (2h,2w,3) clipped, hr_luma (2h,2w))."""
    kr, kg, kb = (F(k) for k in kw)
    y = luma_fp32(rgb32, kw)
    cb = (F(0.5) + (rgb32[..., 2] - y) / (F(2) * (F(1) - kb))).astype(F)
    cr = (F(0.5) + (rgb32[..., 0] - y) / (F(2) * (F(1) - kr))).astype(F)
    h, w = y.shape
    raw = np.zeros((2 * h, 2 * w, 3), dtype=F)
    lum = np.zeros((2 * h, 2 * w), dtype=F)
    for p in range(4):
        px, py = p & 1, p >> 1
        x0, y0 = (0 if px else -1), (0 if py else -1)
        fx, fy = (F(0.25) if px else F(0.75)), (F(0.25) if py else F(0.75))

        def bil(c):
            c00, c10 = _clamp_shift(c, y0, x0), _clamp_shift(c, y0, x0 + 1)
            c01, c11 = _clamp_shift(c, y0 + 1, x0), _clamp_shift(c, y0 + 1, x0 + 1)
            top = (F(1) - fx) * c00 + fx * c10
            bot = (F(1) - fx) * c01 + fx * c11
            return (F(1) - fy) * top + fy * bot

        l = phases[..., p]
        cbp, crp = bil(cb) - F(0.5), bil(cr) - F(0.5)
        r = l + F(2) * (F(1) - kr) * crp
        b = l + F(2) * (F(1) - kb) * cbp
        g = (l - kr * r - kb * b) / kg
        raw[py::2, px::2, 0], raw[py::2, px::2, 1], raw[py::2, px::2, 2] = r, g, b
        lum[py::2, px::2] = l
    return raw, np.clip(raw, F(0), F(1)), lum
