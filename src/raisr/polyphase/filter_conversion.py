"""Exact HR-filter -> LR-polyphase-filter conversion (FP64) for bilinear interpolation."""
from __future__ import annotations

import math

import numpy as np

from .interpolation_basis import InsufficientSupportError, axis_conversion_matrix, bilinear_taps_1d


def convert_hr_filter_to_lr(hr_filter: np.ndarray, phase_x: int, phase_y: int, lr_radius: int,
                            scale: int = 2) -> np.ndarray:
    """Scalar loop conversion (the readable oracle). result[ty, tx] multiplies LR(y+ty-r, x+tx-r)."""
    hr_filter = np.asarray(hr_filter, dtype=np.float64)
    n = lr_radius * 2 + 1
    out = np.zeros((n, n))
    r = hr_filter.shape[0] // 2
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            h = hr_filter[dy + r, dx + r]
            sx = (phase_x + dx + 0.5) / scale - 0.5
            sy = (phase_y + dy + 0.5) / scale - 0.5
            ix, iy = math.floor(sx), math.floor(sy)
            fx, fy = sx - ix, sy - iy
            for ox, oy, w in ((ix, iy, (1 - fx) * (1 - fy)), (ix + 1, iy, fx * (1 - fy)),
                              (ix, iy + 1, (1 - fx) * fy), (ix + 1, iy + 1, fx * fy)):
                if w == 0.0:
                    continue
                tx, ty = ox + lr_radius, oy + lr_radius
                if not (0 <= tx < n and 0 <= ty < n):
                    raise InsufficientSupportError("Insufficient LR filter support")
                out[ty, tx] += h * w
    return out


def convert_filter_bank(hr_filters: np.ndarray, lr_radius: int, scale: int = 2) -> np.ndarray:
    """(hash, phase, hs, hs) HR filters -> (hash, tap, phase) LR runtime layout, tap row-major."""
    k = np.asarray(hr_filters, dtype=np.float64)
    hs = k.shape[-1]
    n = 2 * lr_radius + 1
    out = np.zeros((k.shape[0], n * n, scale * scale))
    for phase in range(scale * scale):
        px, py = phase & 1, phase >> 1
        My = axis_conversion_matrix(hs, py, scale, lr_radius)   # (hs, n)
        Mx = axis_conversion_matrix(hs, px, scale, lr_radius)
        w = np.einsum("ai,hab,bj->hij", My, k[:, phase], Mx)    # (hash, n, n)
        out[:, :, phase] = w.reshape(k.shape[0], n * n)
    return out


def bilinear_phase_filters(filter_size: int, scale: int = 2) -> np.ndarray:
    """(taps, 4) phase-specific bilinear interpolation filters embedded in a filter_size^2 kernel."""
    r = filter_size // 2
    out = np.zeros((filter_size * filter_size, scale * scale))
    for phase in range(scale * scale):
        px, py = phase & 1, phase >> 1
        for oy, wy in bilinear_taps_1d(py, 0, scale):
            for ox, wx in bilinear_taps_1d(px, 0, scale):
                if abs(oy) > r or abs(ox) > r:
                    raise InsufficientSupportError(
                        f"filter size {filter_size} cannot hold the bilinear phase filter")
                out[(oy + r) * filter_size + (ox + r), phase] += float(wy * wx)
    return out
