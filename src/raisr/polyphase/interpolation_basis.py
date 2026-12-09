"""Exact (rational) 1-D bilinear basis for fusing interpolation and filtering."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np


class UnsupportedInterpolationError(ValueError):
    pass


class InsufficientSupportError(ValueError):
    pass


def check_interpolation(interpolation: str, coordinate_convention: str = "half_pixel") -> None:
    if interpolation != "bilinear":
        raise UnsupportedInterpolationError(
            f"exact conversion supports 'bilinear' only, got {interpolation!r}: a bicubic initial image "
            "is linear in the interior but its clamped borders are not reproduced by a single "
            "position-independent LR filter")
    if coordinate_convention != "half_pixel":
        raise UnsupportedInterpolationError(f"unsupported coordinate convention {coordinate_convention!r}")


def bilinear_taps_1d(phase_bit: int, hr_offset: int, scale: int = 2):
    """Taps [(lr_offset, weight Fraction)] of the bilinear sample at HR position (phase_bit + hr_offset)
    relative to the HR block origin of an LR pixel: t = (phase+offset+0.5)/scale - 0.5 (exact)."""
    t = Fraction(2 * (phase_bit + hr_offset) + 1, 2 * scale) - Fraction(1, 2)
    i = math.floor(t)
    f = t - i
    taps = []
    if 1 - f != 0:
        taps.append((i, 1 - f))
    if f != 0:
        taps.append((i + 1, f))
    return taps


def axis_conversion_matrix(hr_size: int, phase_bit: int, scale: int, lr_radius: int) -> np.ndarray:
    """M (hr_size, 2*lr_radius+1) with M[d + r_hr, i + lr_radius] = bilinear weight of LR offset i for HR tap d."""
    r = hr_size // 2
    n = 2 * lr_radius + 1
    M = np.zeros((hr_size, n))
    for d in range(-r, r + 1):
        for off, w in bilinear_taps_1d(phase_bit, d, scale):
            if not -lr_radius <= off <= lr_radius:
                raise InsufficientSupportError(
                    f"LR offset {off} (HR tap {d}, phase {phase_bit}) outside LR radius {lr_radius}")
            M[d + r, off + lr_radius] += float(w)
    return M
