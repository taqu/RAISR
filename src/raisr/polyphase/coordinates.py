"""Pixel-phase and coordinate helpers (half-pixel convention, scale 2).

HR pixel (hx, hy) = (2*lx + px, 2*ly + py); phase = py*2 + px; phase P0..P3 raster order.
The LR sample coordinate of an HR pixel is (hx + 0.5)/2 - 0.5 = lx + (px + 0.5)/2 - 0.5.
"""
from __future__ import annotations

import numpy as np

SCALE = 2
PHASE_COUNT = 4


def phase_index(phase_x: int, phase_y: int) -> int:
    return phase_y * 2 + phase_x


def phase_xy(phase: int) -> tuple[int, int]:
    return phase & 1, phase >> 1


def hr_to_lr(hr: int, scale: int = SCALE) -> int:
    return hr // scale


def hr_phase_bit(hr: int, scale: int = SCALE) -> int:
    return hr % scale


def hr_pixel(lr_x: int, lr_y: int, phase: int) -> tuple[int, int]:
    px, py = phase_xy(phase)
    return 2 * lr_x + px, 2 * lr_y + py


def phase_offset(phase_bit: int, scale: int = SCALE) -> float:
    """Fractional LR offset of an HR output pixel relative to its LR pixel: -0.25 / +0.25."""
    return (phase_bit + 0.5) / scale - 0.5


def sample_coordinate(hr: float, scale: int = SCALE) -> float:
    return (hr + 0.5) / scale - 0.5


def phase_map(height: int, width: int, y0: int = 0, x0: int = 0) -> np.ndarray:
    """Phase index of every pixel of an HR region whose top-left ABSOLUTE HR coordinate is (y0, x0)."""
    ys = (np.arange(height) + y0) % 2
    xs = (np.arange(width) + x0) % 2
    return (ys[:, None] * 2 + xs[None, :]).astype(np.int64)


def interleave_phases(phases: np.ndarray) -> np.ndarray:
    """(h, w, 4[, c]) phase tensor -> (2h, 2w[, c]): out[2y+py, 2x+px] = phases[y, x, py*2+px]."""
    h, w = phases.shape[:2]
    tail = phases.shape[3:]
    a = phases.reshape((h, w, 2, 2) + tail)
    a = np.moveaxis(a, 2, 1)          # (h, py, w, px, ...)
    return a.reshape((2 * h, 2 * w) + tail)


def deinterleave_phases(hr: np.ndarray) -> np.ndarray:
    """Inverse of interleave_phases: (2h, 2w[, c]) -> (h, w, 4[, c]). Requires even dimensions."""
    if hr.shape[0] % 2 or hr.shape[1] % 2:
        raise ValueError("HR dimensions must be even")
    h, w = hr.shape[0] // 2, hr.shape[1] // 2
    tail = hr.shape[2:]
    a = hr.reshape((h, 2, w, 2) + tail)
    a = np.moveaxis(a, 1, 2)          # (h, w, py, px, ...)
    return a.reshape((h, w, 4) + tail)


def feature_radius(gradient_window: int, gradient_operator_radius: int = 1) -> int:
    return gradient_window // 2 + gradient_operator_radius


def required_halo(filter_size: int, gradient_window: int) -> int:
    """LR input halo shared by the filter and the feature extractor: max(filter_radius, feature_radius)."""
    return max(filter_size // 2, feature_radius(gradient_window))


def input_tile_size(thread_group: int, filter_size: int, gradient_window: int) -> int:
    """Design calculation: LR input tile edge for a `thread_group` x `thread_group` block."""
    return thread_group + 2 * required_halo(filter_size, gradient_window)


def tile_ranges(total: int, tile: int):
    if tile < 1:
        raise ValueError("tile size must be >= 1")
    return [(s, min(total, s + tile)) for s in range(0, total, tile)]
