"""Phase-specific bilinear chroma sampling and HR RGB reconstruction without an upscaled chroma image."""
from __future__ import annotations

import numpy as np

from ..color import ycbcr_to_rgb
from .coordinates import interleave_phases
from .filter_conversion import bilinear_phase_filters

_BIL3 = bilinear_phase_filters(3)          # (9, 4): the same four phase coordinates as luma


def phase_bilinear_padded(pad: np.ndarray, y0: int, y1: int, w: int) -> np.ndarray:
    """pad = LR channel padded by 1 (clamp). Rows y0:y1 of the LR image -> (y1-y0, w, 4) phase samples."""
    out = np.zeros((y1 - y0, w, 4))
    for ty in range(3):
        for tx in range(3):
            win = pad[y0 + ty:y1 + ty, tx:tx + w]
            out += win[..., None] * _BIL3[ty * 3 + tx]
    return out


def phase_bilinear(chan: np.ndarray) -> np.ndarray:
    chan = np.asarray(chan, dtype=np.float64)
    return phase_bilinear_padded(np.pad(chan, 1, mode="edge"), 0, chan.shape[0], chan.shape[1])


def reconstruct_rgb(luma_hr: np.ndarray, cb_lr: np.ndarray, cr_lr: np.ndarray, tile_rows: int = 32):
    """HR luma (2H,2W) + LR chroma -> float32 HR RGB, clipped to [0,1], processed in LR row strips.
    Returns (rgb, unclipped_luma_out_of_range_ratio is computed by the caller)."""
    h, w = cb_lr.shape
    out = np.empty((2 * h, 2 * w, 3), dtype=np.float32)
    pcb, pcr = np.pad(cb_lr, 1, mode="edge"), np.pad(cr_lr, 1, mode="edge")
    for y0 in range(0, h, tile_rows):
        y1 = min(h, y0 + tile_rows)
        ly = luma_hr[2 * y0:2 * y1].reshape(y1 - y0, 2, w, 2).transpose(0, 2, 1, 3).reshape(y1 - y0, w, 4)
        ycc = np.stack([ly, phase_bilinear_padded(pcb, y0, y1, w), phase_bilinear_padded(pcr, y0, y1, w)], -1)
        rgb = np.clip(ycbcr_to_rgb(ycc), 0.0, 1.0)                      # (r, w, 4, 3)
        out[2 * y0:2 * y1] = interleave_phases(rgb).astype(np.float32)
    return out
