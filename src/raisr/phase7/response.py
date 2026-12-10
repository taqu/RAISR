"""Actual constant-image reconstruction (not coefficient sums) for stored coefficient tables.

For a constant LR image the clamped patch is constant, so each output phase is ``level * sum_t w[hash, t, phase]`` up to
accumulation rounding.  This module runs the REAL pipeline (RGB -> YCbCr -> polyphase filter -> chroma reconstruction -> RGB clip)
so that raw luminance error, per-phase gain and final RGB error are measured, not inferred.

Two accumulation models are provided and reported separately:

* ``fp64``  - the CPU reference (``raisr.polyphase.inference.filter_polyphase``): FP64 accumulation of the decoded coefficients.
* ``fp32``  - shader-like: FP32 samples, FP32 coefficients, sequential tap-order accumulation with every product and sum
              rounded to FP32 (NO fused multiply-add; a GPU ``mad`` may fuse, which is an accepted, documented difference).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..color import rgb_to_ycbcr
from ..polyphase.coordinates import interleave_phases
from ..polyphase.color import reconstruct_rgb
from ..polyphase.inference import filter_polyphase
from ..polyphase.sparse import expand_sparse_weights


def filter_fp32_shader_like(lr_luma: np.ndarray, hash_map: np.ndarray, weights: np.ndarray,
                            offsets: Sequence[tuple[int, int]]) -> np.ndarray:
    """(H,W) luma, (H,W) hash, (hash, T, 4) weights, T offsets (dx,dy) in tap order -> (H,W,4) FP32 phases."""
    luma = np.asarray(lr_luma, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    offsets = list(offsets)
    if w.shape[1] != len(offsets):
        raise ValueError("tap count does not match the offset list")
    h, wd = luma.shape
    r = max((max(abs(dx), abs(dy)) for dx, dy in offsets), default=0)
    pad = np.pad(luma, r, mode="edge")
    acc = np.zeros((h, wd, 4), dtype=np.float32)
    for t, (dx, dy) in enumerate(offsets):
        sample = pad[r + dy:r + dy + h, r + dx:r + dx + wd]
        acc = acc + (sample[..., None] * w[hash_map, t, :]).astype(np.float32)   # product rounded, then sum rounded
    return acc


def dense_offsets(filter_size: int) -> list[tuple[int, int]]:
    r = filter_size // 2
    return [(kx - r, ky - r) for ky in range(filter_size) for kx in range(filter_size)]


def _one(level: float, hash_id: int, weights: np.ndarray, offsets, size: int, precision: str) -> dict:
    rgb = np.full((size, size, 3), level, dtype=np.float64)
    ycc = rgb_to_ycbcr(rgb)
    luma = ycc[..., 0]
    hmap = np.full(luma.shape, hash_id, dtype=np.int64)
    if precision == "fp64":
        radius = max(max(abs(dx), abs(dy)) for dx, dy in offsets)
        dense = expand_sparse_weights(np.asarray(weights, np.float64), offsets, radius)
        phases = filter_polyphase(luma, hmap, dense, 2 * radius + 1)
    elif precision == "fp32":
        phases = filter_fp32_shader_like(luma, hmap, weights, offsets).astype(np.float64)
    else:
        raise ValueError(precision)
    hr_luma = interleave_phases(phases)
    out_rgb = reconstruct_rgb(hr_luma, ycc[..., 1], ycc[..., 2])
    ref_y = float(luma[0, 0])
    phase_vals = phases[size // 2, size // 2, :]
    centre = hr_luma - hr_luma.mean()
    raw_err = hr_luma - ref_y
    rgb_err = np.abs(out_rgb.astype(np.float64) - level)
    return {
        "level": level, "hash": int(hash_id), "precision": precision,
        "input_luma": ref_y,
        "raw_luma_error_max_abs": float(np.abs(raw_err).max()),
        "raw_luma_error_mean": float(raw_err.mean()),
        "per_phase_dc_gain": [float(v / ref_y) if ref_y != 0 else None for v in phase_vals],
        "per_phase_output": [float(v) for v in phase_vals],
        "max_phase_to_phase_difference": float(phase_vals.max() - phase_vals.min()),
        "periodic_2x2_residual_energy": float(np.mean(centre ** 2)),
        "final_rgb_error_max_abs": float(rgb_err.max()),
        "final_rgb_error_mean_abs": float(rgb_err.mean()),
        "output_clipped_fraction": float(np.mean((hr_luma < 0) | (hr_luma > 1))),
    }


def constant_image_response(weights: np.ndarray, offsets: Sequence[tuple[int, int]], levels: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
                            natural_hash: int | None = None, size: int = 16) -> dict:
    """Run every (level, hash, precision).  ``natural_hash`` is the hash the feature extractor selects for a flat region
    (computed by the caller from the model's own feature configuration); every hash is also forced externally."""
    w = np.asarray(weights)
    hashes = list(range(w.shape[0]))
    rows = []
    for precision in ("fp64", "fp32"):
        for level in levels:
            for h in hashes:
                rows.append(_one(float(level), h, w, offsets, size, precision))
    summary = {}
    for precision in ("fp64", "fp32"):
        sel = [r for r in rows if r["precision"] == precision]
        summary[precision] = {
            "worst_raw_luma_error": max(r["raw_luma_error_max_abs"] for r in sel),
            "worst_phase_to_phase_difference": max(r["max_phase_to_phase_difference"] for r in sel),
            "worst_periodic_2x2_residual_energy": max(r["periodic_2x2_residual_energy"] for r in sel),
            "worst_final_rgb_error": max(r["final_rgb_error_max_abs"] for r in sel),
        }
        if natural_hash is not None:
            nat = [r for r in sel if r["hash"] == natural_hash]
            summary[precision]["natural_flat_hash"] = int(natural_hash)
            summary[precision]["natural_worst_raw_luma_error"] = max(r["raw_luma_error_max_abs"] for r in nat)
            summary[precision]["natural_worst_final_rgb_error"] = max(r["final_rgb_error_max_abs"] for r in nat)
    return {"rows": rows, "summary": summary, "levels": list(map(float, levels)), "forced_hashes": hashes,
            "natural_hash": natural_hash, "image_size": size}
