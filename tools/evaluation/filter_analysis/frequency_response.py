"""
Stage 10.5.8 — Filter frequency response and coefficient analysis.

Analyzes RAISR polyphase filter coefficients:
  - Coefficient distribution per model
  - Per-polyphase frequency response
  - Passband gain, high-frequency amplification
  - Directional anisotropy
  - Comparison between R1 and D1 models
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Coefficient analysis
# ---------------------------------------------------------------------------

def analyze_coefficients(weights: np.ndarray, metadata: dict) -> dict:
    """
    Analyze RAISR filter coefficients.

    Args:
        weights: (n_buckets, n_taps, n_phases) float64 filter weights.
        metadata: model metadata dict.

    Returns dict with coefficient statistics.
    """
    n_buckets, n_taps, n_phases = weights.shape

    # Flatten for global statistics
    flat = weights.ravel()

    # Per-phase aggregation
    phase_stats = []
    for p in range(n_phases):
        pw = weights[:, :, p]
        phase_stats.append({
            "phase": p,
            "mean": float(np.mean(pw)),
            "std": float(np.std(pw)),
            "min": float(np.min(pw)),
            "max": float(np.max(pw)),
            "l1_norm": float(np.mean(np.abs(pw))),
            "l2_norm": float(np.sqrt(np.mean(pw ** 2))),
            "coeff_sum": float(np.mean(np.sum(pw, axis=1))),  # mean over buckets
            "positive_frac": float(np.mean(pw > 0)),
            "negative_frac": float(np.mean(pw < 0)),
        })

    # Per-bucket aggregation
    bucket_sums = np.sum(weights, axis=(1, 2)) / n_phases  # mean DC gain per bucket
    bucket_l2 = np.sqrt(np.mean(weights ** 2, axis=(1, 2)))

    # DC gain check: sum of all taps should be ~1.0 for a valid reconstruction filter
    tap_sums = np.mean(np.sum(weights, axis=1), axis=0)  # (n_phases,)

    return {
        "n_buckets": n_buckets,
        "n_taps": n_taps,
        "n_phases": n_phases,
        "total_coefficients": int(flat.size),
        "global": {
            "mean": float(np.mean(flat)),
            "std": float(np.std(flat)),
            "min": float(np.min(flat)),
            "max": float(np.max(flat)),
            "l1_norm": float(np.mean(np.abs(flat))),
            "l2_norm": float(np.sqrt(np.mean(flat ** 2))),
            "positive_fraction": float(np.mean(flat > 0)),
            "negative_fraction": float(np.mean(flat < 0)),
        },
        "dc_gain": {
            "per_phase": [float(x) for x in tap_sums],
            "mean": float(np.mean(tap_sums)),
            "std": float(np.std(tap_sums)),
        },
        "per_phase": phase_stats,
        "bucket_summary": {
            "dc_gain_mean": float(np.mean(bucket_sums)),
            "dc_gain_std": float(np.std(bucket_sums)),
            "l2_mean": float(np.mean(bucket_l2)),
            "l2_std": float(np.std(bucket_l2)),
        },
    }


# ---------------------------------------------------------------------------
# Frequency response (per polyphase)
# ---------------------------------------------------------------------------

def compute_frequency_response(
    weights: np.ndarray,
    tap_offsets_x: list[int],
    tap_offsets_y: list[int],
    phase_idx: int = 0,
    bucket_idx: int = 0,
    n_freq: int = 64,
) -> dict:
    """
    Compute 2D frequency response for a fixed (bucket, phase).

    H_p(ωx, ωy) = Σ_k h_p[k] * exp(-i * (ωx*dx[k] + ωy*dy[k]))

    Args:
        weights: (n_buckets, n_taps, n_phases)
        tap_offsets_x, tap_offsets_y: tap spatial offsets
        phase_idx: which polyphase to analyze
        bucket_idx: which hash bucket to analyze
        n_freq: frequency resolution (n_freq × n_freq grid)

    Returns dict with:
        response_magnitude: (n_freq, n_freq) float32
        wx: (n_freq,) frequencies
        wy: (n_freq,) frequencies
        dc_gain: float
        passband_gain: float
        high_freq_gain: float
    """
    h = weights[bucket_idx, :, phase_idx]  # (n_taps,)
    dx = np.asarray(tap_offsets_x, dtype=np.float64)
    dy = np.asarray(tap_offsets_y, dtype=np.float64)

    # Frequency grid: [-π, π]
    freqs = np.linspace(-np.pi, np.pi, n_freq, endpoint=False)
    wx = freqs
    wy = freqs

    # Evaluate H(ωx, ωy) for all frequency pairs
    # H = Σ h[k] * exp(-i*(ωx*dx[k] + ωy*dy[k]))
    WX, WY = np.meshgrid(wx, wy)  # (n_freq, n_freq)
    # Outer: (n_freq, n_freq, n_taps)
    phase_term = (WX[:, :, np.newaxis] * dx[np.newaxis, np.newaxis, :]
                  + WY[:, :, np.newaxis] * dy[np.newaxis, np.newaxis, :])
    # H = Σ h * exp(-i * phase_term)
    H = np.sum(h[np.newaxis, np.newaxis, :] * np.exp(-1j * phase_term), axis=2)
    mag = np.abs(H).astype(np.float32)

    dc_gain = float(mag[n_freq // 2, n_freq // 2])

    # Passband: low frequencies (< π/4)
    dist = np.sqrt(WX ** 2 + WY ** 2)
    passband_mask = dist < np.pi / 4
    passband_gain = float(np.mean(mag[passband_mask]))

    # High frequency: > 3π/4
    hf_mask = dist > 3 * np.pi / 4
    high_freq_gain = float(np.mean(mag[hf_mask])) if hf_mask.any() else 0.0

    # Nyquist gain (ω = π)
    nyquist_gain = float(np.mean(np.abs(H[0, :] + H[-1, :] + H[:, 0] + H[:, -1])) / 4)

    return {
        "bucket": bucket_idx,
        "phase": phase_idx,
        "dc_gain": dc_gain,
        "passband_gain": passband_gain,
        "high_freq_gain": high_freq_gain,
        "nyquist_gain": nyquist_gain,
        "response_magnitude": mag.tolist(),
        "wx": wx.tolist(),
        "wy": wy.tolist(),
        "n_freq": n_freq,
    }


# ---------------------------------------------------------------------------
# Impulse response
# ---------------------------------------------------------------------------

def compute_impulse_response(
    weights: np.ndarray,
    tap_offsets_x: list[int],
    tap_offsets_y: list[int],
    phase_idx: int = 0,
    bucket_idx: int = 0,
    output_size: int = 32,
) -> dict:
    """
    Compute impulse response of the RAISR filter.

    For a Dirac delta input at LR pixel (0,0), compute the
    output HR image contribution.
    """
    h = weights[bucket_idx, :, phase_idx]
    dx = np.asarray(tap_offsets_x, dtype=np.int32)
    dy = np.asarray(tap_offsets_y, dtype=np.int32)

    half = output_size // 2
    impulse_hr = np.zeros((output_size, output_size), dtype=np.float32)

    # For a single LR pixel at (0, 0):
    # HR pixel at (py, px) = phase_y*2 + 0, phase_x*2 + 0 (for phase 0)
    # Actually for polyphase filter, the output at HR position (y,x) is:
    # phase = (y%2)*2 + (x%2)
    # h_p = weights[bucket, :, phase]
    # output += Σ_k h_p[k] * lr[y//2 + dy[k], x//2 + dx[k]]
    # For impulse at (0,0), only tap k with dy[k]==0, dx[k]==0 contributes per phase

    for ky in range(output_size):
        for kx in range(output_size):
            lr_y = ky // 2 - half // 2
            lr_x = kx // 2 - half // 2
            phase = (ky % 2) * 2 + (kx % 2)
            hp = weights[bucket_idx, :, phase]
            # LR position relative to the contributing tap
            # input = Σ_k hp[k] * lr[lr_y - dy[k], lr_x - dx[k]]
            for k in range(len(dx)):
                src_y = lr_y - dy[k]
                src_x = lr_x - dx[k]
                if src_y == 0 and src_x == 0:
                    impulse_hr[ky, kx] += float(hp[k])

    return {
        "bucket": bucket_idx,
        "phase": phase_idx,
        "impulse_response": impulse_hr.tolist(),
        "output_size": output_size,
        "note": "Response to a single LR pixel impulse at (0,0)",
    }


# ---------------------------------------------------------------------------
# Step edge response
# ---------------------------------------------------------------------------

def compute_step_response(
    weights: np.ndarray,
    tap_offsets_x: list[int],
    tap_offsets_y: list[int],
    bucket_idx: int = 0,
    width: int = 64,
) -> dict:
    """
    Compute horizontal step edge response (1D slice through vertical edge).

    LR input: 0 for x<0, 1 for x≥0
    Returns the HR output along the horizontal axis for all phases.
    """
    dx = np.asarray(tap_offsets_x, dtype=np.int32)
    dy = np.asarray(tap_offsets_y, dtype=np.int32)

    # LR image: step at x=0
    lr_step = np.zeros((32, width + 20), dtype=np.float32)
    lr_step[:, lr_step.shape[1] // 2:] = 1.0

    out_w = width
    hr_step = np.zeros((32 * 2, out_w * 2), dtype=np.float32)
    ctr_lr_x = lr_step.shape[1] // 2
    ctr_lr_y = 16

    for hy in range(ctr_lr_y * 2 - 4, ctr_lr_y * 2 + 4):
        for hx in range(0, out_w * 2):
            lr_y = hy // 2
            lr_x = hx // 2
            phase = (hy % 2) * 2 + (hx % 2)
            hp = weights[bucket_idx, :, phase]
            val = 0.0
            for k in range(len(dx)):
                sy = np.clip(lr_y + dy[k], 0, lr_step.shape[0] - 1)
                sx = np.clip(lr_x + dx[k], 0, lr_step.shape[1] - 1)
                val += float(hp[k]) * float(lr_step[sy, sx])
            hr_step[hy, hx] = val

    # Extract center row profile
    ctr_hr_y = ctr_lr_y * 2
    profile = hr_step[ctr_hr_y, :].tolist()

    # Measure overshoot and undershoot
    p = np.array(profile)
    idx_step = out_w  # center of output
    before = float(np.mean(p[:idx_step - 4]))
    after = float(np.mean(p[idx_step + 4:]))
    overshoot = float(np.max(p[idx_step - 2:idx_step + 10]) - after) if after > before else 0.0
    undershoot = float(before - np.min(p[idx_step - 10:idx_step + 2])) if after > before else 0.0

    return {
        "bucket": bucket_idx,
        "step_profile": profile,
        "overshoot": overshoot,
        "undershoot": undershoot,
        "step_location": out_w,
    }


# ---------------------------------------------------------------------------
# Full model analysis
# ---------------------------------------------------------------------------

def _infer_tap_offsets(n_taps: int, metadata: dict) -> tuple[list[int], list[int]]:
    """Infer tap offsets from tap count when not stored in metadata."""
    ox = metadata.get("tap_offsets_x", [])
    oy = metadata.get("tap_offsets_y", [])
    if ox and oy:
        return list(ox), list(oy)

    # Infer from tap count: 25 → 5×5 dense, 9 → 3×3 dense, 13 → D13 sparse
    if n_taps == 25:
        # 5×5 dense
        offsets = [(x, y) for y in range(-2, 3) for x in range(-2, 3)]
        return [o[0] for o in offsets], [o[1] for o in offsets]
    elif n_taps == 9:
        # 3×3 dense
        offsets = [(x, y) for y in range(-1, 2) for x in range(-1, 2)]
        return [o[0] for o in offsets], [o[1] for o in offsets]
    elif n_taps == 13:
        # D13 sparse (diamond/cross pattern used in RAISR)
        offsets_x = [0, -1, 0, 1, -2, -1, 0, 1, 2, -1, 0, 1, 0]
        offsets_y = [-2, -1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1, 2]
        return offsets_x, offsets_y
    else:
        # Generic square support
        import math
        side = int(math.ceil(math.sqrt(n_taps)))
        half = side // 2
        offsets = [(x, y) for y in range(-half, half + 1) for x in range(-half, half + 1)]
        return [o[0] for o in offsets[:n_taps]], [o[1] for o in offsets[:n_taps]]


def analyze_model(model_path: str, n_freq: int = 32) -> dict:
    """
    Full coefficient and frequency response analysis for a RAISR model.

    Args:
        model_path: path to polyphase .npz model
        n_freq: frequency grid resolution

    Returns complete analysis dict.
    """
    import numpy as np
    import json

    data = np.load(model_path, allow_pickle=True)
    weights = data["weights"].astype(np.float64)
    metadata_raw = data["metadata"].item()
    if isinstance(metadata_raw, str):
        metadata = json.loads(metadata_raw)
    else:
        metadata = metadata_raw

    n_taps = weights.shape[1]
    tap_offsets_x, tap_offsets_y = _infer_tap_offsets(n_taps, metadata)

    n_buckets, n_taps, n_phases = weights.shape

    coeff_analysis = analyze_coefficients(weights, metadata)

    # Frequency response for representative buckets
    freq_responses = []
    # Analyze a few representative buckets: flat (0), edge (n//4), angled (n//2)
    sample_buckets = [0, n_buckets // 4, n_buckets // 2, n_buckets - 1]
    for b in sample_buckets:
        for p in range(min(n_phases, 2)):
            fr = compute_frequency_response(
                weights, tap_offsets_x, tap_offsets_y,
                phase_idx=p, bucket_idx=b, n_freq=n_freq,
            )
            # Remove large arrays for storage
            fr.pop("response_magnitude", None)
            fr.pop("wx", None)
            fr.pop("wy", None)
            freq_responses.append(fr)

    # Step response for first bucket
    step_resp = {}
    if tap_offsets_x and tap_offsets_y:
        try:
            step_resp = compute_step_response(weights, tap_offsets_x, tap_offsets_y)
            step_resp.pop("step_profile", None)  # too large
        except Exception as e:
            step_resp = {"error": str(e)}

    return {
        "model_path": model_path,
        "model_fingerprint": metadata.get("model_fingerprint", ""),
        "n_buckets": n_buckets,
        "n_taps": n_taps,
        "n_phases": n_phases,
        "kernel_support": metadata.get("kernel_support", ""),
        "hash_config": {
            "angle_bins": metadata.get("angle_bins"),
            "strength_bins": metadata.get("strength_bins"),
            "coherence_bins": metadata.get("coherence_bins"),
        },
        "coefficient_analysis": coeff_analysis,
        "frequency_response_summary": freq_responses,
        "step_response": step_resp,
    }
