"""DC response analysis for RAISR polyphase filter banks (Phase 5 §10).

For a constant LR luminance value v, the reconstructed phase output is:
    output[hash, phase] = v * sum(weights[hash, :, phase])

A coefficient sum != 1 introduces luminance bias.  Different sums across the four
output phases may produce a 2×2 periodic artefact even in locally-flat regions.

This module provides:
  - dc_error()          per-(hash, phase) deviation from unit gain
  - constant_response() output luma for a list of test luminance levels
  - phase_bias_summary() per-phase statistics
  - filter_stability()   coefficient norms and conditioning per hash

All computations use FP64 regardless of the stored FP32 coefficient format.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class DcAnalysis:
    """Results of a DC response analysis on one filter bank."""
    hash_count: int
    tap_count: int
    phase_count: int   # always 4 for V3

    # shape: (hash, phase) — sums over taps
    coeff_sums: np.ndarray
    # deviations from 1.0
    dc_error: np.ndarray
    # shape: (hash,) — max |deviation| over phases
    max_dev_per_hash: np.ndarray

    # phase-aggregated stats: shape (phase,)
    per_phase_mean_sum: np.ndarray
    per_phase_min_sum: np.ndarray
    per_phase_max_sum: np.ndarray
    per_phase_max_abs_dev: np.ndarray

    # global scalars
    global_max_abs_dev: float
    global_min_sum: float
    global_max_sum: float

    # top-k hash indices sorted by max_dev_per_hash descending
    top_deviant_hashes: list[int] = field(default_factory=list)


@dataclass
class ConstantResponseResult:
    """Constant-luminance reconstruction results for one input value."""
    input_value: float
    # shape: (hash, phase)
    output: np.ndarray
    bias: np.ndarray

    @property
    def max_abs_bias(self) -> float:
        return float(np.abs(self.bias).max())

    @property
    def mean_bias(self) -> float:
        return float(self.bias.mean())


@dataclass
class FilterStabilityResult:
    """Coefficient norms and conditioning per hash bucket."""
    hash_count: int
    tap_count: int
    # shape: (hash,)
    l1_norm: np.ndarray
    l2_norm: np.ndarray
    max_abs_coeff: np.ndarray
    # shape: (hash, phase)
    min_coeff: np.ndarray
    max_coeff: np.ndarray


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------

CONSTANT_INPUT_LEVELS = (0.00, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 1.00)


def dc_error(weights: np.ndarray) -> DcAnalysis:
    """Compute per-(hash, phase) DC error from a weights array of shape (H, T, 4).

    Uses FP64 for all accumulations.
    """
    W = np.asarray(weights, dtype=np.float64)
    if W.ndim != 3 or W.shape[2] != 4:
        raise ValueError(f"weights must have shape (H, T, 4), got {W.shape}")
    H, T, R = W.shape
    sums = W.sum(axis=1)          # (H, R)
    err = sums - 1.0
    max_dev_per_hash = np.abs(err).max(axis=1)   # (H,)
    top_k = min(5, H)
    top_idx = list(np.argsort(max_dev_per_hash)[::-1][:top_k].tolist())
    return DcAnalysis(
        hash_count=H,
        tap_count=T,
        phase_count=R,
        coeff_sums=sums,
        dc_error=err,
        max_dev_per_hash=max_dev_per_hash,
        per_phase_mean_sum=sums.mean(axis=0),
        per_phase_min_sum=sums.min(axis=0),
        per_phase_max_sum=sums.max(axis=0),
        per_phase_max_abs_dev=np.abs(err).max(axis=0),
        global_max_abs_dev=float(np.abs(err).max()),
        global_min_sum=float(sums.min()),
        global_max_sum=float(sums.max()),
        top_deviant_hashes=top_idx,
    )


def constant_response(weights: np.ndarray,
                      levels: tuple[float, ...] = CONSTANT_INPUT_LEVELS,
                      ) -> list[ConstantResponseResult]:
    """Evaluate the filter bank output for each constant luminance level in *levels*.

    For a constant input v, patch values are all v, so output = v * sum(w).
    """
    W = np.asarray(weights, dtype=np.float64)
    sums = W.sum(axis=1)   # (H, R)
    results = []
    for v in levels:
        out = v * sums
        results.append(ConstantResponseResult(
            input_value=v,
            output=out,
            bias=out - v,
        ))
    return results


def filter_stability(weights: np.ndarray) -> FilterStabilityResult:
    """Coefficient L1/L2 norms and extrema per hash bucket."""
    W = np.asarray(weights, dtype=np.float64)
    H, T, R = W.shape
    return FilterStabilityResult(
        hash_count=H,
        tap_count=T,
        l1_norm=np.abs(W).sum(axis=(1, 2)),          # (H,)
        l2_norm=np.sqrt((W ** 2).sum(axis=(1, 2))),  # (H,)
        max_abs_coeff=np.abs(W).max(axis=(1, 2)),    # (H,)
        min_coeff=W.min(axis=1),                     # (H, R)
        max_coeff=W.max(axis=1),                     # (H, R)
    )


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def print_dc_summary(analysis: DcAnalysis, model_name: str = "") -> None:
    label = f" ({model_name})" if model_name else ""
    print(f"DC response analysis{label}")
    print(f"  hashes={analysis.hash_count}  taps={analysis.tap_count}")
    print(f"  global max|deviation from 1.0| : {analysis.global_max_abs_dev:.6e}")
    print(f"  global coeff_sum range         : [{analysis.global_min_sum:.8f}, {analysis.global_max_sum:.8f}]")
    print()
    labels = ["p0 (x=0,y=0)", "p1 (x=1,y=0)", "p2 (x=0,y=1)", "p3 (x=1,y=1)"]
    print("Per-phase coefficient sum statistics:")
    for p in range(analysis.phase_count):
        print(f"  {labels[p]}:  mean={analysis.per_phase_mean_sum[p]:.8f}"
              f"  min={analysis.per_phase_min_sum[p]:.8f}"
              f"  max={analysis.per_phase_max_sum[p]:.8f}"
              f"  max|dev|={analysis.per_phase_max_abs_dev[p]:.6e}")
    print()
    print(f"Top-{len(analysis.top_deviant_hashes)} hashes by max|deviation|:")
    for h in analysis.top_deviant_hashes:
        sums = [f"{analysis.coeff_sums[h, p]:.6f}" for p in range(4)]
        print(f"  hash {h:3d}: sums={sums}  max|dev|={analysis.max_dev_per_hash[h]:.6e}")


def print_constant_response(results: list[ConstantResponseResult]) -> None:
    print("Constant-luminance output response:")
    for r in results:
        print(f"  v={r.input_value:.2f}:  mean_bias={r.mean_bias:.4e}"
              f"  max|bias|={r.max_abs_bias:.4e}")


def dc_analysis_to_dict(analysis: DcAnalysis) -> dict:
    """Serialise DcAnalysis to a JSON-compatible dictionary."""
    return {
        "hash_count": analysis.hash_count,
        "tap_count": analysis.tap_count,
        "phase_count": analysis.phase_count,
        "global_max_abs_deviation": analysis.global_max_abs_dev,
        "global_min_sum": analysis.global_min_sum,
        "global_max_sum": analysis.global_max_sum,
        "per_phase": [
            {
                "phase": p,
                "mean_sum": float(analysis.per_phase_mean_sum[p]),
                "min_sum": float(analysis.per_phase_min_sum[p]),
                "max_sum": float(analysis.per_phase_max_sum[p]),
                "max_abs_deviation": float(analysis.per_phase_max_abs_dev[p]),
            }
            for p in range(analysis.phase_count)
        ],
        "top_deviant_hashes": [
            {
                "hash": int(h),
                "max_abs_deviation": float(analysis.max_dev_per_hash[h]),
                "coeff_sums": [float(analysis.coeff_sums[h, p]) for p in range(4)],
            }
            for h in analysis.top_deviant_hashes
        ],
    }
