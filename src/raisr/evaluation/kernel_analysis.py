"""Kernel support analysis utilities for Phase 5 (§40–§43).

Provides:
  - halo_table()           required LR halo per kernel + feature config
  - cost_table()           theoretical MACs, coefficient storage per candidate
  - symmetry_check()       D4 symmetry validation
  - bilinear_prior_taps()  phase-specific bilinear tap weights for a support
  - constraint_feasibility() checks DC and first-moment constraint rank
"""
from __future__ import annotations

import numpy as np

from .dc_response import CONSTANT_INPUT_LEVELS
from ..polyphase.kernel_support import KernelSupport, PHASE5_CANDIDATES


# ---------------------------------------------------------------------------
# Halo requirements (§17)
# ---------------------------------------------------------------------------

def required_halo(ks: KernelSupport, *, gradient_window: int = 3) -> int:
    """Full required LR input halo covering both filter taps and feature extraction.

    feature_halo = gradient_radius + tensor_window_radius
                 = 1 + (gradient_window // 2)
    """
    gradient_radius = 1
    tensor_radius = gradient_window // 2
    feature_halo = gradient_radius + tensor_radius
    return max(ks.radius, feature_halo)


def halo_table(kernels: list[KernelSupport], gradient_window: int = 3) -> list[dict]:
    rows = []
    for ks in kernels:
        rows.append({
            "name": ks.name,
            "tap_count": ks.tap_count,
            "filter_radius": ks.radius,
            "feature_halo": gradient_window // 2 + 1,
            "required_lr_halo": required_halo(ks, gradient_window=gradient_window),
        })
    return rows


# ---------------------------------------------------------------------------
# Cost model (§29)
# ---------------------------------------------------------------------------

def macs_per_lr_pixel(ks: KernelSupport) -> int:
    """FP32 multiply-accumulate operations per LR pixel (4 output phases × tap_count)."""
    return ks.tap_count * 4


def coefficient_bytes_fp32(ks: KernelSupport, hash_count: int) -> int:
    """FP32 coefficient storage in bytes: hash × taps × 4 phases × 4 bytes."""
    return hash_count * ks.tap_count * 4 * 4


def coefficient_bytes_fp16(ks: KernelSupport, hash_count: int) -> int:
    """Projected FP16 coefficient storage (Phase 7 planning only)."""
    return hash_count * ks.tap_count * 4 * 2


def cost_table(kernels: list[KernelSupport], hash_count: int = 48) -> list[dict]:
    rows = []
    for ks in kernels:
        fp32 = coefficient_bytes_fp32(ks, hash_count)
        rows.append({
            "name": ks.name,
            "tap_count": ks.tap_count,
            "hash_count": hash_count,
            "macs_per_lr_pixel": macs_per_lr_pixel(ks),
            "fp32_bytes": fp32,
            "fp32_kib": fp32 / 1024,
            "fp16_bytes": coefficient_bytes_fp16(ks, hash_count),  # future planning only
        })
    return rows


def phase5_candidate_cost_table() -> list[dict]:
    """Cost table for the full Phase 5 mandatory candidate matrix (§28/§29)."""
    candidate_hash_counts = {
        "P00": 48, "P01": 8, "P02": 32, "P03": 48, "P04": 48, "P05": 16,
        "P06": 48, "P07": 48, "P08": 16, "P09": 32, "P10": 72, "P11": 144,
        "P12": 216, "P13": 48, "P14": 1,
    }
    rows = []
    for pid, ks in PHASE5_CANDIDATES.items():
        h = candidate_hash_counts[pid]
        fp32 = coefficient_bytes_fp32(ks, h)
        rows.append({
            "id": pid,
            "kernel": ks.name,
            "tap_count": ks.tap_count,
            "hash_count": h,
            "macs_per_lr_pixel": macs_per_lr_pixel(ks),
            "fp32_kib": round(fp32 / 1024, 6),
        })
    return rows


# ---------------------------------------------------------------------------
# Symmetry verification (§16.6)
# ---------------------------------------------------------------------------

def symmetry_errors(ks: KernelSupport) -> list[str]:
    """Return a list of symmetry violation descriptions (empty list = fully D4-symmetric)."""
    s = set(ks.offsets)
    errors = []
    for dx, dy in ks.offsets:
        if (-dy, dx) not in s:
            errors.append(f"({dx},{dy}) missing 90° rotation ({-dy},{dx})")
        if (-dx, -dy) not in s:
            errors.append(f"({dx},{dy}) missing 180° rotation ({-dx},{-dy})")
        if (dy, -dx) not in s:
            errors.append(f"({dx},{dy}) missing 270° rotation ({dy},{-dx})")
        if (-dx, dy) not in s:
            errors.append(f"({dx},{dy}) missing horizontal reflection ({-dx},{dy})")
    return errors


# ---------------------------------------------------------------------------
# Bilinear prior coefficients for a sparse support (§18.1)
# ---------------------------------------------------------------------------

def bilinear_prior_for_support(
    ks: KernelSupport,
    scale: int = 2,
    phase_count: int = 4,
) -> np.ndarray:
    """Compute phase-specific bilinear-prior tap weights for a sparse support.

    Returns array of shape (tap_count, phase_count) in the same tap order as
    ks.offsets.  Uses the half-pixel 2× coordinate convention.

    For phase p (px = p & 1, py = p >> 1) the HR pixel centre in LR space is:
        x_lr = -0.25 + 0.5 * px
        y_lr = -0.25 + 0.5 * py

    The bilinear weight for LR tap at (dx, dy) is the product of the two 1D
    hat functions:  w = hat(x_lr - dx) * hat(y_lr - dy)
    where hat(u) = max(0, 1 - |u|).
    """
    offs = np.array(ks.offsets, dtype=np.float64)  # (T, 2)
    T = len(offs)
    prior = np.zeros((T, phase_count), dtype=np.float64)
    for p in range(phase_count):
        px_bit = p & 1
        py_bit = p >> 1
        x_lr = -0.25 + 0.5 * px_bit
        y_lr = -0.25 + 0.5 * py_bit
        wx = np.maximum(0.0, 1.0 - np.abs(x_lr - offs[:, 0]))
        wy = np.maximum(0.0, 1.0 - np.abs(y_lr - offs[:, 1]))
        prior[:, p] = wx * wy
    return prior


def check_prior_feasibility(ks: KernelSupport) -> bool:
    """True if the support can represent the bilinear prior (prior sum ≈ 1 for each phase)."""
    prior = bilinear_prior_for_support(ks)
    return bool(np.allclose(prior.sum(axis=0), 1.0, atol=1e-10))


# ---------------------------------------------------------------------------
# Constraint feasibility (§18.2)
# ---------------------------------------------------------------------------

def dc_constraint_matrix(tap_count: int) -> np.ndarray:
    """C: (tap_count, 1) column of ones — imposes sum(w) = 1."""
    return np.ones((tap_count, 1), dtype=np.float64)


def first_moment_constraint_matrix(ks: KernelSupport, phase_count: int = 4) -> np.ndarray:
    """C: (tap_count, 3) for DC + first moment constraints.

    Rows correspond to taps in ks.offsets order.
    Columns: [1 (DC), dx (x-moment), dy (y-moment)].
    """
    offs = np.array(ks.offsets, dtype=np.float64)
    C = np.column_stack([
        np.ones(len(offs)),
        offs[:, 0],
        offs[:, 1],
    ])
    return C


def constraint_rank(ks: KernelSupport, with_first_moment: bool = True) -> dict:
    """Check the rank of the DC (and optionally first-moment) constraint matrix."""
    if with_first_moment:
        C = first_moment_constraint_matrix(ks)
        label = "DC + first_moment"
    else:
        C = dc_constraint_matrix(ks.tap_count)
        label = "DC only"
    rank = int(np.linalg.matrix_rank(C))
    return {
        "constraint": label,
        "tap_count": ks.tap_count,
        "constraint_rank": rank,
        "n_constraints": C.shape[1],
        "feasible": rank == C.shape[1],
    }
