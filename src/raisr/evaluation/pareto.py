"""Pareto frontier analysis for Phase 5 quality-versus-performance evaluation (§49).

A candidate A nominally dominates B when:
    quality_A >= quality_B  AND  gpu_time_A <= gpu_time_B
with at least one strict improvement.

Provides:
  - dominates()          pairwise nominal domination check
  - pareto_frontier()    non-dominated subset
  - domination_status()  classify each candidate as FRONT / DOMINATED
  - bootstrap_ci()       paired per-image confidence intervals
  - CandidateResult      data class for one evaluated candidate
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence
import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ApprovalStatus(str, Enum):
    VALIDATED_WITHIN_BUDGET = "VALIDATED_WITHIN_BUDGET"
    PROMISING_BUT_INCONCLUSIVE = "PROMISING_BUT_INCONCLUSIVE"
    OUTSIDE_BUDGET = "OUTSIDE_BUDGET"
    NOT_EVALUATED = "NOT_EVALUATED"


class DominationStatus(str, Enum):
    PARETO_FRONT = "PARETO_FRONT"
    DOMINATED = "DOMINATED"


@dataclass
class CandidateResult:
    """Measured results for one candidate configuration."""
    candidate_id: str                   # e.g. "P03", "d13_8x3x2"
    kernel_name: str = ""
    hash_count: int = 0
    tap_count: int = 0

    # GPU performance (median, ms) — None = not measured
    gpu_time_median_ms: float | None = None
    gpu_time_p1_ms: float | None = None
    gpu_time_p99_ms: float | None = None
    gpu_time_std_ms: float | None = None
    gpu_format: str = "rgba32f"         # resource format used for the measurement

    # Quality metrics — None = not measured
    psnr_luma_db: float | None = None
    ssim_luma: float | None = None
    psnr_rgb_db: float | None = None

    # Approval / classification
    approval_status: ApprovalStatus = ApprovalStatus.NOT_EVALUATED
    domination_status: DominationStatus | None = None

    # Free-form notes
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Domination logic
# ---------------------------------------------------------------------------

def dominates(a: CandidateResult, b: CandidateResult,
              quality_attr: str = "psnr_luma_db",
              time_attr: str = "gpu_time_median_ms") -> bool:
    """True when A nominally dominates B: at least as good on both axes, strictly better on one.

    Returns False if either result is missing data for the relevant attributes.
    """
    qa = getattr(a, quality_attr)
    qb = getattr(b, quality_attr)
    ta = getattr(a, time_attr)
    tb = getattr(b, time_attr)
    if qa is None or qb is None or ta is None or tb is None:
        return False
    at_least_as_good = qa >= qb and ta <= tb
    strictly_better = qa > qb or ta < tb
    return at_least_as_good and strictly_better


def pareto_frontier(
    candidates: list[CandidateResult],
    quality_attr: str = "psnr_luma_db",
    time_attr: str = "gpu_time_median_ms",
) -> list[CandidateResult]:
    """Return the non-dominated subset (candidates not dominated by any other)."""
    front = []
    for cand in candidates:
        dominated = any(
            dominates(other, cand, quality_attr, time_attr)
            for other in candidates
            if other is not cand
        )
        if not dominated:
            front.append(cand)
    return front


def classify_domination(
    candidates: list[CandidateResult],
    quality_attr: str = "psnr_luma_db",
    time_attr: str = "gpu_time_median_ms",
) -> list[CandidateResult]:
    """Tag each candidate with its domination status in-place and return the list."""
    front = {c.candidate_id for c in pareto_frontier(candidates, quality_attr, time_attr)}
    for c in candidates:
        c.domination_status = (
            DominationStatus.PARETO_FRONT if c.candidate_id in front
            else DominationStatus.DOMINATED
        )
    return candidates


# ---------------------------------------------------------------------------
# Statistical evaluation (§46)
# ---------------------------------------------------------------------------

def bootstrap_paired_ci(
    differences: Sequence[float],
    *,
    n_iter: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap confidence interval for the mean paired difference.

    differences[i] = metric_A[i] - metric_B[i] for image i.
    Returns dict with keys: mean, median, ci_low, ci_high, regression_freq.
    """
    rng = np.random.default_rng(seed)
    diffs = np.asarray(differences, dtype=np.float64)
    n = len(diffs)
    boot_means = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_means[i] = sample.mean()
    alpha = (1.0 - confidence) / 2.0
    ci_low = float(np.quantile(boot_means, alpha))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha))
    return {
        "mean": float(diffs.mean()),
        "median": float(np.median(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "confidence": confidence,
        "n_images": n,
        "n_iter": n_iter,
        "seed": seed,
        "regression_freq": float((diffs < 0).mean()),
        "worst_regression": float(diffs.min()),
    }


def classify_approval(
    candidate: CandidateResult,
    reference: CandidateResult,
    psnr_budget_db: float,
    ssim_budget: float,
    ci_result: dict | None = None,
) -> ApprovalStatus:
    """Classify a candidate against quality budgets (§47).

    If ci_result is provided, requires that ci_low > -psnr_budget_db for
    statistical approval; otherwise classifies as PROMISING_BUT_INCONCLUSIVE.
    """
    if candidate.psnr_luma_db is None or reference.psnr_luma_db is None:
        return ApprovalStatus.NOT_EVALUATED
    psnr_loss = reference.psnr_luma_db - candidate.psnr_luma_db
    ssim_ok = True
    if candidate.ssim_luma is not None and reference.ssim_luma is not None:
        ssim_ok = (reference.ssim_luma - candidate.ssim_luma) <= ssim_budget
    mean_ok = psnr_loss <= psnr_budget_db and ssim_ok
    if not mean_ok:
        return ApprovalStatus.OUTSIDE_BUDGET
    if ci_result is None:
        return ApprovalStatus.PROMISING_BUT_INCONCLUSIVE
    if ci_result["ci_low"] >= -psnr_budget_db:
        return ApprovalStatus.VALIDATED_WITHIN_BUDGET
    return ApprovalStatus.PROMISING_BUT_INCONCLUSIVE


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def candidate_to_dict(c: CandidateResult) -> dict:
    return {
        "candidate_id": c.candidate_id,
        "kernel_name": c.kernel_name,
        "hash_count": c.hash_count,
        "tap_count": c.tap_count,
        "gpu_time_median_ms": c.gpu_time_median_ms,
        "gpu_time_p1_ms": c.gpu_time_p1_ms,
        "gpu_time_p99_ms": c.gpu_time_p99_ms,
        "gpu_format": c.gpu_format,
        "psnr_luma_db": c.psnr_luma_db,
        "ssim_luma": c.ssim_luma,
        "approval_status": c.approval_status.value,
        "domination_status": c.domination_status.value if c.domination_status else None,
        "notes": c.notes,
    }


def save_frontier(candidates: list[CandidateResult], path) -> None:
    import pathlib
    pathlib.Path(path).write_text(
        json.dumps([candidate_to_dict(c) for c in candidates], indent=2),
        encoding="utf-8",
    )
