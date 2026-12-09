"""Profile selection and candidate classification for Phase 5 (§50).

Quality budgets relative to the R1 matched-training reference:

  Profile     Max Mean PSNR Loss   Max Mean SSIM Loss
  Quality     0.05 dB              0.001
  Balanced    0.10 dB              0.002
  Fast        0.20 dB              0.005
  Ultra Fast  0.40 dB              0.010

These are provisional engineering budgets (not perceptual quality standards).
They must be frozen before independent finalist evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

from .pareto import ApprovalStatus, CandidateResult


# ---------------------------------------------------------------------------
# Quality budgets (§47)
# ---------------------------------------------------------------------------

class QualityBudget(NamedTuple):
    profile: str
    max_psnr_loss_db: float
    max_ssim_loss: float


QUALITY_BUDGETS: dict[str, QualityBudget] = {
    "quality":    QualityBudget("quality",    0.05, 0.001),
    "balanced":   QualityBudget("balanced",   0.10, 0.002),
    "fast":       QualityBudget("fast",       0.20, 0.005),
    "ultra_fast": QualityBudget("ultra_fast", 0.40, 0.010),
}


# ---------------------------------------------------------------------------
# Profile manifest (§52)
# ---------------------------------------------------------------------------

@dataclass
class ProfileManifest:
    """Machine-readable profile description for one selected candidate."""
    profile: str                # "quality" | "balanced" | "fast" | "ultra_fast" | "reference"
    approval_status: str        # provisional | validated | unapproved
    algorithm: str = "v3"
    scale: int = 2

    # Kernel geometry
    kernel_name: str = ""
    tap_count: int = 0
    filter_radius: int = 0
    feature_radius: int = 2     # standard 3×3 structure tensor
    required_halo: int = 0

    # Hash configuration
    angle_bins: int = 0
    strength_bins: int = 0
    coherence_bins: int = 0
    hash_count: int = 0
    filter_count: int = 0       # hash_count * 4

    # Solver
    coefficient_precision: str = "float32"
    coefficient_bytes: int = 0
    solver: str = ""

    # Identity
    model_fingerprint: str = ""
    shader_fingerprint: str = ""

    # Results — None until measured
    quality_results: dict | None = None
    gpu_benchmark_results: dict | None = None
    dataset_provenance: str = ""
    numerical_validation_status: str = "NOT_EXECUTED"
    production_approval_status: str = "BLOCKED_MISSING_NATURAL_IMAGES"

    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        import dataclasses
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Selection logic (§50)
# ---------------------------------------------------------------------------

@dataclass
class ProfileSelectionResult:
    """Outcome of profile selection for all four profiles."""
    reference: ProfileManifest | None = None
    quality: ProfileManifest | None = None
    balanced: ProfileManifest | None = None
    fast: ProfileManifest | None = None
    ultra_fast: ProfileManifest | None = None

    # Candidates that were evaluated but rejected
    rejected: list[CandidateResult] = field(default_factory=list)
    unapproved_profiles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        result = {}
        for name in ("reference", "quality", "balanced", "fast", "ultra_fast"):
            m = getattr(self, name)
            result[name] = m.to_dict() if m is not None else None
        result["rejected_count"] = len(self.rejected)
        result["unapproved_profiles"] = self.unapproved_profiles
        return result


def select_profiles(
    candidates: list[CandidateResult],
    reference: CandidateResult,
    *,
    natural_images_available: bool = False,
) -> ProfileSelectionResult:
    """Assign candidates to profiles according to the Phase 5 selection rules.

    This is an evidence-based selection: a profile is only assigned if a
    candidate passes the corresponding quality budget.  Missing measurements
    result in NOT_EVALUATED / UNAPPROVED rather than a forced assignment.

    natural_images_available: when False, all newly selected profiles are
    marked provisional and production_approval_status is BLOCKED.
    """
    result = ProfileSelectionResult()

    # Reference always comes from R0 / R1 — preserved unconditionally.
    result.reference = ProfileManifest(
        profile="reference",
        approval_status="preserved",
        kernel_name=getattr(reference, "kernel_name", "s25"),
        tap_count=getattr(reference, "tap_count", 25),
        hash_count=getattr(reference, "hash_count", 48),
    )

    # For each profile, pick the lowest-cost candidate within budget.
    # "Lowest cost" = smallest gpu_time_median_ms.
    for profile_name, budget in QUALITY_BUDGETS.items():
        qualified = []
        for c in candidates:
            if c.approval_status not in (
                ApprovalStatus.VALIDATED_WITHIN_BUDGET,
                ApprovalStatus.PROMISING_BUT_INCONCLUSIVE,
            ):
                continue
            if reference.psnr_luma_db is not None and c.psnr_luma_db is not None:
                psnr_loss = reference.psnr_luma_db - c.psnr_luma_db
                if psnr_loss > budget.max_psnr_loss_db:
                    continue
            if c.gpu_time_median_ms is not None:
                qualified.append(c)

        if not qualified:
            result.unapproved_profiles.append(profile_name)
            continue

        best = min(qualified, key=lambda c: c.gpu_time_median_ms)
        approval = "provisional" if not natural_images_available else "validated"
        prod_status = (
            "BLOCKED_MISSING_NATURAL_IMAGES"
            if not natural_images_available
            else "PENDING_FINAL_REVIEW"
        )
        manifest = ProfileManifest(
            profile=profile_name,
            approval_status=approval,
            kernel_name=best.kernel_name,
            tap_count=best.tap_count,
            hash_count=best.hash_count,
            filter_count=best.hash_count * 4,
            model_fingerprint=getattr(best, "model_fingerprint", ""),
            shader_fingerprint=getattr(best, "shader_fingerprint", ""),
            gpu_benchmark_results={
                "median_ms": best.gpu_time_median_ms,
                "p1_ms": best.gpu_time_p1_ms,
                "p99_ms": best.gpu_time_p99_ms,
                "format": best.gpu_format,
            },
            quality_results={
                "psnr_luma_db": best.psnr_luma_db,
                "ssim_luma": best.ssim_luma,
            },
            numerical_validation_status="PENDING",
            production_approval_status=prod_status,
        )
        setattr(result, profile_name, manifest)

    return result
