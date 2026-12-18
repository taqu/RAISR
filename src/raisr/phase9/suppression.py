"""Phase 9 Stage 9.3 — Artifact Suppression CPU Reference Implementations.

Each candidate has:
- A documented mathematical definition
- An identity / disabled mode that exactly reproduces P0
- Independently configurable parameters
- No dependency on other candidates

Candidates:
  P0  Unmodified reconstruction (control)
  P1  Hard local-range constraint
  P2  Relaxed local-range constraint
  P3  Residual limiting (hard and smooth)
  P4  Adaptive reference blending
  P5  Chroma-preserving suppression

All functions operate on float32 arrays, pixel-wise. The HR reconstruction output
(before clipping) and the LR input are both required for local-statistics methods.

Coordinate convention:
  - lr_rgb:    (h, w, 3)   float32 LR input
  - hr_raisr:  (2h, 2w, 3) float32 unclipped RAISR output (may exceed [0,1])
  - hr_ref:    (2h, 2w, 3) float32 bilinear reference (clipped [0,1])
  - returns:   (2h, 2w, 3) float32 suppressed output

Disabled mode:
  Every function accepts an `enabled` bool. When False it returns hr_raisr unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LUMA_K = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb.astype(np.float32) * LUMA_K).sum(axis=-1)


def _lr_local_stats(lr_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel local min/max over a 3×3 LR neighbourhood, expanded to HR resolution."""
    lr = lr_rgb.astype(np.float32)
    h, w = lr.shape[:2]
    local_min = np.full_like(lr, np.inf)
    local_max = np.full_like(lr, -np.inf)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            py = np.clip(np.arange(h) + dy, 0, h - 1)
            px = np.clip(np.arange(w) + dx, 0, w - 1)
            nb = lr[py][:, px, :]
            local_min = np.minimum(local_min, nb)
            local_max = np.maximum(local_max, nb)
    # Expand to HR by nearest-neighbour (each LR pixel maps to 2×2 HR pixels)
    local_min_hr = np.repeat(np.repeat(local_min, 2, axis=0), 2, axis=1)
    local_max_hr = np.repeat(np.repeat(local_max, 2, axis=0), 2, axis=1)
    return local_min_hr, local_max_hr


# ---------------------------------------------------------------------------
# P0 — Unmodified reconstruction (identity / control)
# ---------------------------------------------------------------------------

@dataclass
class P0Config:
    """P0 has no parameters; it is the identity operation."""
    pass


def apply_p0(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P0Config | None = None) -> np.ndarray:
    """P0: return hr_raisr unchanged."""
    return hr_raisr.astype(np.float32)


# ---------------------------------------------------------------------------
# P1 — Hard local-range constraint
# ---------------------------------------------------------------------------

@dataclass
class P1Config:
    enabled: bool = True


def apply_p1(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P1Config | None = None) -> np.ndarray:
    """P1: clamp(reconstructed, local_min, local_max).

    Local range is computed from the 3×3 LR neighbourhood.
    Disabled mode returns hr_raisr unchanged.
    """
    if cfg is None:
        cfg = P1Config()
    r = hr_raisr.astype(np.float32)
    if not cfg.enabled:
        return r
    lmin, lmax = _lr_local_stats(lr_rgb)
    return np.clip(r, lmin, lmax)


# ---------------------------------------------------------------------------
# P2 — Relaxed local-range constraint
# ---------------------------------------------------------------------------

@dataclass
class P2Config:
    enabled: bool = True
    relative_margin: float = 0.1
    absolute_margin: float = 0.0


def apply_p2(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P2Config | None = None) -> np.ndarray:
    """P2: clamp(reconstructed, local_min - margin, local_max + margin).

    margin = relative_margin * (local_max - local_min) + absolute_margin

    relative_margin=0, absolute_margin=0 → equivalent to P1.
    """
    if cfg is None:
        cfg = P2Config()
    r = hr_raisr.astype(np.float32)
    if not cfg.enabled:
        return r
    lmin, lmax = _lr_local_stats(lr_rgb)
    local_range = lmax - lmin
    margin = cfg.relative_margin * local_range + cfg.absolute_margin
    return np.clip(r, lmin - margin, lmax + margin)


# ---------------------------------------------------------------------------
# P3 — Residual limiting
# ---------------------------------------------------------------------------

@dataclass
class P3Config:
    enabled: bool = True
    mode: str = "hard"          # "hard" or "smooth"
    relative_limit: float = 0.5
    absolute_limit: float = 0.0


def _smooth_limit(x: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """Smooth monotone limiting: x * limit / sqrt(x^2 + limit^2 + eps).

    Approaches ±limit asymptotically. Continuous and differentiable.
    At x=0, result=0. At x=limit, result ≈ 0.707*limit.
    """
    eps = 1e-8
    return x * limit / np.sqrt(x * x + limit * limit + eps)


def apply_p3(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P3Config | None = None) -> np.ndarray:
    """P3: reference + limit(reconstructed - reference, local_range_based_limit).

    reference = hr_ref (bilinear)
    residual = hr_raisr - reference
    limit = relative_limit * local_range + absolute_limit

    Hard mode: clamp residual to [-limit, limit]
    Smooth mode: smooth monotone limiter (continuous, no sharp cutoff)

    Disabled mode (enabled=False) returns hr_raisr unchanged.
    When relative_limit → ∞ and absolute_limit → ∞, result → hr_raisr.
    """
    if cfg is None:
        cfg = P3Config()
    r = hr_raisr.astype(np.float32)
    ref = hr_ref.astype(np.float32)
    if not cfg.enabled:
        return r
    lmin, lmax = _lr_local_stats(lr_rgb)
    local_range = lmax - lmax.min() + (lmax - lmin)  # keep shape; actual range
    local_range = lmax - lmin
    limit = cfg.relative_limit * local_range + cfg.absolute_limit

    residual = r - ref
    if cfg.mode == "hard":
        limited = np.clip(residual, -limit, limit)
    elif cfg.mode == "smooth":
        limited = _smooth_limit(residual, np.maximum(limit, 1e-8))
    else:
        raise ValueError(f"P3 mode must be 'hard' or 'smooth', got {cfg.mode!r}")
    return ref + limited


# ---------------------------------------------------------------------------
# P4 — Adaptive reference blending
# ---------------------------------------------------------------------------

@dataclass
class P4Config:
    enabled: bool = True
    signal: str = "local_range"       # "local_range", "gradient", "residual"
    min_confidence: float = 0.0
    max_confidence: float = 1.0
    low_contrast_threshold: float = 0.05
    high_contrast_threshold: float = 0.3


def _confidence_local_range(lr_rgb: np.ndarray) -> np.ndarray:
    """Confidence = local contrast (local_range / max_range), clipped to [0,1].

    Low contrast → low confidence → lean toward reference.
    High contrast → high confidence → lean toward RAISR.
    """
    lmin, lmax = _lr_local_stats(lr_rgb)
    local_range = lmax - lmin
    # Use luma for scalar confidence
    luma_range = _luma(local_range)[..., None]  # (H, W, 1)
    return np.clip(luma_range / 0.5, 0.0, 1.0)


def _confidence_gradient(lr_rgb: np.ndarray, low: float = 0.05, high: float = 0.3) -> np.ndarray:
    """Confidence based on gradient magnitude in LR image."""
    lr = lr_rgb.astype(np.float32)
    y = _luma(lr)
    gx = np.diff(y, axis=1, append=y[:, -1:])
    gy = np.diff(y, axis=0, append=y[-1:, :])
    gm = np.sqrt(gx * gx + gy * gy)
    conf = np.clip((gm - low) / (high - low + 1e-8), 0.0, 1.0)
    # Expand to HR
    conf_hr = np.repeat(np.repeat(conf, 2, axis=0), 2, axis=1)
    return conf_hr[..., None]  # (H, W, 1)


def _confidence_residual(hr_raisr: np.ndarray, hr_ref: np.ndarray,
                          low: float = 0.02, high: float = 0.15) -> np.ndarray:
    """Confidence = inverse of residual magnitude. Large residuals → low confidence."""
    residual_mag = np.abs(hr_raisr - hr_ref).max(axis=-1, keepdims=True)
    conf = 1.0 - np.clip((residual_mag - low) / (high - low + 1e-8), 0.0, 1.0)
    return conf


def apply_p4(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P4Config | None = None) -> np.ndarray:
    """P4: lerp(reference, reconstructed, confidence).

    confidence in [min_confidence, max_confidence].
    When confidence=1: result = hr_raisr (no blending).
    When confidence=0: result = hr_ref (fully reference).

    Disabled mode (enabled=False) returns hr_raisr unchanged.
    When min_confidence=max_confidence=1: result = hr_raisr.
    """
    if cfg is None:
        cfg = P4Config()
    r = hr_raisr.astype(np.float32)
    ref = hr_ref.astype(np.float32)
    if not cfg.enabled:
        return r

    if cfg.signal == "local_range":
        conf = _confidence_local_range(lr_rgb)
    elif cfg.signal == "gradient":
        conf = _confidence_gradient(lr_rgb,
                                    low=cfg.low_contrast_threshold,
                                    high=cfg.high_contrast_threshold)
    elif cfg.signal == "residual":
        conf = _confidence_residual(r, ref,
                                    low=cfg.low_contrast_threshold,
                                    high=cfg.high_contrast_threshold)
    else:
        raise ValueError(f"P4 signal must be 'local_range'/'gradient'/'residual', got {cfg.signal!r}")

    conf = np.clip(conf, cfg.min_confidence, cfg.max_confidence)
    return ref + conf * (r - ref)


# ---------------------------------------------------------------------------
# P5 — Chroma-preserving suppression
# ---------------------------------------------------------------------------

@dataclass
class P5Config:
    enabled: bool = True
    luma_mode: str = "p1"          # "p1", "p2" — suppression to apply to luma
    chroma_mode: str = "bilinear"  # "bilinear" or "shared_weight"
    p2_relative_margin: float = 0.1
    p2_absolute_margin: float = 0.0


def apply_p5(hr_raisr: np.ndarray, lr_rgb: np.ndarray, hr_ref: np.ndarray,
             cfg: P5Config | None = None) -> np.ndarray:
    """P5: apply luma suppression, then reconstruct RGB using bilinear chroma.

    Motivation: RAISR filter operates on luma only. Chroma is reconstructed
    by bilinear interpolation of LR Cb/Cr channels. Artifacts in the RGB
    output caused by luma overshoot are addressed by suppressing luma only.

    Two modes:
      luma_mode='p1': hard clamp luma channel to local range
      luma_mode='p2': relaxed clamp with configurable margin

    chroma_mode='bilinear': replace chroma with bilinear chroma from hr_ref.
      This eliminates any chroma difference between RAISR and bilinear.
    chroma_mode='shared_weight': use the same P1/P2 suppression weight derived
      from the luma channel to scale RGB jointly (preserves relative chroma).

    Disabled mode returns hr_raisr unchanged.
    """
    if cfg is None:
        cfg = P5Config()
    r = hr_raisr.astype(np.float32)
    ref = hr_ref.astype(np.float32)
    if not cfg.enabled:
        return r

    lmin, lmax = _lr_local_stats(lr_rgb)

    if cfg.luma_mode == "p1":
        suppressed = np.clip(r, lmin, lmax)
    elif cfg.luma_mode == "p2":
        local_range = lmax - lmin
        margin = cfg.p2_relative_margin * local_range + cfg.p2_absolute_margin
        suppressed = np.clip(r, lmin - margin, lmax + margin)
    else:
        raise ValueError(f"P5 luma_mode must be 'p1' or 'p2', got {cfg.luma_mode!r}")

    if cfg.chroma_mode == "bilinear":
        # Keep luma from suppressed RAISR, take chroma from bilinear reference
        # Reconstruct using: result_luma * (R-G-B) + ref_chroma
        # Approximate: blend per-channel using luma change ratio
        # More precisely: take chroma deviation from bilinear only
        ref_luma = _luma(ref)[..., None]
        sup_luma = _luma(suppressed)[..., None]
        # Chroma in bilinear: ref_rgb - ref_luma * [1,1,1] (approximate)
        # Reconstruct: suppressed_luma + bilinear_chroma_offset
        chroma_offset = ref - ref_luma  # bilinear chroma deviation from luma
        return np.clip(sup_luma + chroma_offset, 0.0, 1.0)
    elif cfg.chroma_mode == "shared_weight":
        # Compute per-pixel blending weight from luma channel only
        y_raisr = _luma(r)[..., None]
        y_sup = _luma(suppressed)[..., None]
        # Blending weight: how much we suppressed
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(np.abs(y_raisr) > 1e-8, y_sup / y_raisr, 1.0)
        w = np.clip(w, 0.0, 2.0)
        return r * w
    else:
        raise ValueError(f"P5 chroma_mode must be 'bilinear' or 'shared_weight', got {cfg.chroma_mode!r}")


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

CANDIDATES = {
    "P0": (apply_p0, P0Config),
    "P1": (apply_p1, P1Config),
    "P2": (apply_p2, P2Config),
    "P3": (apply_p3, P3Config),
    "P4": (apply_p4, P4Config),
    "P5": (apply_p5, P5Config),
}


def apply_suppression(candidate: str, hr_raisr: np.ndarray, lr_rgb: np.ndarray,
                      hr_ref: np.ndarray, cfg=None) -> np.ndarray:
    """Dispatch to the named suppression candidate."""
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown suppression candidate {candidate!r}; valid: {list(CANDIDATES)}")
    fn, _cls = CANDIDATES[candidate]
    return fn(hr_raisr, lr_rgb, hr_ref, cfg)
