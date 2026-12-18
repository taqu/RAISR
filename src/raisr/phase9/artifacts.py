"""Artifact metric computation for Phase 9 §6.1 artifact categories.

Artifact categories:
  A0  Ringing near high-contrast edges
  A1  Overshoot above expected local range
  A2  Undershoot below expected local range
  A3  Halo formation
  A4  Noise amplification
  A5  Staircase artifacts and directional aliasing
  A6  Checkerboard or polyphase discontinuities
  A7  Color shifts and chromatic inconsistencies
  A8  Boundary artifacts
  A9  Detail loss caused by suppression
  A10 Banding (format-induced; float metrics not applicable)

All functions operate on float32 RGB arrays (H, W, 3) in [0, 1] (some HDR inputs may exceed).
lr_rgb: (h, w, 3) low-resolution input
hr_raisr: (2h, 2w, 3) RAISR reconstruction (unclipped)
hr_ref: (2h, 2w, 3) reference reconstruction (bilinear or analytic HR, clipped [0,1])
"""
from __future__ import annotations

import numpy as np

LUMA_K = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb.astype(np.float32) * LUMA_K).sum(axis=-1)


def _chroma(rgb: np.ndarray) -> np.ndarray:
    y = _luma(rgb)[..., None]
    return rgb.astype(np.float32) - y


def _edge_mask(gray: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Binary edge mask using central-difference gradient magnitude."""
    gx = np.diff(gray, axis=1, prepend=gray[:, :1])
    gy = np.diff(gray, axis=0, prepend=gray[:1, :])
    return (np.sqrt(gx * gx + gy * gy) > threshold).astype(np.uint8)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    from scipy.ndimage import binary_dilation
    struct = np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    return binary_dilation(mask.astype(bool), structure=struct).astype(np.uint8)


def _lr_to_hr_local_range(lr_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each HR pixel, compute the local min/max from the containing 2×2 LR footprint."""
    h, w = lr_rgb.shape[:2]
    # Pad LR by 1 on each side for neighbourhood access
    pad = np.pad(lr_rgb.astype(np.float32), ((1, 1), (1, 1), (0, 0)), mode="edge")
    local_min = np.full((2 * h, 2 * w, lr_rgb.shape[2]), np.inf, dtype=np.float32)
    local_max = np.full((2 * h, 2 * w, lr_rgb.shape[2]), -np.inf, dtype=np.float32)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            # Sample with clamped offset
            py = np.clip(np.arange(h) + dy, 0, h - 1)
            px = np.clip(np.arange(w) + dx, 0, w - 1)
            nb = lr_rgb[py][:, px, :]  # (h, w, 3)
            # Expand to HR: each LR pixel covers 2×2 HR pixels
            nb_hr = np.repeat(np.repeat(nb, 2, axis=0), 2, axis=1)  # (2h, 2w, 3)
            local_min = np.minimum(local_min, nb_hr)
            local_max = np.maximum(local_max, nb_hr)
    return local_min, local_max


def _polyphase_variance(hr: np.ndarray) -> dict[str, float]:
    """Measure inter-polyphase variance (A6)."""
    h, w = hr.shape[:2]
    y = _luma(hr)
    p00 = y[0::2, 0::2]
    p10 = y[0::2, 1::2]
    p01 = y[1::2, 0::2]
    p11 = y[1::2, 1::2]
    min_h, min_w = min(p00.shape[0], p01.shape[0]), min(p00.shape[1], p10.shape[1])
    p00, p10, p01, p11 = p00[:min_h, :min_w], p10[:min_h, :min_w], p01[:min_h, :min_w], p11[:min_h, :min_w]
    stack = np.stack([p00, p10, p01, p11], axis=0)  # (4, h/2, w/2)
    inter_var = float(stack.var(axis=0).mean())
    overall_var = float(y.var())
    return {
        "inter_polyphase_variance": inter_var,
        "overall_luma_variance": overall_var,
        "polyphase_variance_ratio": inter_var / (overall_var + 1e-10),
    }


def compute_artifact_metrics(
    lr_rgb: np.ndarray,
    hr_raisr: np.ndarray,
    hr_ref: np.ndarray,
    hr_gt: np.ndarray | None = None,
    edge_threshold: float = 0.05,
    flat_threshold: float = 0.02,
    halo_radius: int = 4,
    boundary_width: int = 4,
) -> dict[str, float | dict]:
    """Compute all artifact metrics A0–A9 for one image/model pair.

    Parameters
    ----------
    lr_rgb      : (h, w, 3) float32 LR input
    hr_raisr    : (2h, 2w, 3) float32 RAISR output (unclipped)
    hr_ref      : (2h, 2w, 3) float32 reference (bilinear, clipped)
    hr_gt       : (2h, 2w, 3) float32 HR ground truth (optional); used for
                  a9_grad_ratio_vs_gt. When None, only bilinear-relative A9 is computed.
    """
    lr = lr_rgb.astype(np.float32)
    raisr = hr_raisr.astype(np.float32)
    ref = hr_ref.astype(np.float32)

    h, w = lr.shape[:2]
    rh, rw = raisr.shape[:2]

    # --- Basic quality metrics ---
    err = raisr - ref
    abs_err = np.abs(err)
    mse = float(np.mean(err * err))
    psnr = (float("inf") if mse == 0
            else float(10.0 * np.log10(1.0 / mse)))
    mae = float(abs_err.mean())
    max_abs = float(abs_err.max())

    # --- A1/A2: Local range violations ---
    local_min, local_max = _lr_to_hr_local_range(lr)
    overshoot = np.maximum(0.0, raisr - local_max)   # positive = above local max
    undershoot = np.maximum(0.0, local_min - raisr)  # positive = below local min
    a1_mean = float(overshoot.mean())
    a1_max = float(overshoot.max())
    a1_frac = float((overshoot > 1e-3).mean())
    a2_mean = float(undershoot.mean())
    a2_max = float(undershoot.max())
    a2_frac = float((undershoot > 1e-3).mean())

    # --- Edge mask at HR scale ---
    lr_luma = _luma(lr)
    lr_edge = _edge_mask(lr_luma, threshold=edge_threshold)
    # Upsample LR edge mask to HR by nearest
    hr_edge = np.repeat(np.repeat(lr_edge, 2, axis=0), 2, axis=1)
    near_edge = np.clip(_dilate(hr_edge, halo_radius).astype(np.float32) - hr_edge.astype(np.float32), 0, 1)
    near_edge_bool = near_edge.astype(bool)
    edge_bool = hr_edge.astype(bool)

    # --- A0: Ringing near edges ---
    raisr_luma_hr = _luma(raisr)
    ref_luma_hr = _luma(ref)
    ringing_signal = np.abs(raisr_luma_hr - ref_luma_hr)
    if near_edge_bool.any():
        a0_ringing_near_edge = float(ringing_signal[near_edge_bool].mean())
        a0_ringing_on_edge = float(ringing_signal[edge_bool].mean()) if edge_bool.any() else 0.0
    else:
        a0_ringing_near_edge = 0.0
        a0_ringing_on_edge = 0.0
    a0_ringing_overall = float(ringing_signal.mean())

    # --- A3: Halo formation (mean bias near edges, not just magnitude) ---
    if near_edge_bool.any():
        bias_near_edge = float((raisr_luma_hr - ref_luma_hr)[near_edge_bool].mean())
        a3_halo_magnitude = float(np.abs(raisr_luma_hr - ref_luma_hr)[near_edge_bool].mean())
    else:
        bias_near_edge = 0.0
        a3_halo_magnitude = 0.0

    # --- A4: Noise amplification in flat regions ---
    lr_flat = (_edge_mask(lr_luma, threshold=flat_threshold) == 0)
    # Upsample flat mask to HR
    hr_flat = np.repeat(np.repeat(lr_flat.astype(np.uint8), 2, axis=0), 2, axis=1).astype(bool)
    if hr_flat.any():
        raisr_std_flat = float(raisr_luma_hr[hr_flat].std())
        ref_std_flat = float(ref_luma_hr[hr_flat].std())
        a4_noise_ratio = raisr_std_flat / (ref_std_flat + 1e-8)
    else:
        raisr_std_flat = 0.0
        ref_std_flat = 0.0
        a4_noise_ratio = 1.0

    # --- A5: Staircase (inter-polyphase phase variance on diagonal edges) ---
    # Measure as the ratio of checkerboard energy to overall variance
    y = raisr_luma_hr
    checker = y[0::2, 0::2] - y[0::2, 1::2]  # horizontal alternation
    checker_v = y[0::2, 0::2] - y[1::2, 0::2]  # vertical alternation
    a5_horizontal_alternation = float(np.abs(checker).mean())
    a5_vertical_alternation = float(np.abs(checker_v).mean())

    # --- A6: Polyphase discontinuities ---
    a6 = _polyphase_variance(raisr)
    a6_ref = _polyphase_variance(ref)
    a6_ratio = a6["polyphase_variance_ratio"] / (a6_ref["polyphase_variance_ratio"] + 1e-10)

    # --- A7: Color shifts ---
    raisr_chroma = _chroma(raisr)
    ref_chroma = _chroma(ref)
    chroma_err = np.abs(raisr_chroma - ref_chroma)
    luma_err = np.abs(raisr_luma_hr - ref_luma_hr)
    a7_chroma_to_luma_ratio = float(chroma_err.mean() / (luma_err.mean() + 1e-8))
    a7_max_chroma_error = float(chroma_err.max())

    # --- A8: Boundary artifacts ---
    bw = boundary_width
    if rh > 2 * bw and rw > 2 * bw:
        interior_err = abs_err[bw:-bw, bw:-bw]
        boundary_rows = np.concatenate([abs_err[:bw, :].ravel(), abs_err[-bw:, :].ravel()])
        boundary_cols = np.concatenate([abs_err[:, :bw].ravel(), abs_err[:, -bw:].ravel()])
        boundary_all = np.concatenate([boundary_rows, boundary_cols])
        a8_boundary_mae = float(boundary_all.mean())
        a8_interior_mae = float(interior_err.mean())
        a8_boundary_ratio = a8_boundary_mae / (a8_interior_mae + 1e-8)
    else:
        a8_boundary_mae = float(abs_err.mean())
        a8_interior_mae = float(abs_err.mean())
        a8_boundary_ratio = 1.0

    # --- A9: Detail loss (gradient magnitude ratio) ---
    def _grad_mag(img: np.ndarray) -> np.ndarray:
        y = _luma(img)
        gx = np.diff(y, axis=1, append=y[:, -1:])
        gy = np.diff(y, axis=0, append=y[-1:, :])
        return np.sqrt(gx * gx + gy * gy)

    gm_raisr = _grad_mag(raisr)
    gm_ref = _grad_mag(ref)
    a9_grad_ratio = float(gm_raisr.mean() / (gm_ref.mean() + 1e-8))
    a9_grad_mae = float(np.abs(gm_raisr - gm_ref).mean())

    # A9 vs HR ground truth (available for synthetic images).
    # Ratio > 1 means over-sharpened; < 1 means softer than HR GT.
    if hr_gt is not None:
        gm_gt = _grad_mag(hr_gt.astype(np.float32))
        a9_grad_ratio_vs_gt = float(gm_raisr.mean() / (gm_gt.mean() + 1e-8))
        a9_grad_mae_vs_gt = float(np.abs(gm_raisr - gm_gt).mean())
        a9_bilinear_ratio_vs_gt = float(gm_ref.mean() / (gm_gt.mean() + 1e-8))
    else:
        a9_grad_ratio_vs_gt = float("nan")
        a9_grad_mae_vs_gt = float("nan")
        a9_bilinear_ratio_vs_gt = float("nan")

    return {
        # Base quality
        "psnr": psnr,
        "mae": mae,
        "max_abs": max_abs,
        # A0 ringing
        "a0_ringing_near_edge": a0_ringing_near_edge,
        "a0_ringing_on_edge": a0_ringing_on_edge,
        "a0_ringing_overall": a0_ringing_overall,
        # A1 overshoot
        "a1_overshoot_mean": a1_mean,
        "a1_overshoot_max": a1_max,
        "a1_overshoot_frac": a1_frac,
        # A2 undershoot
        "a2_undershoot_mean": a2_mean,
        "a2_undershoot_max": a2_max,
        "a2_undershoot_frac": a2_frac,
        # A3 halo
        "a3_halo_magnitude": a3_halo_magnitude,
        "a3_bias_near_edge": bias_near_edge,
        # A4 noise
        "a4_noise_amplification_ratio": a4_noise_ratio,
        "a4_raisr_flat_std": raisr_std_flat,
        "a4_ref_flat_std": ref_std_flat,
        # A5 staircase
        "a5_horiz_alternation": a5_horizontal_alternation,
        "a5_vert_alternation": a5_vertical_alternation,
        # A6 polyphase
        "a6_inter_polyphase_variance": a6["inter_polyphase_variance"],
        "a6_polyphase_variance_ratio": a6["polyphase_variance_ratio"],
        "a6_ratio_vs_ref": a6_ratio,
        # A7 color
        "a7_chroma_to_luma_ratio": a7_chroma_to_luma_ratio,
        "a7_max_chroma_error": a7_max_chroma_error,
        # A8 boundary
        "a8_boundary_mae": a8_boundary_mae,
        "a8_interior_mae": a8_interior_mae,
        "a8_boundary_ratio": a8_boundary_ratio,
        # A9 detail (vs bilinear reference)
        "a9_grad_ratio": a9_grad_ratio,
        "a9_grad_mae": a9_grad_mae,
        # A9 vs HR ground truth (synthetic images only; nan when hr_gt not provided)
        "a9_grad_ratio_vs_gt": a9_grad_ratio_vs_gt,
        "a9_grad_mae_vs_gt": a9_grad_mae_vs_gt,
        "a9_bilinear_ratio_vs_gt": a9_bilinear_ratio_vs_gt,
    }


def summarize_artifacts(results: list[dict], model_id: str) -> dict:
    """Summarize A0-A9 metrics across all test cases for one model."""
    if not results:
        return {"model_id": model_id, "n_cases": 0}

    keys = [k for k in results[0] if k.startswith("a") and "_" in k]
    keys += ["psnr", "mae", "max_abs"]

    summary: dict = {"model_id": model_id, "n_cases": len(results)}
    for k in keys:
        vals = [r[k] for r in results if k in r and np.isfinite(r[k])]
        if vals:
            summary[f"{k}_mean"] = float(np.mean(vals))
            summary[f"{k}_max"] = float(np.max(vals))
            summary[f"{k}_p95"] = float(np.percentile(vals, 95))

    # Identify dominant artifacts
    present = {}
    present["A0_ringing"] = summary.get("a0_ringing_near_edge_mean", 0) > 1e-3
    present["A1_overshoot"] = summary.get("a1_overshoot_frac_mean", 0) > 1e-3
    present["A2_undershoot"] = summary.get("a2_undershoot_frac_mean", 0) > 1e-3
    present["A3_halo"] = summary.get("a3_halo_magnitude_mean", 0) > 1e-3
    present["A4_noise"] = summary.get("a4_noise_amplification_ratio_mean", 1.0) > 1.1
    present["A5_staircase"] = summary.get("a5_horiz_alternation_mean", 0) > 1e-3
    present["A6_polyphase"] = summary.get("a6_ratio_vs_ref_mean", 1.0) > 1.5
    present["A7_color"] = summary.get("a7_chroma_to_luma_ratio_mean", 1.0) > 2.0
    present["A8_boundary"] = summary.get("a8_boundary_ratio_mean", 1.0) > 1.5
    present["A9_detail_loss"] = summary.get("a9_grad_ratio_mean", 1.0) < 0.9
    summary["present_artifacts"] = [k for k, v in present.items() if v]

    return summary
