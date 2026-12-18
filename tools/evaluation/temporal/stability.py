"""
Stage 10.5.11 — Temporal stability metrics for video super-resolution.

Measures inter-frame consistency of super-resolved sequences:
  - Frame-to-frame difference (temporal flicker)
  - Warping error (optical-flow-free proxy: frame difference in LR-aligned space)
  - Temporal SSIM: SSIM between consecutive SR frames
  - Jitter index: ratio of SR frame difference to HR frame difference

All metrics operate on a sequence of frames as a list of numpy arrays.
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Sequence


def _to_luma(img: np.ndarray) -> np.ndarray:
    """Convert HxWx3 float32 RGB to luma float32."""
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def frame_difference(frames: Sequence[np.ndarray], border: int = 4) -> dict:
    """
    Compute mean absolute frame difference across consecutive SR frames.

    Args:
        frames: list of HxWx3 float32 [0,1] arrays
        border: pixels to crop from each edge

    Returns dict with:
        mean_mad: mean absolute difference averaged over all pairs
        std_mad: std of per-pair MADs
        per_pair_mad: list of per-pair MADs
        mean_msd: mean squared difference (flicker energy)
    """
    if len(frames) < 2:
        return {"error": "need at least 2 frames"}

    mads = []
    msds = []
    for i in range(len(frames) - 1):
        a = _to_luma(frames[i])
        b = _to_luma(frames[i + 1])
        if border > 0:
            a = a[border:-border, border:-border]
            b = b[border:-border, border:-border]
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        mads.append(float(np.mean(diff)))
        msds.append(float(np.mean(diff ** 2)))

    return {
        "mean_mad": float(np.mean(mads)),
        "std_mad": float(np.std(mads)),
        "per_pair_mad": mads,
        "mean_msd": float(np.mean(msds)),
        "n_pairs": len(mads),
    }


def temporal_ssim(frames: Sequence[np.ndarray], border: int = 4) -> dict:
    """
    Compute SSIM between consecutive SR frames (temporal consistency SSIM).

    Lower temporal SSIM means less consistent output across frames.
    """
    if len(frames) < 2:
        return {"error": "need at least 2 frames"}

    try:
        from skimage.metrics import structural_similarity as _ssim
    except ImportError:
        return {"error": "scikit-image not installed"}

    ssims = []
    for i in range(len(frames) - 1):
        a = _to_luma(frames[i])
        b = _to_luma(frames[i + 1])
        if border > 0:
            a = a[border:-border, border:-border]
            b = b[border:-border, border:-border]
        val = float(_ssim(a, b, data_range=1.0))
        ssims.append(val)

    return {
        "mean_tssim": float(np.mean(ssims)),
        "std_tssim": float(np.std(ssims)),
        "per_pair_tssim": ssims,
        "n_pairs": len(ssims),
    }


def jitter_index(
    sr_frames: Sequence[np.ndarray],
    hr_frames: Sequence[np.ndarray],
    border: int = 4,
) -> dict:
    """
    Jitter index = MAD(SR frame difference) / MAD(HR frame difference).

    A value > 1 means the SR has more temporal variation than the reference.
    A value near 1 means temporally consistent with the HR.
    """
    if len(sr_frames) < 2 or len(hr_frames) < 2:
        return {"error": "need at least 2 frames per sequence"}

    n_pairs = min(len(sr_frames), len(hr_frames)) - 1
    ratios = []
    sr_mads = []
    hr_mads = []

    for i in range(n_pairs):
        sr_a = _to_luma(sr_frames[i])
        sr_b = _to_luma(sr_frames[i + 1])
        hr_a = _to_luma(hr_frames[i])
        hr_b = _to_luma(hr_frames[i + 1])

        if border > 0:
            sr_a = sr_a[border:-border, border:-border]
            sr_b = sr_b[border:-border, border:-border]
            hr_a = hr_a[border:-border, border:-border]
            hr_b = hr_b[border:-border, border:-border]

        sr_mad = float(np.mean(np.abs(sr_a - sr_b)))
        hr_mad = float(np.mean(np.abs(hr_a - hr_b)))
        sr_mads.append(sr_mad)
        hr_mads.append(hr_mad)
        if hr_mad > 1e-8:
            ratios.append(sr_mad / hr_mad)

    if not ratios:
        return {"error": "all HR pairs are static — no motion to measure"}

    return {
        "mean_jitter_index": float(np.mean(ratios)),
        "std_jitter_index": float(np.std(ratios)),
        "per_pair_jitter": ratios,
        "sr_mean_mad": float(np.mean(sr_mads)),
        "hr_mean_mad": float(np.mean(hr_mads)),
        "n_pairs": len(ratios),
    }


def evaluate_sequence(
    sr_frames: Sequence[np.ndarray],
    hr_frames: Sequence[np.ndarray] | None = None,
    border: int = 4,
) -> dict:
    """
    Full temporal evaluation for a SR sequence.

    Args:
        sr_frames: list of HxWx3 float32 SR frames
        hr_frames: list of HxWx3 float32 HR frames (optional, for jitter index)
        border: pixels to exclude from boundary

    Returns dict with all temporal metrics.
    """
    result: dict = {}

    fd = frame_difference(sr_frames, border)
    result["frame_difference"] = fd

    ts = temporal_ssim(sr_frames, border)
    result["temporal_ssim"] = ts

    if hr_frames is not None and len(hr_frames) >= 2:
        ji = jitter_index(sr_frames, hr_frames, border)
        result["jitter_index"] = ji

    return result


def load_sequence_from_dir(
    hr_dir: Path,
    lr_dir: Path,
    scene_prefix: str,
    max_frames: int = 20,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Load a sequence of HR/LR pairs for a given scene prefix."""
    from PIL import Image

    hr_frames, lr_frames = [], []
    hr_paths = sorted(hr_dir.glob(f"{scene_prefix}*__hr*.png"))[:max_frames]

    for hp in hr_paths:
        lr_name = hp.name.replace("__hr", "__lr")
        lp = lr_dir / lr_name
        if not lp.exists():
            continue
        hr_img = np.asarray(Image.open(str(hp)).convert("RGB"), dtype=np.float32) / 255.0
        lr_img = np.asarray(Image.open(str(lp)).convert("RGB"), dtype=np.float32) / 255.0
        hr_frames.append(hr_img)
        lr_frames.append(lr_img)

    return hr_frames, lr_frames
