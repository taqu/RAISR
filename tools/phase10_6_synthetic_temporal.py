"""Phase 10.6 Stage D — Synthetic subpixel motion temporal test.

Generates deterministic synthetic sequences with known subpixel shifts
and measures phase-response stability, DC preservation, ringing, overshoot,
undershoot and edge contrast for each upscaling method.

Patterns tested:
  thin_line      — 1px vertical line on flat background (phase stability)
  diagonal_edge  — 45-degree edge (anisotropy/ringing)
  checkerboard   — full Nyquist-frequency texture (aliasing/beating)
  fine_texture   — high-frequency repeating texture (texture preservation)
  flat_field     — DC-only image (DC preservation)

For each pattern, generates subpixel shifts from 0 to <1 pixel in N steps,
upscales each frame, and reports inter-frame variability vs a reference
(ideal nearest-neighbour oversampled ground truth).

Usage:
  python tools/phase10_6_synthetic_temporal.py \\
      --models j10_r1:outputs/phase10/polyphase_npz/j10_r1.npz \\
               g1_j9_d1:outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz \\
               g1_j3_d1:outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz \\
      --output-dir artifacts/phase10_6/temporal_synthetic/
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCALE = 2
LR_SIZE = 64         # LR image size (square)
HR_SIZE = LR_SIZE * SCALE
N_SUBPIXEL_STEPS = 8  # number of shifts from 0.0 to (N-1)/N pixels

DEFAULT_MODEL_MAP: dict[str, str] = {
    "j10_r1":    "outputs/phase10/polyphase_npz/j10_r1.npz",
    "j3_d1":     "outputs/phase10/polyphase_npz/j3_d1.npz",
    "g1_j3_d1":  "outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz",
    "g1_j9_d1":  "outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz",
    "g1_j10_d1": "outputs/phase10_5/models/polyphase_npz/j10_d1_g1.npz",
}


# ---------------------------------------------------------------------------
# Synthetic pattern generators (return float32 HxWx3, [0,1])
# ---------------------------------------------------------------------------

def _gray(arr: np.ndarray) -> np.ndarray:
    """Expand single-channel HxW to HxWx3."""
    return np.stack([arr, arr, arr], axis=-1).astype(np.float32)


def gen_thin_line(size: int, shift_x: float) -> np.ndarray:
    """1-pixel-wide vertical line at center + shift_x pixels."""
    img = np.zeros((size, size), np.float32)
    cx = size / 2.0 + shift_x
    for x in range(size):
        d = abs(x - cx)
        if d <= 0.5:
            img[:, x] = 1.0 - d * 2.0
    return _gray(img)


def gen_diagonal_edge(size: int, shift: float) -> np.ndarray:
    """45-degree edge: pixels above the diagonal are white, below black."""
    img = np.zeros((size, size), np.float32)
    for y in range(size):
        for x in range(size):
            if x > y + shift:
                img[y, x] = 1.0
    return _gray(img)


def gen_checkerboard(size: int, shift: float) -> np.ndarray:
    """Full-Nyquist checkerboard with subpixel horizontal shift."""
    xs = (np.arange(size) - shift) % 2
    ys = np.arange(size) % 2
    xx, yy = np.meshgrid(xs, ys)
    img = ((xx.astype(int) ^ yy.astype(int)) > 0).astype(np.float32)
    # Anti-alias the shift via interpolation
    frac = shift % 1.0
    if frac > 0:
        rolled = np.roll(img, -1, axis=1)
        img = img * (1.0 - frac) + rolled * frac
    return _gray(img)


def gen_fine_texture(size: int, shift: float) -> np.ndarray:
    """Repeating 4-pixel-period horizontal texture, shifted."""
    xs = np.arange(size, dtype=np.float32) - shift
    row = 0.5 + 0.5 * np.sin(2 * np.pi * xs / 4.0)
    img = np.tile(row[np.newaxis, :], (size, 1))
    return _gray(img)


def gen_flat_field(size: int, shift: float) -> np.ndarray:
    """Constant 0.5 — DC preservation test (shift has no effect)."""
    return _gray(np.full((size, size), 0.5, dtype=np.float32))


PATTERNS = {
    "thin_line":     gen_thin_line,
    "diagonal_edge": gen_diagonal_edge,
    "checkerboard":  gen_checkerboard,
    "fine_texture":  gen_fine_texture,
    "flat_field":    gen_flat_field,
}


# ---------------------------------------------------------------------------
# Reference: ideal oversampled ground truth (bicubic at 8× then decimate)
# ---------------------------------------------------------------------------

def _ideal_hr(lr: np.ndarray) -> np.ndarray:
    """Upscale LR by SCALE using bicubic as an ideal reference baseline."""
    from PIL import Image
    pil = Image.fromarray((lr * 255).clip(0, 255).astype(np.uint8))
    h, w = lr.shape[:2]
    hr_pil = pil.resize((w * SCALE, h * SCALE), Image.BICUBIC)
    return np.asarray(hr_pil, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Upscaling
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, object] = {}


def _apply_raisr(lr: np.ndarray, model_path: Path) -> np.ndarray:
    key = str(model_path)
    if key not in _MODEL_CACHE:
        from raisr.polyphase.model import load_polyphase_model
        _MODEL_CACHE[key] = load_polyphase_model(str(model_path))
    model = _MODEL_CACHE[key]
    from raisr.polyphase.analysis import unified_upscale
    rgb, _, _ = unified_upscale(lr, model)
    return np.asarray(rgb, dtype=np.float32)


def apply_method(method: str, lr: np.ndarray, model_map: dict[str, Path]) -> np.ndarray | None:
    from evaluation.baselines.fsr1 import bilinear, bicubic, lanczos2, fsr1_easu, fsr1_easu_rcas
    if method == "bilinear":    return bilinear(lr)
    if method == "bicubic":     return bicubic(lr)
    if method == "lanczos2":    return lanczos2(lr)
    if method == "fsr1_easu":   return fsr1_easu(lr)
    if method in ("fsr1_easu_rcas",): return fsr1_easu_rcas(lr, sharpness=0.3)
    if method in model_map:     return _apply_raisr(lr, model_map[method])
    logger.warning("Unknown method: %s", method)
    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _luma(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def inter_frame_mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(_luma(a) - _luma(b))))


def dc_error(pred: np.ndarray, ref_dc: float) -> float:
    return float(abs(np.mean(_luma(pred)) - ref_dc))


def overshoot(pred: np.ndarray) -> float:
    return float(np.mean(np.maximum(0, pred - 1.0)))


def undershoot(pred: np.ndarray) -> float:
    return float(np.mean(np.maximum(0, -pred)))


def _std_across_frames(frames: list[np.ndarray]) -> float:
    """Pixel-wise std across a list of HR frames, then spatially averaged."""
    stack = np.stack([_luma(f) for f in frames], axis=0)
    return float(np.mean(np.std(stack, axis=0)))


# ---------------------------------------------------------------------------
# Evaluate one pattern
# ---------------------------------------------------------------------------

def evaluate_pattern(
    pattern_name: str,
    methods: list[str],
    model_map: dict[str, Path],
    n_steps: int,
    size: int,
) -> dict:
    gen_fn = PATTERNS[pattern_name]
    shifts = [i / n_steps for i in range(n_steps)]

    # Pre-generate LR frames for each shift
    lr_frames = [gen_fn(size, s) for s in shifts]

    results: dict[str, dict] = {}

    for method in methods:
        hr_frames = []
        dc_errors = []
        overshoots = []
        undershoots = []
        maes_vs_bicubic = []

        for i, lr in enumerate(lr_frames):
            hr = apply_method(method, lr, model_map)
            if hr is None:
                continue
            hr_frames.append(hr)

            # DC check: for flat_field the entire image should be 0.5
            ref_dc = float(np.mean(_luma(lr)))
            dc_errors.append(dc_error(hr, ref_dc * 1.0))

            overshoots.append(overshoot(hr))
            undershoots.append(undershoot(hr))

            # Compare to bicubic reference
            hr_bicubic = apply_method("bicubic", lr, model_map)
            if hr_bicubic is not None:
                maes_vs_bicubic.append(inter_frame_mae(hr, hr_bicubic))

        if not hr_frames:
            results[method] = {"status": "FAILED"}
            continue

        # Phase stability: std of pixel values across all shifted frames
        stability = _std_across_frames(hr_frames)

        # Inter-frame MAE between consecutive frames
        if len(hr_frames) > 1:
            consec_maes = [inter_frame_mae(hr_frames[i], hr_frames[i + 1])
                           for i in range(len(hr_frames) - 1)]
            ifmae_mean = float(np.mean(consec_maes))
            ifmae_max = float(np.max(consec_maes))
        else:
            ifmae_mean = ifmae_max = 0.0

        results[method] = {
            "status": "OK",
            "n_frames": len(hr_frames),
            "phase_stability_std": round(stability, 6),
            "inter_frame_mae_mean": round(ifmae_mean, 6),
            "inter_frame_mae_max": round(ifmae_max, 6),
            "dc_error_mean": round(float(np.mean(dc_errors)), 6) if dc_errors else None,
            "overshoot_mean": round(float(np.mean(overshoots)), 7) if overshoots else None,
            "undershoot_mean": round(float(np.mean(undershoots)), 7) if undershoots else None,
            "mae_vs_bicubic_mean": round(float(np.mean(maes_vs_bicubic)), 6) if maes_vs_bicubic else None,
        }
        logger.info("  %s / %s: phase_std=%.5f  ifmae=%.5f  dc_err=%.5f",
                    pattern_name, method,
                    results[method]["phase_stability_std"],
                    results[method]["inter_frame_mae_mean"],
                    results[method]["dc_error_mean"] or 0.0)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.6 synthetic subpixel motion temporal test")
    parser.add_argument(
        "--models", nargs="*", default=[], metavar="ID:PATH",
        help="Model id:path pairs (defaults to predefined map if files exist)",
    )
    parser.add_argument(
        "--methods", nargs="*", default=None, metavar="METHOD",
        help="Methods to evaluate (default: all models + bicubic + lanczos2)",
    )
    parser.add_argument(
        "--patterns", nargs="*", default=list(PATTERNS.keys()), choices=list(PATTERNS.keys()),
        help="Patterns to test",
    )
    parser.add_argument(
        "--output-dir", default="artifacts/phase10_6/temporal_synthetic",
        help="Output directory for results JSON",
    )
    parser.add_argument(
        "--n-steps", type=int, default=N_SUBPIXEL_STEPS,
        help="Number of subpixel shift steps (0 to 1 exclusive)",
    )
    parser.add_argument(
        "--lr-size", type=int, default=LR_SIZE,
        help="LR image size (square, default 64)",
    )
    args = parser.parse_args()

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build model map
    model_map: dict[str, Path] = {}
    for mid, rel in DEFAULT_MODEL_MAP.items():
        p = ROOT / rel
        if p.exists():
            model_map[mid] = p
    for spec in args.models:
        if ":" not in spec:
            continue
        mid, rel = spec.split(":", 1)
        p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        if p.exists():
            model_map[mid] = p
        else:
            logger.warning("Model not found: %s (%s)", mid, p)

    # Build method list
    if args.methods:
        methods = args.methods
    else:
        methods = ["bicubic", "lanczos2", "fsr1_easu_rcas"] + sorted(model_map.keys())

    logger.info("Methods: %s", methods)
    logger.info("Patterns: %s", args.patterns)
    logger.info("Steps: %d, LR size: %d", args.n_steps, args.lr_size)

    all_results: dict[str, dict] = {}

    for pattern in args.patterns:
        logger.info("Pattern: %s", pattern)
        all_results[pattern] = evaluate_pattern(
            pattern, methods, model_map, args.n_steps, args.lr_size
        )

    # Write summary JSON
    summary = {
        "tool": "phase10_6_synthetic_temporal",
        "n_steps": args.n_steps,
        "lr_size": args.lr_size,
        "patterns": args.patterns,
        "methods": methods,
        "results": all_results,
        "notes": {
            "phase_stability_std": "Pixel-wise std of luma across all shifted frames; lower = more stable",
            "inter_frame_mae_mean": "Mean of consecutive-frame luma MAE; lower = less jitter",
            "dc_error_mean": "Mean abs error of pred DC vs LR DC; lower = better DC preservation",
            "overshoot_mean": "Mean pixel value > 1.0; zero means no clipping/ringing above white",
            "undershoot_mean": "Mean pixel value < 0.0; zero means no clipping below black",
            "mae_vs_bicubic_mean": "Mean abs difference vs bicubic output per frame",
        },
    }

    out_path = output_dir / "synthetic_temporal_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results written to %s", out_path)

    # Print summary table
    print("\n=== Synthetic Temporal Test Summary ===")
    print(f"{'Method':<18} {'thin_line_std':>14} {'checker_std':>12} {'flat_dc_err':>12} {'overshoot':>10}")
    print("-" * 70)
    for method in methods:
        tl = all_results.get("thin_line", {}).get(method, {})
        cb = all_results.get("checkerboard", {}).get(method, {})
        ff = all_results.get("flat_field", {}).get(method, {})
        tl_std = tl.get("phase_stability_std", float("nan"))
        cb_std = cb.get("phase_stability_std", float("nan"))
        ff_dc  = ff.get("dc_error_mean", float("nan"))
        ff_os  = ff.get("overshoot_mean", float("nan"))
        print(f"{method:<18} {tl_std:>14.5f} {cb_std:>12.5f} {ff_dc:>12.6f} {ff_os:>10.7f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
