"""Stage 9.4 — CPU Reference and Parameter Evaluation.

Evaluates all suppression candidates P0-P5 on the Phase 9 synthetic suite
using the CPU reference pipeline. Applies a grid of parameter values to
identify candidates and configurations that reduce artifacts without
unacceptable quality loss.

Outputs:
    outputs/phase9/suppression_search/
        suppression_metrics.csv    — per-candidate/param/image/model metrics
        parameter_search.json      — structured search results
        candidate_summary.json     — per-candidate mean metrics across images

Usage:
    uv run python tools/evaluate_phase9_suppression.py [--models J9 J10] [--hr-size 128]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.config import DegradationConfig
from raisr.degradation import make_lr
from raisr.interpolation import upscale as bilinear_upscale
from raisr.phase9.artifacts import compute_artifact_metrics
from raisr.phase9.suppression import (
    P0Config, P1Config, P2Config, P3Config, P4Config, P5Config,
    apply_p0, apply_p1, apply_p2, apply_p3, apply_p4, apply_p5,
)
from raisr.phase9.synthetic import generate_phase9_suite
from run_phase9_artifact_analysis import (
    load_model_spec, cpu_raisr_unclipped, bilinear_ref,
)

MODELS = ["J0", "J3", "J7", "J9", "J10"]
SCALE = 2

# Parameter grid: each entry is (candidate_name, fn, cfg_list)
CANDIDATES = [
    ("P0", apply_p0, [P0Config()]),
    ("P1", apply_p1, [P1Config(enabled=True)]),
    ("P2_rm0.0", apply_p2, [P2Config(enabled=True, relative_margin=0.0, absolute_margin=0.0)]),
    ("P2_rm0.1", apply_p2, [P2Config(enabled=True, relative_margin=0.1, absolute_margin=0.0)]),
    ("P2_rm0.2", apply_p2, [P2Config(enabled=True, relative_margin=0.2, absolute_margin=0.0)]),
    ("P2_am0.03", apply_p2, [P2Config(enabled=True, relative_margin=0.0, absolute_margin=0.03)]),
    ("P3_hard_rl0.3", apply_p3, [P3Config(enabled=True, mode="hard", relative_limit=0.3, absolute_limit=0.0)]),
    ("P3_hard_rl0.5", apply_p3, [P3Config(enabled=True, mode="hard", relative_limit=0.5, absolute_limit=0.0)]),
    ("P3_hard_rl1.0", apply_p3, [P3Config(enabled=True, mode="hard", relative_limit=1.0, absolute_limit=0.0)]),
    ("P3_smooth_rl0.5", apply_p3, [P3Config(enabled=True, mode="smooth", relative_limit=0.5, absolute_limit=0.0)]),
    ("P4_range",  apply_p4, [P4Config(enabled=True, signal="local_range")]),
    ("P4_grad_lo", apply_p4, [P4Config(enabled=True, signal="gradient",
                                        low_contrast_threshold=0.03, high_contrast_threshold=0.2)]),
    ("P4_grad_hi", apply_p4, [P4Config(enabled=True, signal="gradient",
                                        low_contrast_threshold=0.08, high_contrast_threshold=0.4)]),
    ("P5_p1_bilin", apply_p5, [P5Config(enabled=True, luma_mode="p1", chroma_mode="bilinear")]),
    ("P5_p2_bilin", apply_p5, [P5Config(enabled=True, luma_mode="p2", chroma_mode="bilinear",
                                         p2_relative_margin=0.1)]),
]


def _float(v):
    return float(v) if np.isfinite(v) else None


def evaluate_model_candidate(
    model_id: str,
    cand_name: str,
    fn,
    cfg,
    lr_suite: dict,
    weights: np.ndarray,
    spec: dict,
) -> list[dict]:
    rows = []
    for img_name, lr_img in lr_suite.items():
        raisr_hr = cpu_raisr_unclipped(lr_img, weights, spec)
        bil = bilinear_ref(lr_img)
        suppressed = fn(raisr_hr, lr_img, bil, cfg)
        suppressed = suppressed.astype(np.float32)
        m = compute_artifact_metrics(lr_img, suppressed, bil)
        rows.append({
            "model_id": model_id,
            "candidate": cand_name,
            "image": img_name,
            **{k: _float(v) if isinstance(v, float) else v for k, v in m.items()},
        })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/suppression_search")
    ap.add_argument("--hr-size", type=int, default=128)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)

    # Generate suite (smaller than artifact analysis for speed)
    print(f"Generating Phase 9 synthetic suite at {a.hr_size}×{a.hr_size}...")
    hr_suite = generate_phase9_suite(a.hr_size, a.hr_size, seed=a.seed)
    deg_cfg = DegradationConfig(method="bicubic", antialias=True)
    lr_suite = {name: make_lr(hr, SCALE, deg_cfg) for name, hr in hr_suite.items()}
    print(f"  {len(lr_suite)} images")

    # Load models
    models_data = {}
    for mid in a.models:
        models_data[mid] = load_model_spec(mid)
        print(f"  Loaded {mid}")

    all_rows = []
    summary: dict = {}

    t0 = time.monotonic()
    total_ops = len(a.models) * len(CANDIDATES) * len(lr_suite)
    done = 0

    for mid in a.models:
        weights, spec = models_data[mid]
        summary[mid] = {}
        for cand_name, fn, cfg_list in CANDIDATES:
            cfg = cfg_list[0]
            rows = evaluate_model_candidate(mid, cand_name, fn, cfg, lr_suite, weights, spec)
            all_rows.extend(rows)
            done += len(rows)

            # Summarize
            numeric_keys = [k for k in rows[0] if k not in ("model_id", "candidate", "image")]
            cand_summary: dict = {"n": len(rows)}
            for k in numeric_keys:
                vals = [r[k] for r in rows if r[k] is not None]
                if vals:
                    cand_summary[f"{k}_mean"] = float(np.mean(vals))
            summary[mid][cand_name] = cand_summary

            psnr = cand_summary.get("psnr_mean", float("nan"))
            a0 = cand_summary.get("a0_ringing_near_edge_mean", float("nan"))
            a1 = cand_summary.get("a1_overshoot_frac_mean", float("nan"))
            elapsed = time.monotonic() - t0
            eta = elapsed / done * (total_ops - done) if done else 0
            print(f"  {mid}/{cand_name:<22} PSNR={psnr:5.1f}dB "
                  f"A0={a0:.4f} A1={a1:.4f}  ({done}/{total_ops} ETA {eta:.0f}s)")

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with (a.out / "suppression_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in all_rows:
                w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()})
        print(f"\nWritten: suppression_metrics.csv  ({len(all_rows)} rows)")

    (a.out / "candidate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print("Written: candidate_summary.json")

    # Parameter search structure
    param_search = {
        "models": a.models,
        "candidates": [c[0] for c in CANDIDATES],
        "suite_size": a.hr_size,
        "n_images": len(lr_suite),
        "summary": summary,
        "selection_note": (
            "P0 is the control. Candidates with lower A0/A1/A2 and PSNR >= P0 are preferred. "
            "Detail loss (A9_grad_ratio < 0.9) is a disqualifier. "
            "Final selection uses held-out images (Stage 9.8)."
        ),
    }
    (a.out / "parameter_search.json").write_text(
        json.dumps(param_search, indent=2), encoding="utf-8")
    print("Written: parameter_search.json")

    # Print ranking per model
    print("\n--- Candidate Ranking by PSNR (development set) ---")
    for mid in a.models:
        ranked = sorted(summary[mid].items(),
                        key=lambda x: x[1].get("psnr_mean", 0), reverse=True)
        print(f"\n  {mid}:")
        for cname, cs in ranked[:6]:
            psnr = cs.get("psnr_mean", float("nan"))
            a0 = cs.get("a0_ringing_near_edge_mean", float("nan"))
            a1 = cs.get("a1_overshoot_frac_mean", float("nan"))
            gr = cs.get("a9_grad_ratio_mean", float("nan"))
            print(f"    {cname:<24} PSNR={psnr:5.1f} A0={a0:.4f} A1={a1:.4f} grad={gr:.3f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
