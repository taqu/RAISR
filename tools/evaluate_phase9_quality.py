"""Stage 9.8 — Image Quality Evaluation for Artifact Suppression Candidates.

Evaluates all retained suppression candidates (P0, P1, P4_range, P5_p1_bilin)
against the Phase 9 synthetic suite using CPU reference inference.

Comparison baselines: bilinear, bicubic, frozen RAISR P0 (all 5 models),
plus the retained suppression variants.

Outputs:
    outputs/phase9/quality/
        quality_metrics.csv    — per-candidate/image/model PSNR + artifact metrics
        quality_summary.json   — model × candidate mean metrics
        acceptance_criteria.json
        robustness.json        — worst-case images per candidate

Usage:
    uv run python tools/evaluate_phase9_quality.py [--models J9 J10] [--hr-size 256]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.config import DegradationConfig
from raisr.degradation import make_lr
from raisr.interpolation import upscale as bilinear_upscale
from raisr.metrics import evaluate_pair
from raisr.phase9.artifacts import compute_artifact_metrics
from raisr.phase9.suppression import (
    P0Config, P1Config, P4Config, P5Config,
    apply_p0, apply_p1, apply_p4, apply_p5,
)
from raisr.phase9.synthetic import generate_phase9_suite, _categorize
from run_phase9_artifact_analysis import load_model_spec, cpu_raisr_unclipped, bilinear_ref

MODELS = ["J0", "J3", "J7", "J9", "J10"]
SCALE = 2

# Retained candidates after Stage 9.4 evaluation
RETAINED = [
    ("P0",         apply_p0, P0Config()),
    ("P1",         apply_p1, P1Config(enabled=True)),
    ("P4_range",   apply_p4, P4Config(enabled=True, signal="local_range")),
    ("P5_p1_bilin", apply_p5, P5Config(enabled=True, luma_mode="p1", chroma_mode="bilinear")),
]

# Provisional quality acceptance budget vs P0 (engineering assumption, not production threshold)
ACCEPT = {
    "psnr_luma_full_delta_min": -0.05,   # suppressed PSNR must not fall > 0.05 dB below P0
    "a0_ratio_max": 1.10,                 # A0 must not worsen by more than 10%
    "a1_ratio_max": 1.10,                 # A1 must not worsen by more than 10%
    "a9_grad_ratio_min": 0.90,            # gradient preservation >= 90% of P0
}


def _safe(v):
    return float(v) if np.isfinite(v) else None


def evaluate_model(
    model_id: str,
    lr_suite: dict,
    hr_suite: dict,
    weights: np.ndarray,
    spec: dict,
) -> list[dict]:
    rows = []
    for img_name, lr_img in lr_suite.items():
        hr_ref = hr_suite[img_name]
        raisr_unclipped = cpu_raisr_unclipped(lr_img, weights, spec)
        bil = bilinear_ref(lr_img)

        # Bicubic reference
        bic = np.clip(bilinear_upscale(lr_img, SCALE, method="bicubic"), 0, 1).astype(np.float32)

        for cand_name, fn, cfg in [("bilinear", None, None), ("bicubic", None, None)] + list(RETAINED):
            if cand_name == "bilinear":
                hr_cand = np.clip(bil, 0, 1).astype(np.float32)
            elif cand_name == "bicubic":
                hr_cand = bic
            else:
                hr_cand = fn(raisr_unclipped, lr_img, bil, cfg).astype(np.float32)

            # Compare against HR ground truth
            hr_ref_clipped = np.clip(hr_ref, 0, 1).astype(np.float32)
            m = evaluate_pair(hr_ref_clipped, hr_cand, border=4)

            # Artifact metrics vs bilinear reference; also pass HR GT for a9_*_vs_gt
            art = compute_artifact_metrics(lr_img, hr_cand, bil, hr_gt=hr_ref_clipped)

            rows.append({
                "model_id": model_id,
                "candidate": cand_name,
                "image": img_name,
                "category": _categorize(img_name),
                "psnr_luma_full": _safe(m["luma_full"]["psnr"]),
                "ssim_luma_full": _safe(m["luma_full"]["ssim"]),
                "psnr_rgb_full": _safe(m["rgb_full"]["psnr"]),
                "ssim_rgb_full": _safe(m["rgb_full"]["ssim"]),
                "mae_luma": _safe(m["luma_full"]["mae"]),
                **{k: _safe(v) if isinstance(v, float) else v for k, v in art.items()},
            })
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/quality")
    ap.add_argument("--hr-size", type=int, default=256)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)

    print(f"Generating Phase 9 synthetic suite at {a.hr_size}×{a.hr_size}...")
    hr_suite = generate_phase9_suite(a.hr_size, a.hr_size, seed=a.seed)
    deg_cfg = DegradationConfig(method="bicubic", antialias=True)
    lr_suite = {name: make_lr(hr, SCALE, deg_cfg) for name, hr in hr_suite.items()}
    print(f"  {len(lr_suite)} images")

    models_data = {}
    for mid in a.models:
        models_data[mid] = load_model_spec(mid)
        print(f"  Loaded {mid}")

    all_rows: list[dict] = []
    summary: dict = {}
    t0 = time.monotonic()

    for mid in a.models:
        weights, spec = models_data[mid]
        print(f"\n=== {mid} ===")
        rows = evaluate_model(mid, lr_suite, hr_suite, weights, spec)
        all_rows.extend(rows)

        # Build per-candidate summary
        summary[mid] = {}
        for cand_name in ["bilinear", "bicubic"] + [c[0] for c in RETAINED]:
            crows = [r for r in rows if r["candidate"] == cand_name]
            numeric_keys = ["psnr_luma_full", "ssim_luma_full", "psnr_rgb_full",
                            "a0_ringing_near_edge", "a1_overshoot_frac", "a9_grad_ratio"]
            cs: dict = {"n": len(crows)}
            for k in numeric_keys:
                vals = [r[k] for r in crows if r.get(k) is not None]
                if vals:
                    cs[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            summary[mid][cand_name] = cs

        p0s = summary[mid].get("P0", {})
        for cand_name in [c[0] for c in RETAINED]:
            cs = summary[mid].get(cand_name, {})
            d_psnr = cs.get("psnr_luma_full_mean", 0) - p0s.get("psnr_luma_full_mean", 0)
            print(f"  {cand_name:<20} PSNR={cs.get('psnr_luma_full_mean', float('nan')):.2f}dB "
                  f"({d_psnr:+.2f} vs P0) "
                  f"A0={cs.get('a0_ringing_near_edge_mean', float('nan')):.4f} "
                  f"A1={cs.get('a1_overshoot_frac_mean', float('nan')):.4f}")

    elapsed = time.monotonic() - t0
    print(f"\nTotal: {elapsed:.1f}s, {len(all_rows)} rows")

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        with (a.out / "quality_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in all_rows:
                w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()})
        print(f"Written: quality_metrics.csv ({len(all_rows)} rows)")

    (a.out / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Written: quality_summary.json")

    # Acceptance criteria evaluation
    acceptance: dict = {}
    for mid in a.models:
        acceptance[mid] = {}
        p0_m = summary[mid].get("P0", {})
        for cand_name, _, _ in RETAINED:
            if cand_name == "P0":
                continue
            cs = summary[mid].get(cand_name, {})
            p0_psnr = p0_m.get("psnr_luma_full_mean", 0)
            cand_psnr = cs.get("psnr_luma_full_mean", 0)
            p0_a0 = p0_m.get("a0_ringing_near_edge_mean", 1)
            cand_a0 = cs.get("a0_ringing_near_edge_mean", 1)
            p0_a1 = p0_m.get("a1_overshoot_frac_mean", 1)
            cand_a1 = cs.get("a1_overshoot_frac_mean", 1)
            p0_a9 = p0_m.get("a9_grad_ratio_mean", 1)
            cand_a9 = cs.get("a9_grad_ratio_mean", 0)

            checks = {
                "psnr_delta": round(cand_psnr - p0_psnr, 4),
                "psnr_pass": (cand_psnr - p0_psnr) >= ACCEPT["psnr_luma_full_delta_min"],
                "a0_ratio": round(cand_a0 / p0_a0, 4) if p0_a0 > 0 else None,
                "a0_pass": (cand_a0 / p0_a0 <= ACCEPT["a0_ratio_max"]) if p0_a0 > 0 else False,
                "a1_ratio": round(cand_a1 / p0_a1, 4) if p0_a1 > 0 else None,
                "a1_pass": (cand_a1 / p0_a1 <= ACCEPT["a1_ratio_max"]) if p0_a1 > 0 else False,
                "a9_ratio": round(cand_a9 / p0_a9, 4) if p0_a9 > 0 else None,
                "a9_pass": (cand_a9 / p0_a9 >= ACCEPT["a9_grad_ratio_min"]) if p0_a9 > 0 else False,
            }
            checks["overall_pass"] = all(v for k, v in checks.items() if k.endswith("_pass"))
            acceptance[mid][cand_name] = checks

    accept_doc = {
        "note": (
            "Provisional engineering acceptance budget. "
            "These are experimental thresholds derived from development images, "
            "not approved production requirements."
        ),
        "budget": ACCEPT,
        "results": acceptance,
    }
    (a.out / "acceptance_criteria.json").write_text(json.dumps(accept_doc, indent=2), encoding="utf-8")
    print("Written: acceptance_criteria.json")

    # Robustness: worst-case images per candidate
    robustness: dict = {}
    for cand_name, _, _ in RETAINED:
        worst_psnr = sorted(
            [r for r in all_rows if r["candidate"] == cand_name and r.get("psnr_luma_full") is not None],
            key=lambda r: r["psnr_luma_full"]
        )[:5]
        worst_a0 = sorted(
            [r for r in all_rows if r["candidate"] == cand_name and r.get("a0_ringing_near_edge") is not None],
            key=lambda r: -r["a0_ringing_near_edge"]
        )[:5]
        robustness[cand_name] = {
            "worst_psnr": [
                {"model": r["model_id"], "image": r["image"], "category": r["category"],
                 "psnr": r["psnr_luma_full"]}
                for r in worst_psnr
            ],
            "worst_a0": [
                {"model": r["model_id"], "image": r["image"], "category": r["category"],
                 "a0": r["a0_ringing_near_edge"]}
                for r in worst_a0
            ],
        }

    (a.out / "robustness.json").write_text(json.dumps(robustness, indent=2), encoding="utf-8")
    print("Written: robustness.json")

    # Print acceptance summary
    print("\n--- Acceptance Summary ---")
    for mid in a.models:
        print(f"\n  {mid}:")
        for cand_name, _, _ in RETAINED:
            if cand_name == "P0":
                continue
            r = acceptance[mid].get(cand_name, {})
            status = "PASS" if r.get("overall_pass") else "FAIL"
            print(f"    {cand_name:<20} {status}  "
                  f"PSNR_delta={r.get('psnr_delta','?'):.3f}  "
                  f"A0_ratio={r.get('a0_ratio','?')}  "
                  f"A9_ratio={r.get('a9_ratio','?')}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
