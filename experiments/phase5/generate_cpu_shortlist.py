"""Generate CPU candidate shortlist from quality evaluation results.

Reads quality_metrics.csv files from solver_search, kernel_search, hash_search,
and feature_ablation, then produces cpu_candidate_summary.csv and cpu_shortlist.json.

Usage:
    python experiments/phase5/generate_cpu_shortlist.py \\
        --output outputs/phase5/final
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


COEFF_BYTES = {
    "s9": 48 * 9 * 4 * 4,
    "d13": 48 * 13 * 4 * 4,
    "k17": 48 * 17 * 4 * 4,
    "n21": 48 * 21 * 4 * 4,
    "s25": 48 * 25 * 4 * 4,
}
REQUIRED_HALO = {
    "s9": 1, "d13": 2, "k17": 2, "n21": 2, "s25": 2,
}
MACS_PER_LR = {
    "s9": 36, "d13": 52, "k17": 68, "n21": 84, "s25": 100,
}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="outputs/phase5/final")
    ap.add_argument("--results-dir", default="outputs/phase5")
    args = ap.parse_args(argv)

    base = Path(args.results_dir)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel_rows = load_csv(base / "kernel_search/quality_metrics.csv")
    solver_rows = load_csv(base / "solver_search/quality_metrics.csv")
    hash_rows = load_csv(base / "hash_search/quality_metrics.csv")
    ablation_rows = load_csv(base / "feature_ablation/quality_metrics.csv")

    # Build candidate list
    candidates = []

    # --- Kernel candidates (with matched solver S2 dc-only) ---
    for row in kernel_rows:
        kname = row["kernel"]
        candidates.append({
            "candidate_id": f"kernel_{kname}",
            "kernel": kname,
            "tap_count": int(row["taps"]),
            "hash_count": 48,
            "solver": row["solver"],
            "features": "angle8+strength3+coherence2",
            "psnr_luma": float(row["psnr_luma"]),
            "ssim_luma": float(row["ssim_luma"]),
            "psnr_rgb": float(row["psnr_rgb"]),
            "coefficient_bytes": COEFF_BYTES.get(kname, -1),
            "required_halo": REQUIRED_HALO.get(kname, -1),
            "theoretical_macs_per_lr_pixel": MACS_PER_LR.get(kname, -1),
            "source": "kernel_search",
            "notes": "",
        })

    # --- Solver candidates (s25 with different solvers) ---
    best_solver_psnr = max((float(r["psnr_luma"]) for r in solver_rows), default=0.0)
    for row in solver_rows:
        sid = row["model_id"]
        psnr = float(row["psnr_luma"])
        if psnr >= best_solver_psnr - 0.05:  # top solvers
            candidates.append({
                "candidate_id": f"solver_{sid}",
                "kernel": "s25",
                "tap_count": 25,
                "hash_count": 48,
                "solver": f"{sid} ({row['solver']})",
                "features": "angle8+strength3+coherence2",
                "psnr_luma": psnr,
                "ssim_luma": float(row["ssim_luma"]),
                "psnr_rgb": float(row["psnr_rgb"]),
                "coefficient_bytes": COEFF_BYTES["s25"],
                "required_halo": 2,
                "theoretical_macs_per_lr_pixel": 100,
                "source": "solver_search",
                "notes": f"dc={row['dc']}, prior={row['prior_strength']}",
            })

    # --- Hash search candidates ---
    for row in hash_rows:
        cid = row["config_id"]
        A, S, C = int(row["angle_bins"]), int(row["strength_bins"]), int(row["coherence_bins"])
        H = int(row["hash_count"])
        coeff_bytes = H * 25 * 4 * 4  # s25 kernel
        candidates.append({
            "candidate_id": f"hash_{cid}",
            "kernel": "s25",
            "tap_count": 25,
            "hash_count": H,
            "solver": row["solver"],
            "features": f"angle{A}+strength{S}+coherence{C}",
            "psnr_luma": float(row["psnr_luma"]),
            "ssim_luma": float(row["ssim_luma"]),
            "psnr_rgb": float(row["psnr_rgb"]),
            "coefficient_bytes": coeff_bytes,
            "required_halo": 2,
            "theoretical_macs_per_lr_pixel": 100,
            "source": "hash_search",
            "notes": "",
        })

    # --- Feature ablation candidates ---
    for row in ablation_rows:
        aid = row["ablation_id"]
        A, S, C = int(row["angle_bins"]), int(row["strength_bins"]), int(row["coherence_bins"])
        H = int(row["hash_count"])
        coeff_bytes = H * 25 * 4 * 4
        candidates.append({
            "candidate_id": f"ablation_{aid}",
            "kernel": "s25",
            "tap_count": 25,
            "hash_count": H,
            "solver": row["solver"],
            "features": f"angle{A}+strength{S}+coherence{C}",
            "psnr_luma": float(row["psnr_luma"]),
            "ssim_luma": float(row["ssim_luma"]),
            "psnr_rgb": float(row["psnr_rgb"]),
            "coefficient_bytes": coeff_bytes,
            "required_halo": 2,
            "theoretical_macs_per_lr_pixel": 100,
            "source": "feature_ablation",
            "notes": aid,
        })

    # Write summary CSV
    csv_path = out_dir / "cpu_candidate_summary.csv"
    if candidates:
        fields = list(candidates[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(candidates)
    print(f"Wrote {csv_path} ({len(candidates)} candidates)")

    # --- Shortlist selection ---
    # Find reference (s25, best solver)
    reference = max(
        [c for c in candidates if c["kernel"] == "s25" and c["source"] == "kernel_search"],
        key=lambda c: c["psnr_luma"],
        default=None,
    )

    # Find best reduced-tap model
    sparse_candidates = [
        c for c in candidates if c["source"] == "kernel_search" and c["kernel"] != "s25"
    ]
    best_sparse = max(sparse_candidates, key=lambda c: c["psnr_luma"], default=None)

    # Find best reduced-feature (single ablation, h<48)
    ref_psnr = reference["psnr_luma"] if reference else 0.0
    reduced_feature = None
    for c in sorted(candidates, key=lambda c: -c["psnr_luma"]):
        if (c["source"] == "feature_ablation"
                and c["hash_count"] < 48
                and c["psnr_luma"] >= ref_psnr - 0.15):
            reduced_feature = c
            break

    # Find combined (reduced tap + reduced feature) - use best sparse kernel
    # with the reduced feature config if quality acceptable
    combined = None
    if best_sparse and reduced_feature:
        # Estimate combined coefficient bytes: sparse_taps × reduced_hash × 4phases × 4bytes
        sparse_taps = best_sparse["tap_count"]
        reduced_H = reduced_feature["hash_count"]
        combined_bytes = sparse_taps * reduced_H * 4 * 4
        # We don't have a trained combined model but can flag it as a candidate
        combined = {
            "candidate_id": f"combined_{best_sparse['kernel']}_{reduced_feature['candidate_id'].split('_',1)[-1]}",
            "kernel": best_sparse["kernel"],
            "tap_count": sparse_taps,
            "hash_count": reduced_H,
            "solver": "S3 (prior+dc)",
            "features": reduced_feature["features"],
            "psnr_luma": None,  # not yet trained
            "ssim_luma": None,
            "psnr_rgb": None,
            "coefficient_bytes": combined_bytes,
            "required_halo": REQUIRED_HALO.get(best_sparse["kernel"], 2),
            "theoretical_macs_per_lr_pixel": MACS_PER_LR.get(best_sparse["kernel"], -1),
            "source": "shortlist_proposed",
            "notes": "not yet trained — proposed candidate only",
        }

    shortlisted = []
    if reference:
        shortlisted.append({**reference, "role": "reference"})
    if best_sparse:
        shortlisted.append({**best_sparse, "role": "reduced_tap"})
    if reduced_feature:
        shortlisted.append({**reduced_feature, "role": "reduced_feature"})
    if combined:
        shortlisted.append({**combined, "role": "combined_proposed"})

    shortlist = {
        "reference_model": reference,
        "shortlisted": shortlisted,
        "selection_date": "2026-12-10",
        "selection_criteria": {
            "reduced_tap": "highest PSNR among non-s25 kernels",
            "reduced_feature": "highest PSNR among feature ablations with hash_count < 48 and PSNR >= reference - 0.15 dB",
            "combined": "proposed candidate: best sparse kernel with reduced feature config (not yet trained)",
        },
        "selection_note": (
            "CPU shortlist based on 100-image synthetic smoke dataset. "
            "Hash search used 520-image synthetic dataset (338/78/104 split). "
            "Natural-image validation is blocked. "
            "GPU execution metrics are unavailable. "
            "Combined candidate is proposed but not yet trained."
        ),
        "dataset_note": "kernel_search and solver_search evaluated on 10 synthetic test images; hash_search evaluated on 104 synthetic test images",
    }

    shortlist_path = out_dir / "cpu_shortlist.json"
    shortlist_path.write_text(json.dumps(shortlist, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {shortlist_path}")
    if reference:
        print(f"  Reference: {reference['candidate_id']} PSNR={reference['psnr_luma']:.4f}")
    if best_sparse:
        print(f"  Reduced tap: {best_sparse['candidate_id']} taps={best_sparse['tap_count']} PSNR={best_sparse['psnr_luma']:.4f}")
    if reduced_feature:
        print(f"  Reduced feature: {reduced_feature['candidate_id']} hash={reduced_feature['hash_count']} PSNR={reduced_feature['psnr_luma']:.4f}")
    if combined:
        print(f"  Combined (proposed): {combined['candidate_id']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
