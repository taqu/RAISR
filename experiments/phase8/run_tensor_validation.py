"""Phase 8 CPU tensor validation (Level A): H0 vs H1..H5 on supplied synthetic tensors, classified against R64.

    uv run python experiments/phase8/run_tensor_validation.py --scale development --seed 123 --output outputs/phase8/tensor_validation

Scales: smoke 10,000 | development 1,000,000 | extended 10,000,000 tensors per configuration (proposed engineering defaults).
All thresholds are SYNTHETIC test fixtures, except `golden_thresholds_8x3x2` which uses the Phase 3 golden model's own metadata
(a J0-shaped STAND-IN, not J0).  Nothing here is image-quality evidence.
Exit code 0 when every deviation is explained by the derived bounds, 1 when an error-class / unexplained deviation exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase8 import boundary_analysis as ba  # noqa: E402
from raisr.phase8 import fast_hash, reference, tensors  # noqa: E402
from raisr.phase8.degeneracy import DegeneracyPolicy, tensor_contract_violations  # noqa: E402
from raisr.phase8.reference import HashSpec  # noqa: E402

SCALES = {"smoke": 10_000, "development": 1_000_000, "extended": 10_000_000}
CHUNK = 1_000_000
OK = {"EXACT_MATCH", "HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE", "DEGENERACY_POLICY_DIFFERENCE"}
KIND = {"H0": "R32", "H1": ("ALG32", "R32", "R32"), "H2": ("R32", "ALG32", "R32"), "H3": ("R32", "R32", "ALG32"), "H4": ("ALG32",) * 3, "H5": ("ALG32", "R32", "R32")}


def kinds(v):
    k = KIND[v]
    return k if isinstance(k, str) else dict(zip(("angle", "strength", "coherence"), k))


def golden_spec(path: Path) -> HashSpec:
    md = json.loads(path.read_text(encoding="utf-8"))
    f = md["features"]
    return HashSpec(f["angle_bins"], tuple(f["strength_thresholds"]), tuple(f["coherence_thresholds"]), DegeneracyPolicy(f["tensor_snap_rel"], f["flat_epsilon"]),
                    f"golden model metadata (stand-in, NOT J0) weights_sha256={md['weights_sha256']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=list(SCALES), default="development")
    ap.add_argument("--samples", type=int)
    ap.add_argument("--threshold-aware", action="store_true", help="half of each chunk placed near this spec's thresholds / flat / snap / rank-one / near-invalid")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--golden-metadata", type=Path, default=ROOT / "tests/fixtures/phase3_golden/model/metadata.json")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/phase8/tensor_validation")
    a = ap.parse_args(argv)
    n_total = a.samples or SCALES[a.scale]
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "boundary_fixtures").mkdir(exist_ok=True)
    specs = dict(tensors.SYNTH_CONFIGS)
    if a.golden_metadata.is_file():
        specs["golden_thresholds_8x3x2"] = golden_spec(a.golden_metadata)
    result = {"scale": a.scale, "tensors_per_config": n_total, "seed": a.seed, "chunk": CHUNK, "generator": "raisr.phase8.tensors.random_tensors (25% boundary-enriched, log-uniform magnitude 1e-8..10)",
              "configs": {}}
    rows, bad = [], 0
    for name, spec in specs.items():
        variants = ["H0", "H1", "H2", "H3", "H4"] + (["H5"] if spec.strength_bins == 1 and spec.coherence_bins == 1 else [])
        if spec.strength_bins == 1 and spec.coherence_bins == 1:
            variants = ["H0", "H1", "H4", "H5"]
        agg = {v: {} for v in variants}
        vs_h0 = {v: {"angle": 0, "strength": 0, "coherence": 0, "hash": 0} for v in variants}
        invalid = 0
        range_viol = 0
        bad_hash = {v: 0 for v in variants}
        done, ci = 0, 0
        while done < n_total:
            m = min(CHUNK, n_total - done)
            A, B, C = tensors.random_tensors(m, a.seed + ci * 7919)
            if a.threshold_aware:                       # replace the second half of every chunk with threshold-aware tensors for THIS spec
                h = m // 2
                At, Bt, Ct, _ = tensors.threshold_aware_tensors(m - h, a.seed + ci * 7919 + 1, spec)
                A, B, C = np.concatenate([A[:h], At]), np.concatenate([B[:h], Bt]), np.concatenate([C[:h], Ct])
            invalid += int(tensor_contract_violations(A, B, C).sum())
            range_viol += int((~np.isfinite(A) | ~np.isfinite(B) | ~np.isfinite(C)).sum())
            truth = reference.reference_bins(A, B, C, spec, np.float64)
            h0 = fast_hash.compute_hash(A, B, C, spec, "H0", np.float32)
            for v in variants:
                r = fast_hash.compute_hash(A, B, C, spec, v, np.float32)
                res = ba.classify_deviations(A, B, C, spec, truth, {"x": r}, {"x": kinds(v)})["x"]
                for k, c in res["counts"].items():
                    if c:
                        agg[v][k] = agg[v].get(k, 0) + c
                for k in ("angle", "strength", "coherence", "hash"):
                    vs_h0[v][k] += int((r[k] != h0[k]).sum())
                bad_hash[v] += int((r["hash"] >= spec.hash_count).sum())
                for k, ex in res["examples"].items():
                    if k not in OK:
                        agg[v].setdefault("_examples", {}).setdefault(k, ex)
            done += m
            ci += 1
        Ab, Bb, Cb, lab = tensors.boundary_tensors(spec, a.seed)
        np.savez_compressed(a.output / "boundary_fixtures" / f"{name}.npz", A=Ab, B=Bb, C=Cb, family=lab, spec_source=spec.source)
        result["configs"][name] = {"spec_source": spec.source, "strength_thresholds": list(spec.strength_thresholds), "coherence_thresholds": list(spec.coherence_thresholds),
                                   "tensors": n_total, "invalid_tensors_in_input": invalid, "non_finite_inputs": range_viol, "hash_out_of_range": bad_hash, "threshold_aware": a.threshold_aware, "variants": agg, "fp32_variant_vs_H0_mismatches": vs_h0}
        for v in variants:
            for k, c in agg[v].items():
                if k != "_examples":
                    rows.append([name, v, k, c])
            if any(k not in OK and k != "_examples" for k in agg[v]):
                bad = 1
        print(f"{name:<26} {n_total} tensors  " + "  ".join(f"{v}:{ {k: c for k, c in agg[v].items() if k not in ('EXACT_MATCH', '_examples')} }" for v in variants))
    (a.output / "randomized_results.json").write_text(json.dumps(result, indent=2, default=int), encoding="utf-8")
    with (a.output / "classification_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "variant", "class_vs_R64", "count"])
        w.writerows(rows)
    print("STATUS:", "PASS (all deviations explained by derived bounds)" if not bad else "FAIL (error-class deviations; see randomized_results.json)")
    return bad


if __name__ == "__main__":
    sys.exit(main())
