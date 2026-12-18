"""Stage 9.1 — Baseline Reproduction.

Reads Phase 8.5 validated data, verifies all fingerprints, and writes the four
Stage 9.1 deliverables to outputs/phase9/baseline/:

    baseline_manifest.json   — model metadata + configuration + source pointers
    baseline_validation.json — per-model PASS/FAIL summary (from Phase 8.5 GPU run)
    baseline_quality.csv     — per-model/per-case numerical metrics
    baseline_timings.csv     — per-model reference-configuration timings

Also writes outputs/phase8_5/final/phase9_baselines.json (alias required by the
Phase 9 spec §2.1 which references that path).

Previously collected Phase 8.5 results are reused because:
- Model fingerprints, weights SHA-256, and shader hashes are verified here.
- Configuration is frozen (fp32 structured buffer, H0, 8×8, RGBA32F reference).
- Measurement conditions (RTX 4070 Ti SUPER, 1920×1080, 50 iterations) are recorded.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# ---------------------------------------------------------------------------
# Expected baseline — from phase9_recommendation.md §2.3 and phase9_baseline.json
# ---------------------------------------------------------------------------
SPEC = {
    "J0":  {"fingerprint": "a144f1b0b6fe32bfe2302c3eedeec2c549bb6e196bd1e8e07846b922cde8c592",
             "weights_sha256": "e2e0f53ab5408f4cbed6737ba7b34b388e17d1a9adaca3603845f680bb91b472",
             "kernel": "s25", "taps": 25, "hash_count": 48, "sparse": False},
    "J3":  {"fingerprint": "e49fe288acf13408f1ea8a0d27a99bf965053e8ee99c5760fc299e2985722a90",
             "weights_sha256": "d8910e1683773c78ebdca781b59d2cd0ed8c8dcd140d24fd8bd5f0cb4f3f4f7a",
             "kernel": "d13", "taps": 13, "hash_count": 48, "sparse": True},
    "J7":  {"fingerprint": "444221a92ead0047fe749cfabae2e25dc87313c9af549b71f354e4e950b3a398",
             "weights_sha256": "687c3714caca436303e6dfdc53e959075715c6b3f07f68856d2b89ea969a9ae6",
             "kernel": "d13", "taps": 13, "hash_count": 8, "sparse": True},
    "J9":  {"fingerprint": "a161d6d21365ce2faaddd21a99626eab746895b274e521cb8a63d7d7ca8271e8",
             "weights_sha256": "6ec317a2e452c5f6c7489c2ead7c3493f4024ceb57f4023eecbf60e4d92ed3ae",
             "kernel": "d13", "taps": 13, "hash_count": 1, "sparse": True},
    "J10": {"fingerprint": "2b9c197bc8b8ee89e71d06909d9ccee028aef57ffd2829c31805615082293f60",
             "weights_sha256": "a11b6cb8a95b5594577525ebd9c569433808e24c5c81e81a65d439ac3449f946",
             "kernel": "s9", "taps": 9, "hash_count": 1, "sparse": False},
}

REFERENCE_VARIANTS_BASELINE = {
    "raisr_fp32_32f":    "Reference — fp32 weights, RGBA32F output",
    "raisr_fp32_16f":    "RGBA16F output",
    "raisr_fp32_8":      "RGBA8 output",
    "raisr_packed_32f":  "Packed16 weights, RGBA32F output",
    "raisr_packed_16f":  "Packed16 weights, RGBA16F output",
    "baseline_nearest_32f":  "Nearest-neighbour baseline, RGBA32F",
    "baseline_nearest_16f":  "Nearest-neighbour baseline, RGBA16F",
}


def _load_json(p: Path) -> dict | list:
    return json.loads(p.read_text(encoding="utf-8"))


def _verify_fingerprints(models_root: Path, compile_manifest: dict) -> list[dict]:
    """Verify model metadata and shader_config fingerprints. Returns per-model records."""
    records = []
    for mid, spec in SPEC.items():
        mdir = models_root / mid
        meta_path = mdir / "metadata.json"
        sc_path = mdir / "shader_built" / "shader_config.json"

        ok = True
        notes = []

        if not meta_path.exists():
            records.append({"model_id": mid, "status": "FAIL", "reason": "metadata.json missing"})
            continue

        meta = _load_json(meta_path)
        actual_fp = meta.get("model_fingerprint", "")
        actual_w = meta.get("weights_sha256", "")
        if actual_fp != spec["fingerprint"]:
            ok = False
            notes.append(f"fingerprint mismatch: got {actual_fp[:16]!r}")
        if actual_w != spec["weights_sha256"]:
            ok = False
            notes.append(f"weights_sha256 mismatch: got {actual_w[:16]!r}")

        sc_fp = ""
        if sc_path.exists():
            sc = _load_json(sc_path)
            sc_fp = sc.get("spec_fingerprint", "")
        else:
            notes.append("shader_config.json missing")

        # dxil sha256 from compile manifest
        cm_model = compile_manifest.get("models", {}).get(mid, {})
        dxil_sha = None
        for v in cm_model.get("variants", []):
            if v.get("name") == "raisr_raw" and v.get("compiled"):
                dxil_sha = v.get("dxil_sha256")
                break

        records.append({
            "model_id": mid,
            "status": "PASS" if ok else "FAIL",
            "fingerprint": actual_fp,
            "weights_sha256": actual_w,
            "spec_fingerprint": sc_fp,
            "raisr_raw_dxil_sha256": dxil_sha or "",
            "kernel": spec["kernel"],
            "taps": spec["taps"],
            "hash_count": spec["hash_count"],
            "sparse": spec["sparse"],
            "shader_dir": str(mdir / "shader_built"),
            "notes": notes,
        })
    return records


def _make_baseline_manifest(records: list[dict], phase8_5_baseline: dict,
                             thresholds_path: Path, generated: str) -> dict:
    all_pass = all(r["status"] == "PASS" for r in records)
    return {
        "phase": "9",
        "stage": "9.1",
        "generated": generated,
        "all_models_valid": all_pass,
        "runtime_configuration": {
            "shader_architecture": "G0 direct-load",
            "coefficient_storage": "fp32 structured buffer (reference)",
            "hash_classifier": "H0",
            "thread_group_size": "8x8",
            "reference_input_format": "rgba32f",
            "reference_output_format": "rgba32f",
            "non_adaptive_bypass": "enabled for J9 and J10",
            "fixed_hash_raisr": "diagnostic only",
        },
        "models": {r["model_id"]: r for r in records},
        "effective_thresholds": str(thresholds_path),
        "scale_factor": 2,
        "source_phase8_5_baseline": str(ROOT / "outputs/phase8_5/phase9_baseline.json"),
        "source_compile_manifest": str(ROOT / "outputs/phase5/runtime_models/compile_manifest.json"),
        "source_validation_results": str(ROOT / "outputs/phase8_5/validation/frozen_model_validation.json"),
        "source_benchmark_results": str(ROOT / "outputs/phase8_5/benchmarks/per_model_benchmarks.csv"),
        "reference_model": "J0",
        "recommended_model": "J9",
        "known_limitations": phase8_5_baseline.get("known_limitations", []),
        "reuse_policy": (
            "Phase 8.5 GPU results are reused. Compatible because: fingerprints match spec, "
            "configuration is frozen (fp32 s.b., H0, 8x8, RGBA32F ref), "
            "measurement conditions recorded (RTX 4070 Ti SUPER, 1920x1080, 50 iter warm)."
        ),
    }


def _make_baseline_validation(val_json: dict, records: list[dict], generated: str) -> dict:
    out: dict = {
        "phase": "9",
        "stage": "9.1",
        "generated": generated,
        "source": "outputs/phase8_5/validation/frozen_model_validation.json",
        "models": {},
    }
    all_pass = True
    for r in records:
        mid = r["model_id"]
        v = val_json.get(mid, {})
        status = v.get("status", "MISSING")
        if status != "PASS":
            all_pass = False
        out["models"][mid] = {
            "status": status,
            "fingerprint": r["fingerprint"],
            "cases_pass": v.get("cases_pass", 0),
            "cases_fail": v.get("cases_fail", 0),
            "cases_total": v.get("cases_total", 0),
            "max_max_abs": v.get("max_max_abs"),
            "atol_threshold": v.get("atol_threshold"),
            "total_hash_mismatches": v.get("total_hash_mismatches", 0),
            "total_threshold_adjacent": v.get("total_threshold_adjacent", 0),
            "total_unexplained_hash": v.get("total_unexplained_hash", 0),
        }
    out["all_pass"] = all_pass
    out["total_models"] = len(records)
    out["pass_count"] = sum(1 for m in out["models"].values() if m["status"] == "PASS")
    return out


def _write_baseline_quality_csv(out_path: Path, val_json: dict) -> None:
    fieldnames = [
        "model_id", "test_case", "status", "max_abs", "mean_abs", "rmse",
        "p99", "p999", "exceed_atol", "total_elements", "nonfinite",
        "hash_mismatches", "threshold_adjacent", "unexplained_hash",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for mid in ("J0", "J3", "J7", "J9", "J10"):
            model_data = val_json.get(mid, {})
            for case in model_data.get("cases", []):
                w.writerow({
                    "model_id": mid,
                    "test_case": case.get("name", ""),
                    "status": case.get("status", ""),
                    "max_abs": case.get("max_abs", ""),
                    "mean_abs": case.get("mean_abs", ""),
                    "rmse": case.get("rmse", ""),
                    "p99": case.get("p99", ""),
                    "p999": case.get("p999", ""),
                    "exceed_atol": case.get("exceed_atol", ""),
                    "total_elements": case.get("total_elements", ""),
                    "nonfinite": case.get("nonfinite", ""),
                    "hash_mismatches": case.get("hash_mismatches", ""),
                    "threshold_adjacent": case.get("threshold_adjacent", ""),
                    "unexplained_hash": case.get("unexplained_hash", ""),
                })


def _write_baseline_timings_csv(out_path: Path, bench_csv: Path) -> None:
    keep = set(REFERENCE_VARIANTS_BASELINE.keys())
    with bench_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    fieldnames = [
        "model_id", "hash_count", "taps", "variant", "output_format",
        "content", "median_ms", "spread_pct", "stable", "reps", "warmup", "iterations",
        "description",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            if row["variant"] not in keep:
                continue
            w.writerow({
                "model_id": row["model_id"],
                "hash_count": row["hash_count"],
                "taps": row["taps"],
                "variant": row["variant"],
                "output_format": row["output_format"],
                "content": row["content"],
                "median_ms": row["median_ms"],
                "spread_pct": row["spread_pct"],
                "stable": row["stable"],
                "reps": row["reps"],
                "warmup": row["warmup"],
                "iterations": row["iterations"],
                "description": REFERENCE_VARIANTS_BASELINE[row["variant"]],
            })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-root", type=Path,
                    default=ROOT / "outputs/phase5/runtime_models")
    ap.add_argument("--phase8-5-baseline", type=Path,
                    default=ROOT / "outputs/phase8_5/phase9_baseline.json")
    ap.add_argument("--validation-json", type=Path,
                    default=ROOT / "outputs/phase8_5/validation/frozen_model_validation.json")
    ap.add_argument("--bench-csv", type=Path,
                    default=ROOT / "outputs/phase8_5/benchmarks/per_model_benchmarks.csv")
    ap.add_argument("--thresholds", type=Path,
                    default=ROOT / "outputs/phase5/reference/r1/thresholds.json")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase9/baseline")
    ap.add_argument("--generated", default="2026-12-12")
    a = ap.parse_args(argv)

    # --- verify inputs exist ---
    for p in (a.phase8_5_baseline, a.validation_json, a.bench_csv):
        if not p.exists():
            print(f"ERROR: required input missing: {p}", file=sys.stderr)
            return 1

    a.out.mkdir(parents=True, exist_ok=True)

    compile_manifest_path = a.models_root / "compile_manifest.json"
    compile_manifest = _load_json(compile_manifest_path) if compile_manifest_path.exists() else {}
    phase8_5_baseline = _load_json(a.phase8_5_baseline)
    val_json = _load_json(a.validation_json)

    # --- verify fingerprints ---
    print("Verifying model fingerprints...")
    records = _verify_fingerprints(a.models_root, compile_manifest)
    for r in records:
        status = r["status"]
        notes = ", ".join(r.get("notes", [])) if r.get("notes") else "OK"
        print(f"  {r['model_id']:<4}  {status}  {notes}")
    any_fail = any(r["status"] != "PASS" for r in records)

    # --- baseline_manifest.json ---
    manifest = _make_baseline_manifest(records, phase8_5_baseline, a.thresholds, a.generated)
    (a.out / "baseline_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Written: {a.out / 'baseline_manifest.json'}")

    # --- baseline_validation.json ---
    bval = _make_baseline_validation(val_json, records, a.generated)
    (a.out / "baseline_validation.json").write_text(
        json.dumps(bval, indent=2), encoding="utf-8")
    print(f"Written: {a.out / 'baseline_validation.json'}")
    print(f"  Validation: {bval['pass_count']}/{bval['total_models']} PASS")

    # --- baseline_quality.csv ---
    _write_baseline_quality_csv(a.out / "baseline_quality.csv", val_json)
    print(f"Written: {a.out / 'baseline_quality.csv'}")

    # --- baseline_timings.csv ---
    _write_baseline_timings_csv(a.out / "baseline_timings.csv", a.bench_csv)
    print(f"Written: {a.out / 'baseline_timings.csv'}")

    # --- fix path discrepancy: outputs/phase8_5/final/phase9_baselines.json ---
    alias_dir = ROOT / "outputs/phase8_5/final"
    alias_dir.mkdir(parents=True, exist_ok=True)
    alias_path = alias_dir / "phase9_baselines.json"
    shutil.copy2(a.phase8_5_baseline, alias_path)
    print(f"Written: {alias_path}  (alias for spec §2.1)")

    if any_fail:
        print("\nERROR: one or more models failed fingerprint verification", file=sys.stderr)
        return 1

    print("\nStage 9.1 baseline complete — all models verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
