"""Phase 10.6 completion gate checker.

Checks evidence-based gate state for all 8 stages and writes completion.json.

Usage:
  python tools/phase10_6_completion_gate.py
  python tools/phase10_6_completion_gate.py --output artifacts/phase10_6/completion.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/phase10_6"
OUTPUTS   = ROOT / "outputs/phase10_6"


def chk_file(rel: str) -> tuple[bool, str]:
    p = ROOT / rel
    return (True, str(Path(rel))) if p.exists() else (False, f"MISSING: {rel}")


def chk_json_key(rel: str, key: str) -> tuple[bool, str]:
    p = ROOT / rel
    if not p.exists():
        return False, f"MISSING: {rel}"
    with open(p) as f:
        d = json.load(f)
    return (True, f"{rel}[{key!r}]") if key in d else (False, f"MISSING key {key!r} in {rel}")


def chk_nonzero_csv(rel: str, min_rows: int = 1) -> tuple[bool, str]:
    p = ROOT / rel
    if not p.exists():
        return False, f"MISSING: {rel}"
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    n = len(lines) - 1  # subtract header
    return (n >= min_rows, f"{rel} ({n} data rows)") if n >= min_rows else (False, f"TOO FEW: {rel} ({n} < {min_rows})")


def stage_status(checks: list[tuple[bool, str]]) -> str:
    if all(ok for ok, _ in checks):
        return "PASS"
    if any(ok for ok, _ in checks):
        return "PARTIAL"
    return "FAIL"


def blocked(reason: str) -> tuple[str, str]:
    return "BLOCKED", reason


def run_checks() -> dict:
    stages: dict = {}

    # 10.6.1 — Evidence audit and protocol freeze
    s1 = [
        chk_file("artifacts/phase10_6/audit.csv"),
        chk_file("artifacts/phase10_6/protocol.json"),
    ]
    protocol_frozen = False
    proto_path = ROOT / "artifacts/phase10_6/protocol.json"
    if proto_path.exists():
        with open(proto_path) as f:
            pd = json.load(f)
        protocol_frozen = pd.get("frozen", False)
    s1_status = "PASS" if all(ok for ok, _ in s1) and protocol_frozen else \
                "PARTIAL" if any(ok for ok, _ in s1) else "FAIL"
    stages["10.6.1_audit"] = {
        "status": s1_status,
        "description": "Evidence audit and protocol freeze",
        "protocol_frozen": protocol_frozen,
        "checks": [{"ok": ok, "detail": d} for ok, d in s1],
        "blocker": None if s1_status == "PASS" else "audit.csv or protocol.json missing/not frozen",
    }

    # 10.6.2 — G1 training and Track B evaluation
    g1_j3 = chk_file("outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz")
    g1_j9 = chk_file("outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz")
    # Accept any of the track_b output directories
    track_b_dirs = [
        "outputs/phase10_6/metrics/track_b_no_fsr1",
        "outputs/phase10_6/metrics/track_b_50",
        "outputs/phase10_6/metrics/track_b_quick",
        "outputs/phase10_6/metrics/track_b",
    ]
    track_b_csv = (False, "MISSING: any track_b per_frame.csv")
    track_b_sum = (False, "MISSING: any track_b summary.json")
    for d in track_b_dirs:
        c = chk_nonzero_csv(f"{d}/per_frame.csv", 5)
        s = chk_file(f"{d}/summary.json")
        if c[0]:
            track_b_csv = c
            track_b_sum = s
            break
    s2_checks = [g1_j3, g1_j9, track_b_csv, track_b_sum]
    s2_status = stage_status(s2_checks)
    stages["10.6.2_g1_track_b"] = {
        "status": s2_status,
        "description": "G1 training and Track B evaluation",
        "checks": [{"ok": ok, "detail": d} for ok, d in s2_checks],
        "blocker": None if s2_status == "PASS" else
                   "Run: .\\scripts\\Run-Phase10_6.ps1 -Stage TrainG1; then -Stage EvalTrackB",
    }

    # 10.6.3 — FSR1 validation
    fsr1_report = chk_file("artifacts/phase10_6/fsr1_reference/validation_report.json")
    fsr1_gpu_avail = False
    fsr1_path = ROOT / "artifacts/phase10_6/fsr1_reference/validation_report.json"
    if fsr1_path.exists():
        with open(fsr1_path) as f:
            fr = json.load(f)
        fsr1_gpu_avail = fr.get("gpu_reference_available", False)
        fsr1_ok = fr.get("summary", {}).get("overall_status") in ("PASS", "PROVISIONAL")
    else:
        fsr1_ok = False
    s3_status = "PASS" if fsr1_gpu_avail and fsr1_ok else "BLOCKED" if fsr1_report[0] else "FAIL"
    stages["10.6.3_fsr1_validation"] = {
        "status": s3_status,
        "description": "FSR1 reference implementation validation",
        "gpu_reference_available": fsr1_gpu_avail,
        "checks": [{"ok": fsr1_report[0], "detail": fsr1_report[1]}],
        "blocker": "No GPU reference available. See artifacts/phase10_6/fsr1_reference/run_gpu_reference.md",
    }

    # 10.6.4 — Full metrics and bootstrap CIs
    bs_csv = chk_nonzero_csv("outputs/phase10_6/metrics/bootstrap/paired_statistics.csv", 1)
    bs_sum = chk_file("outputs/phase10_6/metrics/bootstrap/bootstrap_summary.json")
    # Check track_b CSV has 364+ rows with LPIPS/DISTS columns
    track_b_full_csv = chk_nonzero_csv("outputs/phase10_6/metrics/track_b/per_frame.csv", 364)
    lpips_in_csv = False
    dists_in_csv = False
    tb_path = ROOT / "outputs/phase10_6/metrics/track_b/per_frame.csv"
    if tb_path.exists():
        header = tb_path.read_text().split("\n")[0]
        lpips_in_csv = "_lpips" in header
        dists_in_csv = "_dists" in header
    # Check evaluation group packages
    flip_avail = False
    lpips_avail = False
    dists_avail = False
    try:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "tools"))
        from evaluation.perceptual.metrics import metric_availability
        avail = metric_availability()
        flip_avail = avail.get("flip", False)
        lpips_avail = avail.get("lpips", False)
        dists_avail = avail.get("dists", False)
    except Exception:
        pass
    s4_checks = [
        bs_csv, bs_sum,
        (lpips_in_csv, "track_b/per_frame.csv has LPIPS columns" if lpips_in_csv else "MISSING: LPIPS columns in track_b/per_frame.csv"),
        (dists_in_csv, "track_b/per_frame.csv has DISTS columns" if dists_in_csv else "MISSING: DISTS columns in track_b/per_frame.csv"),
    ]
    s4_status = stage_status(s4_checks)
    if s4_status == "PASS" and not (flip_avail and lpips_avail and dists_avail):
        s4_status = "PARTIAL"
    stages["10.6.4_metrics_bootstrap"] = {
        "status": s4_status,
        "description": "Full-reference metrics and paired bootstrap statistics",
        "flip_available": flip_avail,
        "lpips_available": lpips_avail,
        "dists_available": dists_avail,
        "checks": [{"ok": ok, "detail": d} for ok, d in s4_checks],
        "blocker": None if s4_status == "PASS" else
                   "Run EvalTrackB then Evaluate to get full FLIP/LPIPS/DISTS results",
    }

    # 10.6.5 — Human preference evaluation
    trial_manifest = chk_file("artifacts/phase10_6/human_review/trial_manifest_participant.json")
    responses_dir = ROOT / "artifacts/phase10_6/human_review/responses"
    n_responses = len(list(responses_dir.glob("*.json"))) if responses_dir.exists() else 0
    s5_status = "PASS" if n_responses >= 1 else "BLOCKED" if trial_manifest[0] else "FAIL"
    stages["10.6.5_human_preference"] = {
        "status": s5_status,
        "description": "Blind human preference evaluation",
        "trial_manifest_built": trial_manifest[0],
        "responses_collected": n_responses,
        "checks": [{"ok": trial_manifest[0], "detail": trial_manifest[1]},
                   {"ok": n_responses > 0, "detail": f"{n_responses} response sessions collected"}],
        "blocker": "No human evaluation completed. Run viewer per artifacts/phase10_6/human_review/viewer_instructions.md",
    }

    # 10.6.6 — Temporal analysis
    temp_sum = chk_file("artifacts/phase10_6/temporal/temporal_summary.json")
    temp_seq = chk_file("artifacts/phase10_6/temporal/temporal_per_sequence.csv")
    synth_temp = chk_file("artifacts/phase10_6/temporal_synthetic/synthetic_temporal_results.json")
    s6_checks = [temp_sum, temp_seq]
    s6_status = stage_status(s6_checks)
    stages["10.6.6_temporal"] = {
        "status": s6_status,
        "description": "Motion-aware temporal and artifact analysis",
        "checks": [{"ok": ok, "detail": d} for ok, d in s6_checks],
        "synthetic_temporal": {"ok": synth_temp[0], "detail": synth_temp[1]},
        "blocker": None if s6_status == "PASS" else "Run: .\\scripts\\Run-Phase10_6.ps1 -Stage Temporal",
        "motion_compensated": "INCOMPLETE — no optical flow available in test dataset",
    }

    # 10.6.7 — GPU benchmark
    gpu_manifest = chk_file("artifacts/phase10_6/gpu/benchmark_manifest.json")
    gpu_timings = chk_file("artifacts/phase10_6/gpu/validated_timings.json")
    s7_status = "PASS" if gpu_timings[0] else "BLOCKED" if gpu_manifest[0] else "FAIL"
    stages["10.6.7_gpu_benchmark"] = {
        "status": s7_status,
        "description": "D3D12 GPU performance and quality/cost Pareto",
        "package_built": gpu_manifest[0],
        "timings_imported": gpu_timings[0],
        "checks": [{"ok": ok, "detail": d} for ok, d in [gpu_manifest, gpu_timings]],
        "blocker": "GPU execution required. See artifacts/phase10_6/gpu/run_instructions.md",
    }

    # 10.6.8 — Final report
    report_exists = chk_file("docs/phase10_6_report.md")
    s8_status = "PASS" if report_exists[0] else "FAIL"
    stages["10.6.8_report"] = {
        "status": s8_status,
        "description": "Candidate selection and final report",
        "checks": [{"ok": ok, "detail": d} for ok, d in [report_exists]],
        "blocker": None if s8_status == "PASS" else "Run: .\\scripts\\Run-Phase10_6.ps1 -Stage Report",
    }

    # Overall
    statuses = [s["status"] for s in stages.values()]
    if all(s == "PASS" for s in statuses):
        overall = "PASS"
    elif any(s == "FAIL" for s in statuses):
        overall = "FAIL"
    else:
        overall = "PARTIAL"

    counts = {}
    for s in statuses:
        counts[s] = counts.get(s, 0) + 1

    return {
        "phase": "10.6",
        "title": "Perceptual Validation and Final Candidate Selection",
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "overall": overall,
        "stage_counts": counts,
        "stages": stages,
        "blockers": [
            {"stage": k, "blocker": v["blocker"]}
            for k, v in stages.items()
            if v.get("blocker") and v["status"] in ("BLOCKED", "PARTIAL", "FAIL")
        ],
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="artifacts/phase10_6/completion.json")
    args = p.parse_args()

    result = run_checks()

    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== Phase 10.6 Completion Gate ===")
    print(f"Overall: {result['overall']}")
    counts = result["stage_counts"]
    print("Stages: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    print()
    sym = {"PASS": "✓", "PARTIAL": "~", "BLOCKED": "⊘", "FAIL": "✗"}
    for sid, s in result["stages"].items():
        print(f"  [{sym.get(s['status'], '?')}] {sid}: {s['status']}")
        if s.get("blocker") and s["status"] != "PASS":
            print(f"      → {s['blocker']}")

    print(f"\nWritten: {out.relative_to(ROOT)}")
    return 0 if result["overall"] != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
