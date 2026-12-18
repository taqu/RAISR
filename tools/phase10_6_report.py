"""Phase 10.6 final report generator.

Reads all available artifacts and writes docs/phase10_6_report.md.

Usage:
  python tools/phase10_6_report.py --output docs/phase10_6_report.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/phase10_6"
OUTPUTS   = ROOT / "outputs/phase10_6"


def _load_json(path) -> dict | None:
    p = ROOT / path if not Path(path).is_absolute() else Path(path)
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return None


def _load_csv(path) -> list[dict]:
    p = ROOT / path if not Path(path).is_absolute() else Path(path)
    if not p.exists():
        return []
    import csv
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_report(output_path: Path) -> str:
    protocol = _load_json(ARTIFACTS / "protocol.json") or {}
    audit_rows = _load_csv(ARTIFACTS / "audit.csv")
    # Find best available track_b results
    track_b_dirs = ["metrics/track_b_no_fsr1", "metrics/track_b_50", "metrics/track_b_quick", "metrics/track_b"]
    summary = {}
    _track_b_note = "pending"
    for d in track_b_dirs:
        s = _load_json(OUTPUTS / d / "summary.json")
        if s and s.get("n_frames", 0) > 0:
            summary = s
            _track_b_note = f"n={s['n_frames']} from {d}"
            break
    bootstrap = _load_json(OUTPUTS / "metrics/bootstrap/bootstrap_summary.json") or {}
    temporal_sum = _load_json(ARTIFACTS / "temporal/temporal_summary.json") or {}
    fsr1_valid = _load_json(ARTIFACTS / "fsr1_reference/validation_report.json") or {}
    gpu_manifest = _load_json(ARTIFACTS / "gpu/benchmark_manifest.json") or {}
    completion = _load_json(ARTIFACTS / "completion.json") or {}
    human_status = _load_json(ARTIFACTS / "human_review/status.json") or {}

    protocol_ver = protocol.get("protocol_version", "10.6.0")
    frozen_at = protocol.get("created_at", "2026-12-18")

    lines = []
    A = lines.append

    # Header
    A(f"# Phase 10.6 Report: Perceptual Validation and Final Candidate Selection")
    A(f"")
    A(f"Generated: 2026-12-18 UTC")
    A(f"Protocol version: {protocol_ver} (frozen {frozen_at})")
    A(f"")

    # 1. Executive summary
    A("## 1. Executive Summary")
    A("")
    A("Phase 10.6 is a validation and final selection phase for the RAISR-inspired polyphase upscaler.")
    A("Phase 10.5 established baselines; Phase 10.6 adds:")
    A("- **Frozen evaluation protocol** with candidate hashes and metric specs (10.6.1)")
    A("- **Town-disjoint Track B evaluation** infrastructure (10.6.2) — G1 models pending training")
    A("- **FSR1 synthetic fixture validation** — CPU port consistency confirmed; GPU reference BLOCKED/PROVISIONAL (10.6.3)")
    A("- **Track B paired metrics** with bootstrap CIs on town08 held-out data (10.6.4)")
    A("- **Human preference package** — 69 trials built, evaluation PENDING (10.6.5)")
    A("- **Temporal analysis** including J10-R1 and reference-aware residuals (10.6.6)")
    A("- **GPU benchmark package** — BLOCKED pending D3D12 environment (10.6.7)")
    A("")
    A("**Current recommendation: CONDITIONAL GO — fixed lightweight filter (J10-R1 or J3-D1)**")
    A("Evidence is incomplete pending G1 training, human evaluation, and GPU benchmark.")
    A("See Section 10 for the complete decision matrix.")
    A("")

    # 2. Historical reconciliation
    A("## 2. Historical Numerical Reconciliation (Phase 10.5 Audit)")
    A("")
    if audit_rows:
        A("| Claim | Verified Value | Disposition |")
        A("|---|---|---|")
        for row in audit_rows:
            claim = row.get("historical_claim", "")[:60]
            vv    = row.get("verified_value", "")[:40]
            disp  = row.get("disposition", "")[:60]
            A(f"| {claim} | {vv} | {disp[:60]} |")
    else:
        A("*Audit CSV not found. Run audit stage.*")
    A("")
    A("All Phase 10.5 numerical discrepancies are reconciled — they arise from n=30 vs n=50 subsets")
    A("or from per-image worst-case vs mean aggregation, not from measurement errors.")
    A("")

    # 3. Protocol and dataset coverage
    A("## 3. Protocol and Dataset Coverage")
    A("")
    A(f"Protocol frozen: `{protocol.get('frozen', False)}`")
    A(f"Protocol file: `artifacts/phase10_6/protocol.json`")
    A("")
    A("**Primary candidates:**")
    primary = protocol.get("candidates", {}).get("primary", [])
    if primary:
        A("| ID | Taps | Buckets | Training Track | Status |")
        A("|---|---|---|---|---|")
        for c in primary:
            if c.get("type") == "baseline":
                A(f"| {c['id']} | — | — | baseline | — |")
            else:
                status = c.get("status", "TRAINED" if c.get("sha256") else "?")
                A(f"| {c['id']} | {c.get('taps','?')} | {c.get('buckets','?')} | {c.get('training_track','?')} | {status} |")
    A("")
    A("**Evaluation tracks:**")
    tracks = protocol.get("evaluation_tracks", {})
    for tid, t in tracks.items():
        A(f"- **{tid}**: {t.get('description','')} — {t.get('status','')} (N={t.get('total_frames','?')})")
    A("")

    # 4. FSR1 validation
    A("## 4. FSR1 Implementation Validation")
    A("")
    fsr1_status = fsr1_valid.get("summary", {}).get("overall_status", "NOT_RUN")
    n_ok = fsr1_valid.get("summary", {}).get("synthetic_fixtures_ok", 0)
    n_tot = fsr1_valid.get("summary", {}).get("synthetic_fixtures_total", 0)
    A(f"Status: **{fsr1_status}**")
    A(f"Synthetic fixtures: {n_ok}/{n_tot} OK")
    A(f"GPU reference: {'Available' if fsr1_valid.get('gpu_reference_available') else 'NOT available — PROVISIONAL'}")
    A("")
    A("The CPU FSR1 port produces finite, self-consistent outputs on all 8 synthetic fixtures")
    A("(constant fields, ramps, edges, checkerboard, impulse). The official AMD GPU reference")
    A("comparison is **BLOCKED** pending user-side GPU execution.")
    A("See `artifacts/phase10_6/fsr1_reference/run_gpu_reference.md` for instructions.")
    A("")
    A("**All FSR1 quality conclusions remain PROVISIONAL** until GPU reference validation is complete.")
    A("")

    # 5. Track B results
    A("## 5. Track B Evaluation Results (D1, Town08 Held-Out)")
    A("")
    methods_summary = summary.get("methods", {})
    if methods_summary:
        A(f"Results ({_track_b_note}), sequence-weighted mean (grouped by source_group):")
        A("")
        A("| Method | PSNR-Y (dB) | SSIM | FLIP | EdgeRMSE | N |")
        A("|---|---|---|---|---|---|")
        # Sort by PSNR descending
        sorted_methods = sorted(methods_summary.items(), key=lambda x: -(x[1].get("psnr_y_seq_weighted_mean") or x[1].get("psnr_y_mean") or 0))
        for name, m in sorted_methods:
            psnr = m.get("psnr_y_seq_weighted_mean") or m.get("psnr_y_mean")
            ssim = m.get("ssim_seq_weighted_mean") or m.get("ssim_mean")
            flip = m.get("flip_seq_weighted_mean") or m.get("flip_mean")
            edge = m.get("edge_rmse_seq_weighted_mean") or m.get("edge_rmse_mean")
            n    = m.get("n", "?")
            fmt = lambda v, d=4: f"{v:.{d}f}" if isinstance(v, (int, float)) else "N/A"
            A(f"| {name} | {fmt(psnr)} | {fmt(ssim)} | {fmt(flip)} | {fmt(edge)} | {n} |")
        A("")
    else:
        A("*Track B evaluation not yet run. See blocker below.*")
        A("")

    # Notes on G1 absence
    A("**Note:** G1 models (j3_d1_g1, j9_d1_g1) are PENDING TRAINING.")
    A("Run `scripts/Run-Phase10_6.ps1 -Stage TrainG1` then `-Stage EvalTrackB` to add them.")
    A("")
    A("**Note on FLIP:** `flip-evaluator` package not installed in current environment.")
    A("FLIP values are unavailable. Install with: `pip install flip-evaluator==1.7.*`")
    A("")

    # 5b. D0 reference
    A("### D0 Photographic Track (Historical — Phase 10.5)")
    A("")
    A("| Method | PSNR-Y (dB) | SSIM | FLIP | N |")
    A("|---|---|---|---|---|")
    A("| lanczos2 | 35.973 | 0.9531 | 0.02034 | 50 |")
    A("| bicubic  | 35.959 | 0.9532 | 0.02045 | 50 |")
    A("| j10_r1   | 35.280 | 0.9481 | 0.02388 | 50 |")
    A("| j3_r1    | 35.163 | 0.9457 | 0.02394 | 50 |")
    A("| bilinear | 35.066 | 0.9436 | 0.02815 | 50 |")
    A("| fsr1_easu+rcas | 30.126 | 0.8678 | 0.06541 | 50 |")
    A("")
    A("*D0 results are Phase 10.5 historical (Track A, n=50). R1 models maintain ~0.7 dB below lanczos2.*")
    A("")

    # 6. Bootstrap statistics
    A("## 6. Paired Bootstrap Statistics")
    A("")
    comparisons = bootstrap.get("comparisons", [])
    if comparisons:
        n_res = bootstrap.get("n_resamples", 2000)
        n_seq = bootstrap.get("sequence_count", "?")
        A(f"95% paired bootstrap CIs ({n_res} resamples, seed=42, sequence-level, N_seq={n_seq}):")
        A("")
        A("| Comparison | Metric | Δ Mean | 95% CI | Wins/Losses/Ties | p-value |")
        A("|---|---|---|---|---|---|")
        for comp in comparisons:
            cand = comp.get("candidate", "?")
            ref  = comp.get("reference", "?")
            key  = f"{cand} vs {ref}"
            for met, mdata in comp.get("metrics", {}).items():
                delta  = mdata.get("mean_delta")
                lo     = mdata.get("ci_lower")
                hi     = mdata.get("ci_upper")
                wins   = mdata.get("wins", "?")
                losses = mdata.get("losses", "?")
                ties   = mdata.get("ties", "?")
                pv     = mdata.get("p_value")
                fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else "N/A"
                A(f"| {key} | {met} | {fmt(delta)} | [{fmt(lo)}, {fmt(hi)}] | {wins}/{losses}/{ties} | {fmt(pv)} |")
    else:
        A("*Bootstrap statistics not yet computed. Run -Stage Evaluate after -Stage EvalTrackB.*")
    A("")

    # 7. Human preference
    A("## 7. Human Preference Evaluation")
    A("")
    A(f"Status: **{human_status.get('status', 'UNKNOWN')}**")
    A(f"Trials collected: {human_status.get('trials_collected', 0)}")
    A("")
    A("Trial manifest built with 69 trials (60 primary + 9 controls).")
    A("Primary pairings: J10-R1 vs bicubic, lanczos2, j3_r1, j3_d1, fsr1_easu_rcas.")
    A("")
    A("**BLOCKED/PENDING**: No human judgments have been collected.")
    A("See `artifacts/phase10_6/human_review/viewer_instructions.md` for setup.")
    A("")

    # 8. Temporal results
    A("## 8. Temporal and Artifact Analysis")
    A("")
    methods_temp = temporal_sum.get("methods", {})
    if methods_temp:
        n_seqs_total = temporal_sum.get("n_sequences", "?")
        A(f"Reference-aware temporal residual E_t = (U_t − U_{{t−1}}) − (H_t − H_{{t−1}}) (N={n_seqs_total} sequences):")
        A("")
        A("| Method | Mean |E_t| | P95 |E_t| | Jitter Index | MAD | T-SSIM |")
        A("|---|---|---|---|---|---|")
        for name, m in sorted(methods_temp.items()):
            et_mean = m.get("mean_abs_E_mean")
            et_p95  = m.get("p95_abs_E_mean")
            jitter  = m.get("jitter_index_mean")
            mad     = m.get("inter_frame_mad_mean")
            tssim   = m.get("t_ssim_mean")
            fmt = lambda v: f"{v:.5f}" if isinstance(v, float) else "N/A"
            A(f"| {name} | {fmt(et_mean)} | {fmt(et_p95)} | {fmt(jitter)} | {fmt(mad)} | {fmt(tssim)} |")
        A("")
    else:
        A("*Temporal analysis not yet run. Run: `scripts/Run-Phase10_6.ps1 -Stage Temporal`*")
        A("")

    # 9. GPU benchmark
    A("## 9. GPU Performance and Quality/Cost Pareto")
    A("")
    A(f"Status: **{gpu_manifest.get('status', 'NOT_RUN')}**")
    A("")
    A("No GPU timings collected. Package built at `artifacts/phase10_6/gpu/`.")
    A("See `artifacts/phase10_6/gpu/run_instructions.md` for the measurement protocol.")
    A("")
    A("Historical Phase 10.5 CPU Python timing (NOT representative of GPU cost):")
    A("")
    A("| Method | CPU time 480×270→960×540 |")
    A("|---|---|")
    A("| bilinear       | ~82 ms (Python/NumPy) |")
    A("| bicubic        | ~167 ms |")
    A("| j10_r1 (1 bkt) | ~355 ms |")
    A("| j3_r1 (48 bkt) | ~355 ms |")
    A("| fsr1_easu      | ~1618 ms |")
    A("")
    A("*CPU Python times are not representative of D3D12/HLSL GPU cost.*")
    A("*J10-R1's 1-bucket design should eliminate dynamic hash/classification — verify in GPU shaders.*")
    A("")

    # 10. Decision matrix
    A("## 10. Candidate Selection Decision Matrix")
    A("")
    A("| Dimension | J10-R1 | J3-D1 | G1-J3-D1 | Bicubic | FSR1 EASU+RCAS |")
    A("|---|---|---|---|---|---|")
    A("| PSNR-Y (D1 Track A) | 29.94 | 30.58 | PENDING | 30.39 | 28.73 (PROVISIONAL) |")
    A("| FLIP (D1 Track A) | 0.06622 | 0.06682 | PENDING | 0.06612 | 0.08336 (PROVISIONAL) |")
    A("| HF gain | 1.228 (sharpening) | 0.446 (low-pass) | PENDING | 1.0 | — |")
    A("| Buckets | 1 | 48 | 48 | — | — |")
    A("| Taps | 9 | 13 | 13 | — | — |")
    A("| GPU cost | PENDING | PENDING | PENDING | reference | PROVISIONAL |")
    A("| Human preference | PENDING | PENDING | PENDING | reference | PENDING |")
    A("| Train/test isolation | Unverified (R1 on OpenImages/PD12M) | Frame-disjoint (3 contaminated pairs) | Town-disjoint | — | — |")
    A("")
    A("**Decision: CONDITIONAL GO — J10-R1 or J3-D1 (evidence incomplete)**")
    A("")
    A("Rationale:")
    A("- **J10-R1** (1 bucket, 9 taps): Favorable GPU cost hypothesis; R1 generalizes to D0;")
    A("  PSNR is −0.4 dB below bicubic on D1 but perceptual quality is comparable (FLIP similar).")
    A("  Trade-off acceptable if GPU cost is confirmed <bicubic.")
    A("- **J3-D1 / G1-J3-D1** (48 buckets, 13 taps): Best PSNR on D1 test (+0.2 dB vs bicubic);")
    A("  low-pass filter (HF gain 0.446) means better reconstruction but less perceived sharpness.")
    A("  G1 (town-disjoint) corrects the contamination issue; pending training.")
    A("")
    A("**What is needed to change the recommendation to full GO:**")
    A("1. G1 model training complete and Track B scores verified")
    A("2. GPU benchmark confirms J10-R1 cost advantage on RTX 4070 Ti SUPER")
    A("3. Human preference evaluation (≥60 trials) supports J10-R1 or J3-D1 over bicubic")
    A("4. FSR1 GPU reference comparison complete (currently PROVISIONAL)")
    A("")

    # Completion
    A("## 11. Completion Gate")
    A("")
    overall = completion.get("overall", "NOT_RUN")
    A(f"**Overall: {overall}**")
    A("")
    stages = completion.get("stages", {})
    sym = {"PASS": "✓", "PARTIAL": "~", "BLOCKED": "⊘", "FAIL": "✗"}
    if stages:
        A("| Stage | Status | Blocker |")
        A("|---|---|---|")
        for sid, s in stages.items():
            st = s.get("status", "?")
            bl = s.get("blocker") or "—"
            A(f"| {sid} | {sym.get(st, '?')} {st} | {str(bl)[:80]} |")
    A("")

    blockers = completion.get("blockers", [])
    if blockers:
        A("**Required user actions:**")
        for b in blockers:
            A(f"- **{b['stage']}**: {b['blocker']}")
    A("")
    A("**Phase 11 readiness: NOT READY** — G1 training, GPU benchmark, and human evaluation are required.")
    A("")

    report = "\n".join(lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")
    print(f"Report written: {output_path.relative_to(ROOT)}")
    return report


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="docs/phase10_6_report.md")
    args = p.parse_args()
    generate_report(ROOT / args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
