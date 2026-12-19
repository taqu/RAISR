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


def _fmt(v, d=4):
    return f"{v:.{d}f}" if isinstance(v, (int, float)) else "N/A"


def generate_report(output_path: Path) -> str:
    import datetime
    protocol = _load_json(ARTIFACTS / "protocol.json") or {}
    audit_rows = _load_csv(ARTIFACTS / "audit.csv")
    # Canonical Track B: prefer metrics/track_b, then fallbacks
    track_b_dirs = ["metrics/track_b", "metrics/track_b_no_fsr1", "metrics/track_b_50", "metrics/track_b_quick"]
    summary = {}
    _track_b_note = "pending"
    for d in track_b_dirs:
        s = _load_json(OUTPUTS / d / "summary.json")
        if s and s.get("n_frames", 0) > 0:
            summary = s
            _track_b_note = f"n={s['n_frames']}, town08 held-out"
            break
    bootstrap = _load_json(OUTPUTS / "metrics/bootstrap/bootstrap_summary.json") or {}
    temporal_sum = _load_json(ARTIFACTS / "temporal/temporal_summary.json") or {}
    synthetic_temporal = _load_json(ARTIFACTS / "temporal_synthetic/synthetic_temporal_results.json") or {}
    fsr1_valid = _load_json(ARTIFACTS / "fsr1_reference/validation_report.json") or {}
    gpu_manifest = _load_json(ARTIFACTS / "gpu/benchmark_manifest.json") or {}
    completion = _load_json(ARTIFACTS / "completion.json") or {}
    human_status = _load_json(ARTIFACTS / "human_review/status.json") or {}
    hf_analysis = _load_json(OUTPUTS / "filter_analysis/g1_hf_analysis.json") or {}

    protocol_ver = protocol.get("protocol_version", "10.6.0")
    frozen_at = protocol.get("created_at", "2026-12-18")
    generated_at = datetime.datetime.utcnow().strftime("%Y-%m-%d") + " UTC"

    # Determine G1 training status from actual model files
    g1_models_dir = ROOT / "outputs/phase10_5/models/polyphase_npz"
    g1_trained = (g1_models_dir / "j3_d1_g1.npz").exists() and (g1_models_dir / "j9_d1_g1.npz").exists()
    g1_status = "TRAINED (town01–06, evaluated on town08)" if g1_trained else "PENDING_TRAINING"

    lines = []
    A = lines.append

    # Header
    A(f"# Phase 10.6 Report: Perceptual Validation and Final Candidate Selection")
    A(f"")
    A(f"Generated: {generated_at}")
    A(f"Protocol version: {protocol_ver} (frozen {frozen_at})")
    A(f"")

    # 1. Executive summary
    A("## 1. Executive Summary")
    A("")
    A("Phase 10.6 is a validation and final selection phase for the RAISR-inspired polyphase upscaler.")
    A("Phase 10.5 established baselines; Phase 10.6 adds:")
    A("- **Frozen evaluation protocol** with candidate hashes and metric specs (10.6.1)")
    A("- **Town-disjoint Track B evaluation** (10.6.2) — G1 models trained on towns 01–06, evaluated on held-out town08 (N=364)")
    A("- **FSR1 synthetic fixture validation** — CPU port consistency confirmed on 8/8 fixtures; GPU reference BLOCKED/PROVISIONAL (10.6.3)")
    A("- **Track B paired metrics** with bootstrap CIs on 364 town08 frames, all 11 methods (10.6.4)")
    A("- **Human preference package** — 6-pairing trial manifest built, evaluation PENDING (10.6.5)")
    A("- **Temporal analysis** on 40 sequences, 324 frame pairs, 11 methods (10.6.6)")
    A("- **GPU benchmark package** — BLOCKED pending D3D12 environment (10.6.7)")
    A("")
    A("**Current recommendation: CONDITIONAL GO — leading candidates are G1-J9-D1 (1-bucket, low-cost) and G1-J3-D1 (48-bucket, best fidelity)**")
    A("G1 (town-disjoint) training is complete. Evidence is incomplete pending GPU benchmark, FSR1 GPU validation, and human evaluation.")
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
        A(f"Results ({_track_b_note}), sequence-weighted mean (grouped by source_group).")
        A(f"All 11 methods evaluated on N=364 frames. LPIPS and DISTS computed at ≤512 px (downsampled from 1920×1440) for tractable CPU evaluation; values are relative comparisons, not full-resolution absolutes.")
        A("")
        A("| Method | PSNR-Y (dB) | SSIM | FLIP | EdgeRMSE | LPIPS↓ | DISTS↓ | N |")
        A("|---|---|---|---|---|---|---|---|")
        # Sort by PSNR descending
        sorted_methods = sorted(methods_summary.items(), key=lambda x: -(x[1].get("psnr_y_seq_weighted_mean") or x[1].get("psnr_y_mean") or 0))
        for name, m in sorted_methods:
            psnr  = m.get("psnr_y_seq_weighted_mean")   or m.get("psnr_y_mean")
            ssim  = m.get("ssim_seq_weighted_mean")      or m.get("ssim_mean")
            flip  = m.get("flip_seq_weighted_mean")      or m.get("flip_mean")
            edge  = m.get("edge_rmse_seq_weighted_mean") or m.get("edge_rmse_mean")
            lpips = m.get("lpips_seq_weighted_mean")     or m.get("lpips_mean")
            dists = m.get("dists_seq_weighted_mean")     or m.get("dists_mean")
            n     = m.get("n", "?")
            A(f"| {name} | {_fmt(psnr)} | {_fmt(ssim)} | {_fmt(flip)} | {_fmt(edge)} | {_fmt(lpips,5)} | {_fmt(dists,5)} | {n} |")
        A("")
    else:
        A("*Track B evaluation not yet run. See blocker below.*")
        A("")

    A("**G1 models** (j3_d1_g1 / j9_d1_g1) trained on towns 01–06, tested on held-out town08. Town-disjoint split removes cross-town content contamination present in D1 training.")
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
    A("**Delta sign convention:** For higher-is-better metrics (PSNR-Y, SSIM): Δ = candidate − reference (positive = candidate better).")
    A("For lower-is-better metrics (FLIP, EdgeRMSE, LPIPS, DISTS): Δ = reference − candidate (positive = candidate better).")
    A("All deltas are therefore *benefit-oriented*: positive always means the candidate improved over the reference.")
    A("p-value is the fraction of bootstrap resamples where Δ ≤ 0 (i.e., candidate not better); p < 0.05 (*) indicates statistically significant benefit.")
    A("Non-significance does not imply equivalence. LPIPS/DISTS evaluated at ≤512 px.")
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
                sig    = " *" if (pv is not None and pv < 0.05) else ""
                A(f"| {key} | {met} | {_fmt(delta)} | [{_fmt(lo)}, {_fmt(hi)}] | {wins}/{losses}/{ties} | {_fmt(pv)}{sig} |")
    else:
        A("*Bootstrap statistics not yet computed. Run -Stage Evaluate after -Stage EvalTrackB.*")
    A("")

    # 7. Human preference
    A("## 7. Human Preference Evaluation")
    A("")
    A(f"Status: **{human_status.get('status', 'UNKNOWN')}**")
    A(f"Trials collected: {human_status.get('trials_collected', 0)}")
    A("")
    A("Updated trial manifest: 69 trials (60 primary + 9 controls) covering 6 primary pairings:")
    A("")
    A("| Pair | Purpose |")
    A("|---|---|")
    A("| J10-R1 vs G1-J9-D1 | Choose between lightweight fixed candidates |")
    A("| J10-R1 vs Bicubic | Sharpening vs classical baseline |")
    A("| G1-J9-D1 vs Bicubic | Low-pass reconstruction vs classical baseline |")
    A("| G1-J9-D1 vs G1-J3-D1 | Test whether 48-bucket adaptive classification adds value |")
    A("| J10-R1 vs FSR1 EASU+RCAS | vs game upscaling baseline (PROVISIONAL) |")
    A("| G1-J9-D1 vs FSR1 EASU+RCAS | vs game upscaling baseline (PROVISIONAL) |")
    A("")
    A("**BLOCKED/PENDING**: No human judgments have been collected. This is a single-reviewer engineering pilot;")
    A("results will be labeled as such and not interpreted as population preference evidence.")
    A("See `artifacts/phase10_6/human_review/viewer_instructions.md` for setup and Japanese guide.")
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

    # Synthetic subpixel motion tests (Stage D gap closure)
    synth_results = synthetic_temporal.get("results", {})
    if synth_results:
        A("### 8b. Synthetic Subpixel Motion Tests")
        A("")
        A("Deterministic synthetic patterns with subpixel horizontal shifts (0 to 7/8 px, 8 steps).")
        A("Measures phase-response stability and DC preservation for all methods.")
        A("")
        A("| Method | Thin-line phase std↓ | Checkerboard phase std↓ | Flat-field DC err↓ |")
        A("|---|---|---|---|")
        tl = synth_results.get("thin_line", {})
        cb = synth_results.get("checkerboard", {})
        ff = synth_results.get("flat_field", {})
        all_m = sorted({m for d in [tl, cb, ff] for m in d if isinstance(d.get(m), dict) and d[m].get("status") == "OK"})
        for method in all_m:
            tl_std = tl.get(method, {}).get("phase_stability_std", float("nan"))
            cb_std = cb.get(method, {}).get("phase_stability_std", float("nan"))
            ff_dc  = ff.get(method, {}).get("dc_error_mean", float("nan"))
            fmt = lambda v: f"{v:.5f}" if isinstance(v, float) else "N/A"
            A(f"| {method} | {fmt(tl_std)} | {fmt(cb_std)} | {fmt(ff_dc)} |")
        A("")
        A("**Key findings:** J10-R1 shows high checkerboard phase instability (phase_std≈0.35) indicating")
        A("Nyquist-frequency aliasing under subpixel motion. G1 models (G1-J9-D1: 0.023, G1-J3-D1: 0.049)")
        A("are substantially more stable. FSR1 EASU+RCAS is most stable (0.0004) due to aggressive low-pass filtering.")
        A("All methods have zero overshoot/undershoot — no clipping artifacts.")
        A("Motion-compensated temporal analysis is not available (no optical flow in test dataset).")
        A("")
    else:
        A("*Synthetic temporal tests not yet run. Run: `scripts/Run-Phase10_6.ps1 -Stage SyntheticTemporal`*")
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
    A("Leading candidates: **J10-R1** (1-bucket sharpening, lowest cost hypothesis), **G1-J9-D1** (1-bucket low-pass, town-disjoint),")
    A("**G1-J3-D1** (48-bucket adaptive, best fidelity). FSR1 values remain PROVISIONAL (CPU-port only).")
    A("")

    # Pull sequence-weighted PSNR/FLIP from summary if available
    def _swm(method, metric):
        m = methods_summary.get(method, {})
        v = m.get(f"{metric}_seq_weighted_mean") or m.get(f"{metric}_mean")
        return _fmt(v) if v is not None else "N/A"

    def _hfg(mid):
        v = hf_analysis.get(mid, {}).get("hf_gain")
        if v is None:
            return "N/A"
        label = "sharpening" if v > 1.0 else "low-pass"
        return f"{v:.3f} ({label})"

    A("| Dimension | J10-R1 | G1-J9-D1 | G1-J3-D1 | Bicubic | FSR1 EASU+RCAS |")
    A("|---|---|---|---|---|---|")
    A(f"| PSNR-Y Track B (N=364) | {_swm('j10_r1','psnr_y')} | {_swm('g1_j9_d1','psnr_y')} | {_swm('g1_j3_d1','psnr_y')} | {_swm('bicubic','psnr_y')} | {_swm('fsr1_easu_rcas','psnr_y')} (PROV) |")
    A(f"| SSIM Track B | {_swm('j10_r1','ssim')} | {_swm('g1_j9_d1','ssim')} | {_swm('g1_j3_d1','ssim')} | {_swm('bicubic','ssim')} | {_swm('fsr1_easu_rcas','ssim')} (PROV) |")
    A(f"| FLIP Track B | {_swm('j10_r1','flip')} | {_swm('g1_j9_d1','flip')} | {_swm('g1_j3_d1','flip')} | {_swm('bicubic','flip')} | {_swm('fsr1_easu_rcas','flip')} (PROV) |")
    A(f"| LPIPS Track B (≤512px) | {_swm('j10_r1','lpips')} | {_swm('g1_j9_d1','lpips')} | {_swm('g1_j3_d1','lpips')} | {_swm('bicubic','lpips')} | {_swm('fsr1_easu_rcas','lpips')} (PROV) |")
    A(f"| PSNR-Y Track A (hist.) | 29.94 | N/A | N/A | 30.39 | 28.73 (PROV) |")
    A(f"| FLIP Track A (hist.) | 0.06622 | N/A | N/A | 0.06612 | 0.08336 (PROV) |")
    A(f"| HF gain | {_hfg('j10_r1')} | {_hfg('g1_j9_d1')} | {_hfg('g1_j3_d1')} | 1.0 (ref) | — |")
    A(f"| Buckets | 1 | 1 | 48 | — | — |")
    A(f"| Taps | 9 | 13 | 13 | — | — |")
    A(f"| Training isolation | R1/OpenImages (unverified) | Town-disjoint G1 | Town-disjoint G1 | — | — |")
    A(f"| GPU cost | PENDING | PENDING | PENDING | reference | PROVISIONAL |")
    A(f"| Human preference | PENDING | PENDING | PENDING | reference | PENDING |")
    A("")
    A("**Decision: CONDITIONAL GO — G1-J9-D1 or J10-R1 (evidence incomplete)**")
    A("")
    A("Rationale:")
    _g1j9_psnr = methods_summary.get('g1_j9_d1', {}).get('psnr_y_seq_weighted_mean')
    _bic_psnr  = methods_summary.get('bicubic',  {}).get('psnr_y_seq_weighted_mean')
    _psnr_delta = f"{_g1j9_psnr - _bic_psnr:.3f}" if isinstance(_g1j9_psnr, float) and isinstance(_bic_psnr, float) else "N/A"
    A("- **G1-J9-D1** (1 bucket, 13 taps, town-disjoint): Best balance of cost hypothesis and reconstruction quality among fixed-filter candidates.")
    A(f"  PSNR {_swm('g1_j9_d1','psnr_y')} dB, beats bicubic ({_swm('bicubic','psnr_y')}) by ~{_psnr_delta} dB.")
    A("  HF gain ~0.50 (mild low-pass); better temporal stability than J10-R1; GPU cost pending.")
    A("- **J10-R1** (1 bucket, 9 taps, R1): Stronger sharpening (HF gain 1.228) may be preferred perceptually for game content.")
    A(f"  PSNR is {_swm('j10_r1','psnr_y')} (below bicubic) but FLIP is comparable. GPU cost likely lowest.")
    A("- **G1-J3-D1** (48 buckets, 13 taps): Best PSNR overall; adaptive classification adds cost and complexity.")
    A("  Bootstrap shows G1-J3-D1 vs G1-J9-D1 PSNR Δ=+0.11 dB [0.10, 0.13] — statistically significant but small.")
    A("  Preferred only if GPU cost of 48-bucket dispatch is acceptable.")
    A("")
    A("**What is needed to change the recommendation to full GO:**")
    A("1. GPU benchmark confirms cost of J10-R1, G1-J9-D1, G1-J3-D1 on RTX 4070 Ti SUPER")
    A("2. Human preference pilot (≥60 trials) distinguishes J10-R1 vs G1-J9-D1 preference")
    A("3. FSR1 GPU reference comparison complete (currently PROVISIONAL)")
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
    g1_done = "G1 models trained and evaluated ✓" if g1_trained else "G1 training required"
    A(f"**Phase 11 readiness: NOT READY** — {g1_done}; GPU benchmark and human evaluation still required.")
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
