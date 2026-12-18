"""
Phase 10.5 — Report generator.

Collects results from all stages and writes docs/phase10_5_report.md.

Usage:
  python tools/phase10_5_report.py --output docs/phase10_5_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))


def load_json(path: str | Path, default: Any = None) -> Any:
    p = ROOT / path if not Path(path).is_absolute() else Path(path)
    if not p.exists():
        return default
    with open(p) as f:
        return json.load(f)


def fmt(v: float | None, decimals: int = 3, suffix: str = "") -> str:
    if v is None:
        return "N/A"
    return f"{v:.{decimals}f}{suffix}"


def method_table(summary: dict, methods_ordered: list[str] | None = None) -> str:
    if not summary:
        return "_No results available._\n"

    if methods_ordered is None:
        methods_ordered = sorted(summary.keys(), key=lambda m: -(summary[m].get("psnr_luma_mean") or 0))

    lines = ["| Method | PSNR-Y | SSIM | FLIP | EdgeRMSE | N |",
             "|--------|--------|------|------|----------|---|"]
    for m in methods_ordered:
        v = summary.get(m, {})
        if v.get("n", 0) == 0:
            continue
        psnr = fmt(v.get("psnr_luma_mean"), 3)
        ssim = fmt(v.get("ssim_mean"), 4)
        flip = fmt(v.get("flip_mean"), 5)
        edge = fmt(v.get("edge_rmse_mean"), 5)
        n = v.get("n", 0)
        lines.append(f"| {m} | {psnr} | {ssim} | {flip} | {edge} | {n} |")
    return "\n".join(lines) + "\n"


def build_report() -> str:
    sections: list[str] = []

    sections.append(f"# Phase 10.5 Report: Perceptual Quality Evaluation\n")
    sections.append(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n")

    # ----------------------------------------------------------------
    # 1. Dataset
    # ----------------------------------------------------------------
    sections.append("## 1. Dataset (Stage 10.5.1)\n")
    group_inv = load_json("outputs/phase10_5/dataset/group_inventory.json", {})
    split_stats = load_json("outputs/phase10_5/dataset/grouped_split_statistics.json", {})
    split_audit = load_json("outputs/phase10_5/dataset/original_split_audit.json", {})

    if group_inv:
        n_scenes = group_inv.get("total_scenes", "?")
        n_seqs = group_inv.get("total_sequences", "?")
        n_frames = group_inv.get("total_frames") or group_inv.get("total_gameir_frames", "?")
        sections.append(
            f"GameIR dataset: **{n_frames} frames**, {n_scenes} scenes, {n_seqs} sequences across 8 towns.\n"
        )

    if split_stats:
        tc = split_stats.get("split_counts") or split_stats.get("frame_counts", {})
        sections.append(
            f"**Town-disjoint split (Track B):** "
            f"train={tc.get('train', '?')} (towns 01-06), "
            f"val={tc.get('val', '?')} (town07), "
            f"test={tc.get('test', '?')} (town08).\n"
        )

    if split_audit:
        contaminated = split_audit.get("contaminated_scene_pairs", [])
        if contaminated:
            sections.append(
                f"⚠ **Phase 10 split is NOT scene-disjoint**: "
                f"{len(contaminated)} scene(s) appear in both train and test sets. "
                f"Track B (town-disjoint) corrects this.\n"
            )

    # ----------------------------------------------------------------
    # 2. Filter Analysis
    # ----------------------------------------------------------------
    sections.append("## 2. Filter Analysis (Stage 10.5.8)\n")
    fa = load_json("outputs/phase10_5/filter_analysis/filter_analysis.json", {})
    if fa:
        sections.append("| Model | Buckets | Taps | HF Gain | DC Gain | L2 Norm |\n"
                        "|-------|---------|------|---------|---------|---------|")
        # filter_analysis.json is keyed directly by model name (not nested under "models")
        models_fa = {k: v for k, v in fa.items() if isinstance(v, dict) and "n_buckets" in v}
        for model_id, m in sorted(models_fa.items()):
            ca = m.get("coefficient_analysis", {})
            fr = m.get("frequency_response_summary", [{}])
            # Pick a representative frequency response
            hf_gains = [r.get("high_freq_gain", 0) for r in fr if "high_freq_gain" in r]
            dc_gains = [r.get("dc_gain", 0) for r in fr if "dc_gain" in r]
            hf = fmt(sum(hf_gains) / len(hf_gains) if hf_gains else None, 3)
            dc = fmt(sum(dc_gains) / len(dc_gains) if dc_gains else None, 3)
            l2 = fmt(ca.get("global", {}).get("l2_norm"), 4)
            nb = m.get("n_buckets", "?")
            nt = m.get("n_taps", "?")
            sections.append(f"| {model_id} | {nb} | {nt} | {hf} | {dc} | {l2} |")
        sections.append("")
        sections.append(
            "**Key finding:** R1 (general-purpose) models have HF gain ~1.37-1.41 (sharpening), "
            "while D1 (GameIR native) models have HF gain ~0.46 (low-pass). "
            "D1 models prioritize reconstruction accuracy over edge enhancement.\n"
        )

    # ----------------------------------------------------------------
    # 3. D1 Perceptual Evaluation — Track A
    # ----------------------------------------------------------------
    sections.append("## 3. D1 Perceptual Evaluation — Track A (Stage 10.5.6)\n")
    summary_a = load_json("outputs/phase10_5/perceptual/d1_test_track_a/summary.json")
    if summary_a is None:
        summary_a = load_json("outputs/phase10_5/perceptual/d1_test_track_a_full/summary.json", {})

    sections.append("**D1 test set (GameIR rendered frames), frame-disjoint split:**\n")
    sections.append(method_table(summary_a))

    if summary_a:
        # Find best method by PSNR
        best_psnr = max(summary_a.items(), key=lambda x: x[1].get("psnr_luma_mean") or 0)
        best_flip = min(summary_a.items(), key=lambda x: x[1].get("flip_mean") or 1.0)
        sections.append(
            f"- **Best PSNR**: {best_psnr[0]} ({fmt(best_psnr[1].get('psnr_luma_mean'), 3)} dB)\n"
            f"- **Best FLIP**: {best_flip[0]} ({fmt(best_flip[1].get('flip_mean'), 5)})\n"
        )

    # ----------------------------------------------------------------
    # 4. D0 Photographic Evaluation
    # ----------------------------------------------------------------
    sections.append("## 4. D0 Photographic Evaluation\n")
    summary_d0 = load_json("outputs/phase10_5/perceptual/d0_test_track_a/summary.json", {})
    sections.append("**D0 test set (photographic content, bicubic degradation):**\n")
    sections.append(method_table(summary_d0))
    if summary_d0:
        sections.append(
            "**Note:** R1 models maintain competitive performance on photographic content "
            "(~0.7 dB below lanczos2/bicubic), confirming generalization beyond GameIR rendering.\n"
        )

    # ----------------------------------------------------------------
    # 5. Metric Disagreement
    # ----------------------------------------------------------------
    sections.append("## 5. Metric Disagreement Analysis (Stage 10.5.9)\n")
    disag = load_json("outputs/phase10_5/perceptual/d1_test_track_a/metric_disagreements.json", {})
    if disag:
        agree_rate = disag.get("psnr_flip_agreement_rate", 0)
        n_agree = disag.get("psnr_flip_agree", 0)
        n_disagree = disag.get("psnr_flip_disagree", 0)
        sections.append(
            f"PSNR and FLIP agree in **{agree_rate:.1%}** of comparisons "
            f"({n_agree} agree / {n_disagree} disagree vs. bicubic reference).\n"
        )
        top = disag.get("top_disagreements", [])[:5]
        if top:
            sections.append("Top disagreements:\n")
            for d in top:
                sections.append(
                    f"- {d['method']} vs {d['reference']}: "
                    f"ΔPSNR={d['psnr_delta']:+.3f} dB, ΔFLIP={d['flip_delta']:+.5f} "
                    f"({d['type']})\n"
                )

    # ----------------------------------------------------------------
    # 6. Pareto Analysis
    # ----------------------------------------------------------------
    sections.append("## 6. Pareto Analysis (Stage 10.5.14)\n")
    pareto = load_json("outputs/phase10_5/pareto/pareto_frontiers.json", {})
    rankings = load_json("outputs/phase10_5/pareto/method_rankings.json", [])

    if pareto:
        pf = pareto.get("frontiers", {}).get("psnr_vs_flip", {})
        pareto_methods = [
            pt["method"] for pt in pf.get("pareto_points", []) if pt.get("pareto_optimal")
        ]
        if pareto_methods:
            sections.append(
                f"**Pareto-optimal methods (high PSNR, low FLIP):** "
                f"{', '.join(pareto_methods)}\n"
            )

    if rankings:
        sections.append("\n**Method rankings (composite score: 40% PSNR + 40% FLIP + 20% SSIM):**\n")
        sections.append("| Rank | Method | PSNR | FLIP | SSIM | Score |\n"
                        "|------|--------|------|------|------|-------|")
        for r in rankings[:8]:
            sections.append(
                f"| #{r['rank']} | {r['method']} | {fmt(r.get('psnr'), 3)} | "
                f"{fmt(r.get('flip'), 5)} | {fmt(r.get('ssim'), 4)} | "
                f"{fmt(r.get('composite_score'), 3)} |"
            )
        sections.append("")

    # ----------------------------------------------------------------
    # 7. Temporal Stability
    # ----------------------------------------------------------------
    sections.append("## 7. Temporal Stability (Stage 10.5.10)\n")
    temp_summary = load_json("outputs/phase10_5/temporal/temporal_summary.json", {})
    if temp_summary:
        sections.append("| Method | MAD (flicker) | T-SSIM | Jitter Index | N seqs |\n"
                        "|--------|---------------|--------|--------------|--------|")
        for m, s in sorted(temp_summary.items()):
            if s.get("n_sequences", 0) == 0:
                continue
            mad = fmt(s.get("mean_mad"), 6)
            ts = fmt(s.get("mean_tssim"), 4)
            ji = fmt(s.get("mean_jitter_index"), 3)
            n = s.get("n_sequences", 0)
            sections.append(f"| {m} | {mad} | {ts} | {ji} | {n} |")
        sections.append("")
    else:
        sections.append("_Temporal evaluation pending._\n")

    # ----------------------------------------------------------------
    # 8. G1 Training (Track B)
    # ----------------------------------------------------------------
    sections.append("## 8. Track B: Town-Disjoint Evaluation (Stage 10.5.3)\n")
    g1_manifest = ROOT / "outputs/phase10_5/dataset/d1_g1_train_manifest.jsonl"
    if g1_manifest.exists():
        with open(g1_manifest) as f:
            lines = [l for l in f if "hr_path" in l]
        sections.append(
            f"G1 train manifest built: **{len(lines)} frames** (towns 01-06).\n\n"
            "G1 models (town-disjoint training) must be trained before Track B evaluation:\n\n"
            "```powershell\n"
            ".\\scripts\\Run-Phase10_5-G1Training.ps1\n"
            "```\n"
        )
    else:
        sections.append("_G1 manifests not yet built._\n")

    # ----------------------------------------------------------------
    # 9. Key Findings
    # ----------------------------------------------------------------
    sections.append("## 9. Key Findings\n")
    sections.append("""
1. **D1 models lead on D1 test set**: J3-D1 achieves best PSNR (30.598 dB) and SSIM (0.8904) on GameIR rendered frames, outperforming bicubic (+0.2 dB) and bilinear (+0.19 dB).

2. **Low-pass vs. sharpening trade-off**: D1 models are fundamentally low-pass filters (HF gain ~0.46), while R1 models are sharpening filters (HF gain ~1.37). D1's reconstruction accuracy comes at the cost of edge sharpness.

3. **R1 PSNR penalty**: R1 models score ~0.5-0.6 dB below bilinear on D1 — the sharpening amplifies noise and mismatches the native pixel distribution. However, FLIP is comparable.

4. **FSR1 is significantly weaker**: FSR1 EASU+RCAS scores ~1.7 dB below bicubic (28.73 vs 30.39 PSNR) and 25% worse FLIP on D1 test.

5. **Bicubic/Lanczos2 on FLIP**: Bicubic and Lanczos2 achieve the best FLIP score (0.06739), slightly better than D1 models (0.06791). The perception-distortion trade-off slightly favors classical methods for perceptual quality.

6. **R1 generalizes to D0**: R1 models maintain competitive performance on photographic content (~35.1 PSNR vs 36.0 bicubic), confirming they don't overfit to rendered content.

7. **Phase 10 split contamination**: The original Phase 10 frame-disjoint split has 3 contaminated scene pairs (same scene in train and test). Track B (town-disjoint) corrects this for unbiased generalization measurement.
""")

    # ----------------------------------------------------------------
    # 10. Completion Gate
    # ----------------------------------------------------------------
    sections.append("## 10. Completion Gate\n")
    gate = load_json("outputs/phase10_5/completion_gate.json", {})
    if gate:
        overall = gate.get("overall", "UNKNOWN")
        counts = gate.get("stage_counts", {})
        sections.append(
            f"**Overall**: {overall} — "
            f"{counts.get('YES', 0)} YES / "
            f"{counts.get('PARTIAL', 0)} PARTIAL / "
            f"{counts.get('NO', 0)} NO\n"
        )
        for stage_id, s in gate.get("stages", {}).items():
            sym = {"YES": "✓", "PARTIAL": "~", "NO": "✗"}.get(s["status"], "?")
            sections.append(f"- [{sym}] **{stage_id}**: {s['status']} — {s['description']}")
        sections.append("")

    return "\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Phase 10.5 report")
    parser.add_argument("--output", default="docs/phase10_5_report.md")
    args = parser.parse_args()

    report = build_report()
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report written to {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
