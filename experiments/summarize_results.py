"""Collect every outputs/phase2/stage_*/stage.json into results.csv, results.md, cost_model.json and Pareto plots.

Only measured values are tabulated; cost columns are labelled THEORETICAL (quality/cost_model.py)."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from raisr.quality.comparison import pareto_front, scatter      # noqa: E402
from raisr.quality.cost_model import cost_row                   # noqa: E402

OUT = ROOT / "outputs/phase2"


def main() -> int:
    rows, costs = [], {}
    for sj in sorted(OUT.glob("stage_*/stage.json")):
        st = json.loads(sj.read_text())
        ci = json.loads((sj.parent / "eval/confidence_intervals.json").read_text())
        summ = json.loads((sj.parent / "eval/summary.json").read_text())
        for lab, tag in st["label_to_tag"].items():
            rec = next((e for e in st["experiments"] if e["tag"] == tag), None)
            if rec is None:
                continue                       # externally supplied model (V1 conversion): evaluated, no experiment record
            cfg = json.loads((sj.parent / "models" / f"{tag}.config.json").read_text())
            c = ci[lab]
            p, s = c["luma_border_psnr"], c["luma_border_ssim"]
            f = cfg["features"]
            win = f.get("gradient_window", 5)
            cr = cost_row(rec["variant"], cfg["filter"]["size"] if "filter" in cfg else int(rec["spec"]["config"].split("_k")[1][0]),
                          win, hash_count=f["angle_bins"] * f["strength_bins"] * f["coherence_bins"], hash_mode=f.get("hash_mode", "auto"))
            costs[f"{sj.parent.name[6:]}:{tag}"] = cr
            rows.append(dict(stage=sj.parent.name[6:], split=st["eval_split"], tag=tag, variant=rec["variant"],
                             psnr=summ["aggregate"][lab]["luma_border_psnr"], d_psnr=p["mean_diff"], psnr_lo=p["ci_low"],
                             psnr_hi=p["ci_high"], psnr_status=p["status"], d_ssim=s["mean_diff"], ssim_status=s["status"],
                             ssim_lo=s["ci_low"], ssim_hi=s["ci_high"], worst_image_dpsnr=p["worst_regression"],
                             direct_filters=rec["direct_filters"], filters=rec["filters"], max_abs_coef=rec["max_abs_coef"],
                             macs_per_lr_pixel=cr["filter_macs_per_lr_pixel"], halo=cr["required_lr_halo"],
                             table_kib_fp32=cr["coefficient_table_kib_fp32"],
                             block_boundary_err=summ["aggregate"][lab].get("boundary_gradient_error"),
                             periodic_xy=summ["aggregate"][lab].get("periodic_global_total"), phase_bias_spread=summ["aggregate"][lab].get("phase_bias_spread")))
    if not rows:
        print("no stage results found")
        return 1
    with open(OUT / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT / "cost_model.json").write_text(json.dumps(costs, indent=2), encoding="utf-8")
    lines = ["| stage | model | split | dPSNR [95% CI] | status | dSSIM | status | direct filters | max|coef| | MACs/LR px (theor.) | halo |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['stage']} | {r['tag']} | {r['split']} | {r['d_psnr']:+.3f} [{r['psnr_lo']:+.3f}, {r['psnr_hi']:+.3f}] | "
                     f"{r['psnr_status']} | {r['d_ssim']:+.4f} | {r['ssim_status']} | {r['direct_filters']}/{r['filters']} | "
                     f"{r['max_abs_coef']:.2f} | {r['macs_per_lr_pixel']} | {r['halo']} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pareto = pareto_front([dict(r, name=f"{r['stage']}:{r['tag']}") for r in rows if r["split"] == "val"],
                          ["d_psnr"], ["macs_per_lr_pixel"])
    scatter(pareto, "macs_per_lr_pixel", "d_psnr", OUT / "pareto_psnr_vs_macs.png", "filter MACs / LR pixel (theoretical)",
            "dPSNR vs V0 (dB, validation)", "Quality vs filter cost (synthetic data)")
    pareto2 = pareto_front([dict(r, name=f"{r['stage']}:{r['tag']}") for r in rows if r["split"] == "val"],
                           ["d_psnr"], ["table_kib_fp32"])
    scatter(pareto2, "table_kib_fp32", "d_psnr", OUT / "pareto_psnr_vs_table.png", "coefficient table KiB (FP32)",
            "dPSNR vs V0 (dB, validation)", "Quality vs coefficient storage (synthetic data)")
    (OUT / "pareto.json").write_text(json.dumps([{k: v for k, v in p.items() if k in ("name", "pareto", "d_psnr", "macs_per_lr_pixel", "table_kib_fp32")} for p in pareto], indent=2))
    print(f"{len(rows)} experiments -> {OUT / 'results.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
