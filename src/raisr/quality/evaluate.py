"""Phase 2 model comparison: per-image metrics, per-category aggregates, paired bootstrap CIs, phase metrics."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from ..color import luma
from ..datasets.paired import open_dataset
from ..interpolation import upscale
from ..metrics import evaluate_pair
from ..polyphase.analysis import unified_upscale
from ..polyphase.diagnostics import block_boundary_ratio, extended_metrics
from ..polyphase.model import PolyphaseModel, load_any_model
from .phase_metrics import flat_row, phase_report
from .statistics import paired_bootstrap

PSNR_BUDGET, SSIM_BUDGET = -0.20, -0.005
BOOT_METRICS = ("luma_border_psnr", "luma_border_ssim", "rgb_border_psnr", "rgb_border_ssim")


def label_for(path, model) -> str:
    return f"{getattr(model, 'variant', 'V0')}_{Path(path).stem}"


def load_models(paths):
    ms = [(p, load_any_model(p)) for p in paths]
    labels = [label_for(p, m) for p, m in ms]
    if len(set(labels)) != len(labels):
        raise ValueError("model labels are not unique (variant + file stem)")
    return labels, [m for _, m in ms]


def noise_amplification(lr, model, backend, tile_rows, sigma=0.01, seed=0) -> float:
    """std(upscale(lr + n) - upscale(lr)) / sigma on luma, same noise for every model (fixed seed)."""
    rng = np.random.default_rng(seed)
    n = rng.standard_normal(lr.shape[:2] + (1,)) * sigma
    a = unified_upscale(lr, model, backend, tile_rows)[1] if model is not None else luma(upscale(lr, 2, "bilinear"))
    b = (unified_upscale(np.clip(lr + n, 0, 1).astype(np.float32), model, backend, tile_rows)[1] if model is not None
         else luma(upscale(np.clip(lr + n, 0, 1), 2, "bilinear")))
    return float(np.std(b - a) / sigma)


def evaluate_models(dataset_path, model_paths, output_dir, *, split="test", border=8, backend="vectorized",
                    tile_rows=32, max_images=0, baselines=True, bootstrap_iterations=10_000, seed=0,
                    noise=False, categories=True, margins=(PSNR_BUDGET, SSIM_BUDGET), save_images=False) -> dict:
    ds = open_dataset(dataset_path)
    labels, models = load_models(model_paths)
    entries = ds.entries(split)
    if max_images:
        entries = entries[:max_images]
    if not entries:
        raise ValueError(f"no images in split {split!r}")
    methods = ([("bilinear", None), ("bicubic", None)] if baselines else []) + list(zip(labels, models))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, phase_rows = [], []
    for e in entries:
        lr, hr = ds.load_pair(e, 2)
        gt = hr.astype(np.float64)
        gl = luma(gt)
        for label, model in methods:
            t0 = time.perf_counter()
            if model is None:
                up = upscale(lr, 2, label)
                rgb, fl, info = np.clip(up, 0, 1).astype(np.float32), luma(up), dict(feature_evaluations=0)
            else:
                rgb, fl, info = unified_upscale(lr, model, backend, tile_rows)
            dt = time.perf_counter() - t0
            if not np.all(np.isfinite(rgb)):
                raise FloatingPointError(f"non-finite output {label} / {e['image_id']}")
            eff = max(0, min(border, (min(gt.shape[:2]) - 8) // 2))
            res = evaluate_pair(rgb, gt, eff)
            row = dict(image=e["image_id"], category=e["category"], dataset=e["dataset"], method=label, time_s=dt,
                       border=eff, feature_evaluations=info.get("feature_evaluations"),
                       **{f"{k}_{mk}": mv for k, d in res.items() for mk, mv in d.items()})
            fc = np.clip(fl, 0, 1)
            row.update(extended_metrics(fl, gl, eff))
            row["luma_mae"] = float(np.abs(fc - gl).mean())
            row["luma_rmse"] = float(np.sqrt(((fc - gl) ** 2).mean()))
            row["luma_max_abs_err"] = float(np.abs(fc - gl).max())
            row["block_boundary_ratio_phase1"] = block_boundary_ratio(fc)
            rep = phase_report(fl, gl, eff)
            row.update(flat_row("", rep))
            if noise:
                row["noise_amplification"] = noise_amplification(lr, model, backend, tile_rows)
            rows.append(row)
            if save_images:
                from ..image_io import save_image
                (out / "images" / e["image_id"]).mkdir(parents=True, exist_ok=True)
                save_image(out / "images" / e["image_id"] / f"{label}.png", rgb)
    names = [l for l, _ in methods]
    ref = labels[0] if labels else names[0]
    by = {(r["image"], r["method"]): r for r in rows}
    ids = [e["image_id"] for e in entries]
    cats = {e["image_id"]: e["category"] for e in entries}
    num_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]

    def agg(sel):
        d = {}
        for k in num_keys:
            v = np.array([np.nan if r[k] is None else r[k] for r in sel], float)
            v = np.where(np.isposinf(v), 100.0 if "psnr" in k else np.nan, v)
            d[k] = float(np.nanmean(v)) if np.isfinite(v).any() else None
        return d
    aggregate = {m: agg([r for r in rows if r["method"] == m]) for m in names}
    by_cat = {}
    if categories:
        for c in sorted(set(cats.values())):
            by_cat[c] = {m: agg([r for r in rows if r["method"] == m and r["category"] == c]) for m in names}
    ci = {}
    for m in names:
        if m == ref:
            continue
        ci[m] = {}
        for k in BOOT_METRICS:
            cand = [by[(i, m)][k] for i in ids]
            base = [by[(i, ref)][k] for i in ids]
            mg = margins[0] if "psnr" in k else margins[1]
            ci[m][k] = paired_bootstrap(cand, base, iterations=bootstrap_iterations, seed=seed, ids=ids, margin=mg)
        if categories and len(set(cats.values())) > 1:
            ci[m]["by_category"] = {}
            for c in sorted(set(cats.values())):
                sub = [i for i in ids if cats[i] == c]
                ci[m]["by_category"][c] = {k: paired_bootstrap([by[(i, m)][k] for i in sub], [by[(i, ref)][k] for i in sub],
                                                                iterations=bootstrap_iterations, seed=seed, ids=sub,
                                                                margin=margins[0] if "psnr" in k else margins[1])
                                           for k in ("luma_border_psnr", "luma_border_ssim")}
    meta = dict(dataset=str(dataset_path), dataset_fingerprint=ds.fingerprint, split=split, images=len(ids),
                border=border, backend=backend, reference=ref, bootstrap_iterations=bootstrap_iterations, seed=seed,
                budget=dict(psnr_db=margins[0], ssim=margins[1], note="provisional engineering targets, not standards"),
                models=dict(zip(labels, map(str, model_paths))),
                small_dataset_warning=("fewer than 10 images: statistical uncertainty remains high" if len(ids) < 10 else None))
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    pk = [k for k in rows[0] if "phase" in k or "periodic" in k or "boundary" in k]
    with open(out / "phase_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["image", "category", "method"] + pk)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k) for k in ["image", "category", "method"] + pk})
    result = dict(meta=meta, aggregate=aggregate, by_category=by_cat, confidence_intervals=ci, rows=rows)
    (out / "confidence_intervals.json").write_text(json.dumps(ci, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(dict(meta=meta, aggregate=aggregate, by_category=by_cat), indent=2),
                                      encoding="utf-8")
    (out / "report.md").write_text(report_md(result), encoding="utf-8")
    return result


def report_md(r: dict) -> str:
    m = r["meta"]
    L = [f"# Model comparison", "", f"- dataset `{m['dataset']}` split `{m['split']}`, {m['images']} images, border {m['border']} px",
         f"- reference `{m['reference']}`; paired image-level bootstrap {m['bootstrap_iterations']} iterations, 95 % CI, seed {m['seed']}",
         f"- budget (provisional): luma PSNR >= {m['budget']['psnr_db']:+.2f} dB, luma SSIM >= {m['budget']['ssim']:+.3f}"]
    if m["small_dataset_warning"]:
        L.append(f"- **{m['small_dataset_warning']}**")
    L += ["", "| method | luma PSNR | luma SSIM | RGB PSNR | edge RMSE | flat RMSE | periodic (windowed) | boundary err | time [s] |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, a in r["aggregate"].items():
        f = lambda key, nd=3: "-" if a.get(key) is None else f"{a[key]:.{nd}f}"
        L.append(f"| {k} | {f('luma_border_psnr')} | {f('luma_border_ssim', 4)} | {f('rgb_border_psnr')} | {f('edge_rmse', 4)} | "
                 f"{f('flat_rmse', 4)} | {f('periodic_windowed_total', 5)} | {f('boundary_gradient_error', 5)} | {f('time_s')} |")
    L += ["", "## Paired differences vs reference", "", "| method | metric | mean diff | 95 % CI | worst image | regress freq | status |",
          "|---|---|---|---|---|---|---|"]
    for k, d in r["confidence_intervals"].items():
        for mk in BOOT_METRICS:
            x = d[mk]
            L.append(f"| {k} | {mk} | {x['mean_diff']:+.4f} | [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}] | "
                     f"{x['worst_regression']:+.3f} ({x['worst_image']}) | {x['regression_frequency']:.2f} | {x.get('status', '')} |")
    return "\n".join(L) + "\n"
