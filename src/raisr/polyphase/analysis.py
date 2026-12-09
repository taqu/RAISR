"""Support analysis, conversion validation, model comparison and inspection for polyphase models."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from ..color import luma
from ..dataset import load_manifest, load_pair, select_entries
from ..image_io import normalize_for_display, save_image
from ..interpolation import upscale
from ..metrics import evaluate_pair
from ..model import RaisrModel
from .conversion import convert_model
from .coordinates import deinterleave_phases, interleave_phases
from .diagnostics import (FeatureCounter, block_boundary_ratio, extended_metrics, macs_per_frame,
                          phase_metrics, peak_process_memory_bytes)
from .inference import PolyphaseOptions, filter_polyphase, upscale_luma as u1, upscale_rgb as poly_upscale_rgb
from .model import PolyphaseModel, load_any_model
from .solver import SOLVER_NAMES, SOURCE_NAMES


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _clean(v):
    return None if isinstance(v, float) and not np.isfinite(v) else v


# ---------------------------------------------------------------- unified inference
def unified_upscale(lr_rgb, model, backend="vectorized", tile_rows=32, blend="none", bp=0):
    """Any model type -> (rgb float32, unclipped final luma, info dict)."""
    if isinstance(model, PolyphaseModel):
        opts = PolyphaseOptions(backend=backend, blend=blend, back_projection_iterations=bp,
                                tile_rows=tile_rows, degradation=model.config.degradation)
        rgb, res = poly_upscale_rgb(lr_rgb, model, opts)
        return rgb, res.final_luma, dict(res.info)
    from ..inference import InferenceOptions, upscale_rgb
    opts = InferenceOptions(backend=backend, blend=blend, back_projection_iterations=bp,
                            tile_rows=tile_rows, degradation=model.config.degradation)
    rgb, res = upscale_rgb(lr_rgb, model, opts)
    h, w = res.init.shape
    return rgb, res.final, dict(feature_evaluations=h * w, variant="V0", hr_initial_luma_materialized=True)


# ---------------------------------------------------------------- support analysis
def _masks(n: int):
    r = n // 2
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    cheb = np.maximum(np.abs(dx), np.abs(dy))
    return cheb, r


def support_rows(model: PolyphaseModel):
    n = model.filter_size
    cheb, r = _masks(n)
    cnt = model.stats.get("count", np.zeros((model.hash_count, 4), np.int64))
    fb = model.stats.get("fallback", np.zeros((model.hash_count, 4), np.int8))
    rows = []
    for h in range(model.hash_count):
        for p in range(4):
            w = model.weights[h, :, p].reshape(n, n)
            a1, a2 = np.abs(w), w * w
            t1, t2 = a1.sum(), a2.sum()
            row = dict(hash=h, phase=p, count=int(cnt[h, p]), fallback=int(fb[h, p]), l1=float(t1),
                       l2_energy=float(t2), zero_energy=bool(t2 == 0))
            outer = cheb == r
            row["outer_l1_ratio"] = float(a1[outer].sum() / t1) if t1 > 0 else None
            row["outer_l2_ratio"] = float(a2[outer].sum() / t2) if t2 > 0 else None
            for k in (3, 5, 7):
                if k <= n:
                    m = cheb <= k // 2
                    row[f"retained_l2_{k}x{k}"] = float(a2[m].sum() / t2) if t2 > 0 else None
                    row[f"retained_l1_{k}x{k}"] = float(a1[m].sum() / t1) if t1 > 0 else None
            rows.append(row)
    return rows


def analyze_support(model, output_dir, source_label: str = "") -> dict:
    """Accepts a Phase 0 HR model (converted exactly in memory) or a polyphase model."""
    report = None
    if isinstance(model, RaisrModel):
        model, report = convert_model(model)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = support_rows(model)
    with open(out / "support_analysis.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                                                  if k in rows[0] else 99))
        wr.writeheader()
        wr.writerows(rows)
    wts = np.array([r["count"] for r in rows], float)
    agg = {}
    for key in [k for k in rows[0] if k.startswith(("outer_", "retained_"))]:
        vals = np.array([np.nan if r[key] is None else r[key] for r in rows], float)
        ok = ~np.isnan(vals)
        w = wts[ok]
        agg[key] = dict(unweighted_mean=float(vals[ok].mean()), median=float(np.median(vals[ok])),
                        max=float(vals[ok].max()),
                        occupancy_weighted_mean=float((vals[ok] * w).sum() / w.sum()) if w.sum() > 0 else None,
                        evaluated_filters=int(ok.sum()), zero_energy_filters=int((~ok).sum()))
    n = model.filter_size
    maps = np.zeros((4, n, n))
    for p in range(4):
        a = np.abs(model.weights[:, :, p]).reshape(-1, n, n)
        wt = np.array([r["count"] for r in rows if r["phase"] == p], float)
        maps[p] = (a * wt[:, None, None]).sum(0) / max(wt.sum(), 1.0)
    np.save(out / "phase_support_maps.npy", maps)
    tiles = [normalize_for_display(maps[p], 0, maps.max()) for p in range(4)]
    big = np.kron(np.block([[tiles[0], np.ones((n, 1)), tiles[1]], [np.ones((1, 2 * n + 1))],
                            [tiles[2], np.ones((n, 1)), tiles[3]]]), np.ones((12, 12)))
    save_image(out / "phase_support_maps.png", big)
    summary = dict(source=source_label, filter_size=n, variant=model.variant,
                   derived_support=model.metadata.get("derived_filter_support"),
                   aggregate=agg, conversion=report,
                   note="coefficient magnitude alone does not predict reconstruction quality; "
                        "no automatic truncation is performed")
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    return summary


# ---------------------------------------------------------------- conversion validation
def validate_conversion(src: RaisrModel, conv: PolyphaseModel, dataset_dir, split, output_dir,
                        oracle_atol=1e-10, oracle_rtol=1e-8, runtime_atol=1e-5, runtime_rtol=1e-5,
                        max_images=0) -> dict:
    from reference import scalar as S
    from ..filters import apply_filters
    from ..inference import InferenceOptions, upscale_luma as u0
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    cfg0 = src.config
    hc = cfg0.features.hash_count
    K = src.weights.reshape(hc, 4, cfg0.filter_size, cfg0.filter_size)
    s_err = np.abs(conv.weights.sum(1) - K.sum(axis=(2, 3)))
    sum_ok = bool((s_err <= 1e-10 * np.maximum(1.0, np.abs(K).sum(axis=(2, 3)))).all())
    rows.append(dict(kind="coefficient_sum", image="all", max_abs=float(s_err.max()), mean_abs=float(s_err.mean()),
                     tolerance="1e-10*max(1,L1)", passed=sum_ok))
    ok &= sum_ok
    # fixed externally supplied HR hash maps vs the scalar FP64 oracle (bilinear + HR filtering, no FP32)
    rng = np.random.default_rng(2024)
    wf = src.flat_weights
    for (h, w) in ((1, 1), (1, 5), (3, 4), (7, 6), (9, 9)):
        lr = rng.random((h, w))
        hh = rng.integers(0, hc, size=(2 * h, 2 * w))
        fid = hh * 4 + (np.arange(2 * h)[:, None] % 2) * 2 + (np.arange(2 * w)[None, :] % 2)
        oracle = S.apply_filters_scalar(S.upscale_bilinear(lr, 2), fid, wf, cfg0.filter_size)
        ph = filter_polyphase(lr, _deint(hh), conv.weights, conv.filter_size, 2)
        got = interleave_phases(ph)
        e = np.abs(got - oracle)
        p = bool(np.all(e <= oracle_atol + oracle_rtol * np.abs(oracle)))
        rows.append(dict(kind="oracle_fixed_hash", image=f"random_{h}x{w}", max_abs=float(e.max()),
                         mean_abs=float(e.mean()), tolerance=f"atol={oracle_atol} rtol={oracle_rtol}", passed=p))
        ok &= p
    # runtime comparison on dataset images (complete V1 pipeline vs V0)
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    if max_images:
        entries = entries[:max_images]
    for e in entries:
        lr, _ = load_pair(dataset_dir, e, 2)
        y = luma(lr)
        a = u0(y, src, InferenceOptions()).raw
        r1 = u1(y, conv, PolyphaseOptions())
        err = np.abs(a - r1.raw_luma)
        p = bool(np.all(err <= runtime_atol + runtime_rtol * np.abs(a)))
        rows.append(dict(kind="runtime_luma", image=e["id"], max_abs=float(err.max()), mean_abs=float(err.mean()),
                         tolerance=f"atol={runtime_atol} rtol={runtime_rtol}", passed=p))
        ok &= p
    with open(out / "numerical_errors.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    analyze_support(conv, out / "support", "converted")
    (out / "support_analysis.csv").write_bytes((out / "support" / "support_analysis.csv").read_bytes())
    runtime = [r for r in rows if r["kind"] == "runtime_luma"]
    summary = dict(passed=bool(ok), source_fingerprint=conv.metadata.get("source_model_fingerprint"),
                   derived_filter_support=conv.metadata.get("derived_filter_support"),
                   coefficient_sum_max_error=float(s_err.max()),
                   oracle_max_error=max(r["max_abs"] for r in rows if r["kind"] == "oracle_fixed_hash"),
                   runtime_max_error=max((r["max_abs"] for r in runtime), default=None),
                   runtime_mean_error=float(np.mean([r["mean_abs"] for r in runtime])) if runtime else None,
                   images=len(runtime), split=split)
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    return summary


def _deint(hr):
    return deinterleave_phases(hr)


# ---------------------------------------------------------------- comparison
def _label(path, model) -> str:
    v = getattr(model, "variant", "V0")
    return f"{v}_{Path(path).stem}"


def compare_models(dataset_dir, model_paths, output_dir, split="test", border=8, backend="vectorized",
                   tile_rows=32, baselines=True, max_images=0, psnr_budget=0.20, ssim_budget=0.005) -> dict:
    models = [(p, load_any_model(p)) for p in model_paths]
    labels = [_label(p, m) for p, m in models]
    if len(set(labels)) != len(labels):
        raise ValueError("model labels are not unique (variant + file stem)")
    out = Path(output_dir)
    for d in ("images", "comparisons", "phase_error_maps", "error_maps"):
        (out / d).mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    if max_images:
        entries = entries[:max_images]
    if not entries:
        raise ValueError(f"no images in split {split!r}")
    methods = ([("bilinear", None), ("bicubic", None)] if baselines else []) + list(zip(labels, [m for _, m in models]))
    rows = []
    for e in entries:
        lr, hr = load_pair(dataset_dir, e, 2)
        gt = hr.astype(np.float64)
        gl = luma(gt)
        panels = []
        for label, model in methods:
            t0 = time.perf_counter()
            if model is None:
                rgb = np.clip(upscale(lr, 2, label), 0, 1).astype(np.float32)
                fl, info = luma(upscale(lr, 2, label)), dict(feature_evaluations=0)
            else:
                rgb, fl, info = unified_upscale(lr, model, backend, tile_rows)
            dt = time.perf_counter() - t0
            if not np.all(np.isfinite(rgb)):
                raise FloatingPointError(f"non-finite output {label} / {e['id']}")
            eff = max(0, min(border, (min(gt.shape[:2]) - 8) // 2))
            res = evaluate_pair(rgb, gt, eff)
            row = dict(image=e["id"], method=label, time_s=dt, border=eff,
                       feature_evaluations=info.get("feature_evaluations"),
                       **{f"{k}_{mk}": mv for k, d in res.items() for mk, mv in d.items()})
            row.update(extended_metrics(fl, gl, eff))
            row.update(phase_metrics(np.clip(fl, 0, 1), gl, eff))
            row["block_boundary_ratio"] = block_boundary_ratio(np.clip(fl, 0, 1))
            row["block_boundary_ratio_gt"] = block_boundary_ratio(gl)
            rows.append(row)
            (out / "images" / e["id"]).mkdir(exist_ok=True)
            save_image(out / "images" / e["id"] / f"{label}.png", rgb)
            err = np.abs(np.clip(fl, 0, 1) - gl)
            save_image(out / "error_maps" / f"{e['id']}_{label}.png", np.clip(err * 4, 0, 1))
            pl = deinterleave_phases(err[:err.shape[0] // 2 * 2, :err.shape[1] // 2 * 2])
            top = np.concatenate([pl[..., 0], pl[..., 1]], axis=1)
            bot = np.concatenate([pl[..., 2], pl[..., 3]], axis=1)
            save_image(out / "phase_error_maps" / f"{e['id']}_{label}.png", np.clip(np.concatenate([top, bot]) * 4, 0, 1))
            panels.append(rgb)
        save_image(out / "comparisons" / f"{e['id']}.png", np.concatenate(panels + [hr], axis=1))
    agg = {}
    keys = [k for k in rows[0] if k not in ("image", "method") and isinstance(rows[0][k], (int, float))
            and rows[0][k] is not None]
    for _, label in [(None, l) for l, _ in methods]:
        sel = [r for r in rows if r["method"] == label]
        agg[label] = {}
        for k in keys:
            v = np.array([np.nan if r[k] is None else r[k] for r in sel], float)
            v = np.where(np.isinf(v), 100.0 if "psnr" in k else np.nan, v)
            agg[label][k] = _clean(float(np.nanmean(v))) if np.isfinite(v).any() else None
    ref = labels[0] if labels else None
    regress = []
    budget = None
    if ref:
        by = {(r["image"], r["method"]): r for r in rows}
        for label in labels[1:]:
            for e in entries:
                a, b = by[(e["id"], ref)], by[(e["id"], label)]
                regress.append(dict(image=e["id"], method=label,
                                    d_luma_psnr_border=b["luma_border_psnr"] - a["luma_border_psnr"],
                                    d_luma_ssim_border=b["luma_border_ssim"] - a["luma_border_ssim"]))
        v3 = [(l, m) for l, m in zip(labels, [m for _, m in models])
              if getattr(m, "variant", "") == "V3" and getattr(m, "filter_size", 0) == 5]
        if v3:
            l = v3[0][0]
            dp = agg[l]["luma_border_psnr"] - agg[ref]["luma_border_psnr"]
            ds = agg[l]["luma_border_ssim"] - agg[ref]["luma_border_ssim"]
            budget = dict(model=l, reference=ref, d_psnr_db=dp, d_ssim=ds,
                          psnr_regression_ok=bool(-dp <= psnr_budget), ssim_regression_ok=bool(-ds <= ssim_budget),
                          targets=dict(psnr_db=psnr_budget, ssim=ssim_budget), passed=bool(-dp <= psnr_budget and -ds <= ssim_budget),
                          note="provisional engineering target; synthetic data only")
    meta = dict(dataset=str(dataset_dir), split=split, images=len(entries), border=border, backend=backend,
                models=dict(zip(labels, map(str, model_paths))), manifest_fingerprint=manifest["fingerprint"],
                reference=ref, peak_process_memory_bytes=peak_process_memory_bytes())
    with open(out / "summary.json", "w") as fh:
        json.dump(dict(meta=meta, aggregate=agg, quality_budget=budget, per_image_regression=regress),
                  fh, indent=2, default=_json_default)
    with open(out / "metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    _write_report(out / "report.md", meta, agg, regress, budget)
    return dict(meta=meta, aggregate=agg, quality_budget=budget, rows=rows, regression=regress)


def _write_report(path, meta, agg, regress, budget):
    f = lambda v, n=3: "n/a" if v is None else f"{v:.{n}f}"
    L = ["# Phase 1 model comparison", "", f"- Dataset `{meta['dataset']}` split `{meta['split']}` "
         f"({meta['images']} images), border {meta['border']} px, backend {meta['backend']}",
         f"- Reference model for deltas: `{meta['reference']}`", "",
         "| method | luma PSNR | luma SSIM | RGB PSNR | edge RMSE | flat RMSE | overshoot max | out-of-range | "
         "phase periodic ratio | block-boundary ratio | time [s] |", "|" + "---|" * 11]
    for m, d in agg.items():
        L.append(f"| {m} | {f(d['luma_border_psnr'])} | {f(d['luma_border_ssim'], 4)} | {f(d['rgb_border_psnr'])} | "
                 f"{f(d['edge_rmse'], 4)} | {f(d['flat_rmse'], 4)} | {f(d['overshoot_max'], 4)} | "
                 f"{f(d['out_of_range_ratio'], 5)} | {f(d['phase_periodic_ratio'], 4)} | "
                 f"{f(d['block_boundary_ratio'], 3)} | {f(d['time_s'], 3)} |")
    if budget:
        L += ["", "## Provisional quality budget (V3 5x5 vs reference)", "",
              f"- luma PSNR delta {budget['d_psnr_db']:+.3f} dB (budget -{budget['targets']['psnr_db']} dB): "
              f"{'OK' if budget['psnr_regression_ok'] else 'FAIL'}",
              f"- luma SSIM delta {budget['d_ssim']:+.4f} (budget -{budget['targets']['ssim']}): "
              f"{'OK' if budget['ssim_regression_ok'] else 'FAIL'}",
              f"- overall: **{'PASS' if budget['passed'] else 'FAIL'}** ({budget['note']})"]
    L += ["", "## Per-image luma PSNR delta vs reference (border-cropped)", "", "| image | method | dPSNR | dSSIM |",
          "|---|---|---|---|"]
    for r in sorted(regress, key=lambda r: r["d_luma_psnr_border"])[:30]:
        L.append(f"| {r['image']} | {r['method']} | {r['d_luma_psnr_border']:+.3f} | {r['d_luma_ssim_border']:+.4f} |")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- inspection
def inspect_polyphase_text(model: PolyphaseModel) -> str:
    m = model.metadata
    keys = ("model_format_version", "algorithm", "variant", "filter_domain", "feature_domain", "hash_granularity",
            "filter_generation_method", "upscale_factor", "filter_size", "filter_tap_count", "phase_count",
            "phase_layout", "coefficient_layout", "coefficient_precision", "gradient_operator", "gradient_window",
            "gradient_sigma", "angle_bins", "strength_bins", "coherence_bins", "strength_thresholds",
            "coherence_thresholds", "interpolation", "coordinate_convention", "boundary_handling", "color_space",
            "solver_configuration", "training_dataset_fingerprint", "training_sample_count")
    L = ["== metadata =="] + [f"{k}: {m.get(k)}" for k in keys]
    for k in ("source_model_fingerprint", "source_filter_size", "conversion_method", "derived_filter_support"):
        if k in m:
            L.append(f"{k}: {m[k]}")
    w = model.weights
    L += ["", "== coefficients ==", f"canonical layout weights[hash][tap][phase] shape {w.shape}",
          f"coefficients: {w.size}  storage FP64 {w.size * 8 / 1024:.2f} KiB  FP32 {w.size * 4 / 1024:.2f} KiB",
          f"min={w.min():.5g} max={w.max():.5g}"]
    st = model.stats
    if st:
        cnt = st["count"]
        L += ["", "== hash occupancy ==", f"total samples: {int(cnt[:, 0].sum() if model.hash_granularity == 'lr_pixel' else cnt.sum())}",
              f"hash buckets with no samples: {int((cnt.sum(1) == 0).sum())} / {cnt.shape[0]}"]
        L += ["", "== phase statistics (per output phase) =="]
        for p in range(4):
            L.append(f"P{p}: coeff sum mean={st['coeff_sum'][:, p].mean():.4f} "
                     f"[{st['coeff_sum'][:, p].min():.4f}, {st['coeff_sum'][:, p].max():.4f}]  "
                     f"L2 median={np.median(st['l2'][:, p]):.3f}  residual median={np.nanmedian(st['residual'][:, p]):.3g}")
        L += ["", "== sparse-bucket fallback usage (per hash x phase filter) =="]
        for i, n in enumerate(SOURCE_NAMES):
            L.append(f"{n}: {int((st['fallback'] == i).sum())}")
        L += ["", "== solver usage =="] + [f"{n}: {int((st['solver'] == i).sum())}" for i, n in enumerate(SOLVER_NAMES)]
    return "\n".join(L)
