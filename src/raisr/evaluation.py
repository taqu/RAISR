"""Evaluation harness: baselines + RAISR variants, metrics, artifacts."""
from __future__ import annotations

import csv
import json
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np

from .color import luma
from .dataset import load_manifest, load_pair, select_entries
from .image_io import normalize_for_display, save_image
from .inference import InferenceOptions, upscale_rgb
from .interpolation import upscale
from .metrics import evaluate_pair
from .model import RaisrModel
from .polyphase.inference import PolyphaseOptions, upscale_rgb as poly_upscale_rgb
from .polyphase.model import PolyphaseModel

ALL_METHODS = ("bilinear", "bicubic", "raisr", "raisr-structure", "raisr-hamming", "raisr-bp")
ERROR_MAP_GAIN = 4.0  # error maps show 4*|error| clipped to [0,1] (visualization only)


def run_method(method: str, lr: np.ndarray, model: "RaisrModel | PolyphaseModel | None", backend: str,
               tile_rows: int, bp_iterations: int):
    if method in ("bilinear", "bicubic"):
        return np.clip(upscale(lr, 2, method), 0, 1).astype(np.float32), False
    if model is None:
        raise ValueError(f"method {method!r} requires a model")
    if isinstance(model, PolyphaseModel):
        blend = {"raisr": "none", "raisr-bp": "none", "raisr-structure": "structure",
                 "raisr-hamming": "hamming"}[method]
        bp = bp_iterations if method == "raisr-bp" else 0
        popts = PolyphaseOptions(backend=backend, blend=blend, back_projection_iterations=bp,
                                 tile_rows=tile_rows, degradation=model.config.degradation)
        rgb, _ = poly_upscale_rgb(lr, model, popts)
        return rgb, bp > 0
    cfg = model.config
    blend = {"raisr": "none", "raisr-bp": "none", "raisr-structure": "structure",
             "raisr-hamming": "hamming"}[method]
    bp = bp_iterations if method == "raisr-bp" else 0
    opts = InferenceOptions(backend=backend, blend=blend, back_projection_iterations=bp,
                            tile_rows=tile_rows, degradation=cfg.degradation)
    rgb, _ = upscale_rgb(lr, model, opts)
    return rgb, bp > 0


def evaluate(dataset_dir, split: str, methods: list[str], model: "RaisrModel | PolyphaseModel | None",
             output_dir, border: int = 8, backend: str = "vectorized", tile_rows: int = 32,
             bp_iterations: int = 3, measure_memory: bool = False, model_id: str = "n/a",
             max_images: int = 0) -> dict:
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"unknown method {m!r}; choose from {ALL_METHODS}")
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, split)
    if max_images:
        entries = entries[:max_images]
    if not entries:
        raise ValueError(f"no images in split {split!r}")
    out = Path(output_dir)
    for d in ("images", "comparisons", "error_maps"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows = []
    for e in entries:
        lr, hr = load_pair(dataset_dir, e, 2)
        gt = hr.astype(np.float64)
        panels = []
        for m in methods:
            if measure_memory:
                tracemalloc.start()
            t0 = time.perf_counter()
            pred, used_bp = run_method(m, lr, model, backend, tile_rows, bp_iterations)
            dt = time.perf_counter() - t0
            peak = None
            if measure_memory:
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            if not np.all(np.isfinite(pred)):
                raise FloatingPointError(f"non-finite output for {m} on {e['id']}")
            eff = max(0, min(border, (min(gt.shape[:2]) - 8) // 2))  # keep >= 8 px for SSIM
            res = evaluate_pair(pred, gt, eff)
            rows.append(dict(image=e["id"], method=m, back_projection=used_bp, time_s=dt,
                             peak_bytes=peak, border=eff, **{
                                 f"{k}_{mk}": mv for k, d in res.items() for mk, mv in d.items()}))
            (out / "images" / e["id"]).mkdir(exist_ok=True)
            save_image(out / "images" / e["id"] / f"{m}.png", pred)
            err = np.abs(luma(pred) - luma(gt))
            save_image(out / "error_maps" / f"{e['id']}_{m}.png",
                       np.clip(err * ERROR_MAP_GAIN, 0, 1))
            panels.append(pred)
        save_image(out / "comparisons" / f"{e['id']}.png", np.concatenate(panels + [hr], axis=1))
    summary = _summarize(rows, methods)
    meta = dict(dataset=str(dataset_dir), split=split, manifest_fingerprint=manifest["fingerprint"],
                methods=methods, model_id=model_id, border=border, backend=backend, tile_rows=tile_rows,
                back_projection_iterations=bp_iterations, images=len(entries),
                degradation=sorted({json.dumps(e["degradation"], sort_keys=True) for e in entries}),
                training_config=model.metadata["config"] if model else None,
                platform=platform.platform(), processor=platform.processor(),
                python=platform.python_version(), numpy=np.__version__,
                peak_memory="tracemalloc" if measure_memory else "not measured")
    with open(out / "summary.json", "w") as fh:
        json.dump(dict(meta=meta, aggregate=summary), fh, indent=2, default=_json_default)
    _write_csv(out / "metrics.csv", rows)
    _write_report(out / "report.md", meta, rows, summary)
    return dict(meta=meta, aggregate=summary, rows=rows)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _fin(v):
    return v if v is None or np.isfinite(v) else None


def _summarize(rows, methods):
    keys = [k for k in rows[0] if k.endswith(("psnr", "ssim", "mae", "rmse", "max_abs_error")) or k == "time_s"]
    agg = {}
    for m in methods:
        sel = [r for r in rows if r["method"] == m]
        d = {}
        for k in keys:
            vals = np.array([r[k] for r in sel], dtype=float)
            if k.endswith("psnr") and np.any(np.isinf(vals)):
                vals = np.where(np.isinf(vals), 100.0, vals)  # cap lossless images for the mean
            d[k] = _fin(float(vals.mean()))
        d["back_projection"] = bool(sel[0]["back_projection"])
        agg[m] = d
    return agg


def _write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def _write_report(path, meta, rows, agg):
    L = ["# RAISR evaluation report", "",
         f"- Dataset: `{meta['dataset']}` split `{meta['split']}` ({meta['images']} images)",
         f"- Manifest fingerprint: `{meta['manifest_fingerprint']}`",
         f"- Model: `{meta['model_id']}`; backend: `{meta['backend']}`; tile rows: {meta['tile_rows']}",
         f"- Border exclusion for the `*_border` columns: {meta['border']} px requested (reduced per image "
         "when the image is too small, see the `border` column of metrics.csv); `*_full` uses none",
         f"- Back projection: iterations={meta['back_projection_iterations']} (only for `raisr-bp`; "
         "all other methods are raw/blended filter output)",
         f"- Degradation: `{'; '.join(meta['degradation'])}`",
         f"- Platform: {meta['platform']} / Python {meta['python']} / NumPy {meta['numpy']}",
         f"- Peak memory: {meta['peak_memory']}", "",
         "## Aggregate (mean over images)", "",
         "| method | BP | luma PSNR (border) | luma SSIM (border) | RGB PSNR (border) | "
         "RGB SSIM (border) | luma MAE | luma RMSE | luma max err | time/img [s] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, n=3: "n/a" if v is None else f"{v:.{n}f}"
    for m, d in agg.items():
        L.append(f"| {m} | {d['back_projection']} | {f(d['luma_border_psnr'])} | {f(d['luma_border_ssim'], 4)} | "
                 f"{f(d['rgb_border_psnr'])} | {f(d['rgb_border_ssim'], 4)} | {f(d['luma_border_mae'], 5)} | "
                 f"{f(d['luma_border_rmse'], 5)} | {f(d['luma_border_max_abs_error'], 4)} | {f(d['time_s'], 3)} |")
    L += ["", "## Per-image (luma, border-cropped)", "", "| image | method | PSNR | SSIM | time [s] |",
          "|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['image']} | {r['method']} | {f(_fin(r['luma_border_psnr']), 3)} | "
                 f"{f(r['luma_border_ssim'], 4)} | {f(r['time_s'], 3)} |")
    L += ["", "## Training configuration", "", "```json",
          json.dumps(meta["training_config"], indent=2), "```", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
