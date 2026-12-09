"""LR/HR feature-threshold calibration from TRAINING data only (quantile-based) + diagnostics."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..color import luma
from ..config import ConfigError, FeatureConfig
from ..dataset import load_manifest, load_pair, select_entries
from ..hashing import hash_id, quantize_features
from ..interpolation import upscale
from ..structure_tensor import compute_features
from .config import PolyphaseConfig

PERCENTILES = (0, 1, 5, 25, 50, 75, 95, 99, 100)


class CalibrationError(ValueError):
    pass


def quantile_thresholds(values: np.ndarray, bins: int, name: str) -> list[float]:
    """Strictly increasing finite thresholds at quantiles k/bins of `values` (flat pixels excluded by caller)."""
    if bins <= 1:
        return []
    if values.size < 10 * bins:
        raise CalibrationError(f"{name}: only {values.size} non-flat samples; cannot calibrate {bins} bins")
    if not np.all(np.isfinite(values)):
        raise CalibrationError(f"{name}: non-finite feature values")
    t = [float(np.quantile(values, k / bins)) for k in range(1, bins)]
    if any(b <= a for a, b in zip(t, t[1:])) or t[0] <= 0 and name.startswith("strength"):
        raise CalibrationError(
            f"{name}: quantile thresholds {t} are not strictly increasing/positive (too many repeated values; "
            "use fewer bins, a different gradient window, or explicit thresholds)")
    return t


def _stats(v: np.ndarray) -> dict:
    if v.size == 0:
        return {}
    return dict(count=int(v.size), min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                percentiles={str(p): float(np.percentile(v, p)) for p in PERCENTILES})


def _collect(dataset_dir, entries, cfg: PolyphaseConfig, cap: int, seed: int):
    out = {d: dict(angle=[], strength=[], coherence=[], flat=0, total=0) for d in ("lr", "hr")}
    hr_fcfg = FeatureConfig(gradient_window=9, gaussian_sigma=1.5)     # Phase 0 HR feature definition
    lr_fcfg = cfg.feature_config()
    for i, e in enumerate(entries):
        lr, _ = load_pair(dataset_dir, e, 2)
        y = luma(lr)
        rng = np.random.default_rng([seed, i])
        for dom, img, fc in (("lr", y, lr_fcfg), ("hr", upscale(y, 2, cfg.interpolation), hr_fcfg)):
            f = compute_features(img, fc)
            n = img.size
            out[dom]["total"] += n
            out[dom]["flat"] += int((f["strength"] <= 0).sum())
            idx = np.arange(n) if n <= cap else rng.choice(n, cap, replace=False)
            for k in ("angle", "strength", "coherence"):
                out[dom][k].append(f[k].reshape(-1)[idx])
    return {d: {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in dd.items()}
            for d, dd in out.items()}


def calibrate(cfg: PolyphaseConfig, dataset_dir, output_json, split: str = "train",
              max_pixels_per_image: int = 50000) -> dict:
    if split != "train":
        raise CalibrationError("calibration must use the training split only")
    manifest = load_manifest(dataset_dir)
    entries = select_entries(manifest, "train")
    if not entries:
        raise CalibrationError("no training images")
    f = cfg.features
    cap = cfg.train.max_pixels_per_image or max_pixels_per_image
    data = _collect(dataset_dir, entries, cfg, cap, cfg.train.seed)
    res: dict = dict(split="train", images=len(entries), manifest_fingerprint=manifest["fingerprint"],
                     method="quantile over non-flat pixels", domains={})
    for dom in ("lr", "hr"):
        d = data[dom]
        nonflat = d["strength"] > 0
        st = d["strength"][nonflat]
        co = d["coherence"][nonflat]
        s_thr = quantile_thresholds(st, f.strength_bins, f"strength[{dom}]")
        c_thr = quantile_thresholds(co, f.coherence_bins, f"coherence[{dom}]")
        fc = FeatureConfig(angle_bins=f.angle_bins, strength_thresholds=tuple(s_thr),
                           coherence_thresholds=tuple(c_thr))
        a, s, c = quantize_features(d["angle"], d["strength"], d["coherence"], fc)
        hid = hash_id(a, s, c, fc)
        occ = np.bincount(hid, minlength=fc.hash_count)
        res["domains"][dom] = dict(
            strength_thresholds=s_thr, coherence_thresholds=c_thr,
            flat_ratio=d["flat"] / d["total"], total_pixels=d["total"], sampled_pixels=int(d["strength"].size),
            strength=_stats(st), coherence=_stats(co),
            angle_histogram=np.bincount(a, minlength=f.angle_bins).tolist(),
            strength_bin_occupancy=np.bincount(s, minlength=fc.strength_bins).tolist(),
            coherence_bin_occupancy=np.bincount(c, minlength=fc.coherence_bins).tolist(),
            hash_occupancy=occ.tolist(), empty_hash_buckets=int((occ == 0).sum()))
        res["domains"][dom]["_values"] = (st, co)
    res["strength_thresholds"] = res["domains"]["lr"]["strength_thresholds"]
    res["coherence_thresholds"] = res["domains"]["lr"]["coherence_thresholds"]
    res["note"] = "strength_thresholds/coherence_thresholds (top level) are the LR-domain thresholds for V3; " \
                  "the 'hr' entry is informational (V2 uses the fixed Phase 0 HR thresholds)."
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    values = {d: res["domains"][d].pop("_values") for d in res["domains"]}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2)
    _write_artifacts(out.parent, res, values)
    return res


def _hist_png(values, bins, path, thresholds, log=False, width=640, height=300):
    v = np.log10(values) if log else values
    hist, edges = np.histogram(v, bins=bins)
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    pad, hh = 30, height - 50
    peak = max(hist.max(), 1)
    bw = (width - 2 * pad) / bins
    for i, n in enumerate(hist):
        d.rectangle([pad + i * bw, pad + hh * (1 - n / peak), pad + (i + 1) * bw - 1, pad + hh], fill=(70, 110, 180))
    lo, hi = edges[0], edges[-1]
    for t in thresholds:
        tv = np.log10(t) if log else t
        if lo <= tv <= hi and hi > lo:
            x = pad + (tv - lo) / (hi - lo) * (width - 2 * pad)
            d.line([x, pad, x, pad + hh], fill=(200, 40, 40), width=2)
    d.text((pad, height - 18), f"{'log10 ' if log else ''}range [{lo:.3g}, {hi:.3g}]  n={values.size}  (red = thresholds)",
           fill="black")
    im.save(path)


def _write_artifacts(d: Path, res: dict, values: dict) -> None:
    for dom in ("lr", "hr"):
        st, co = values[dom]
        r = res["domains"][dom]
        if st.size:
            _hist_png(st, 60, d / f"strength_histogram_{dom}.png", r["strength_thresholds"], log=True)
            _hist_png(co, 60, d / f"coherence_histogram_{dom}.png", r["coherence_thresholds"])
    # spec-named aliases for the LR domain
    for n in ("strength", "coherence"):
        src = d / f"{n}_histogram_lr.png"
        if src.exists():
            (d / f"{n}_histogram.png").write_bytes(src.read_bytes())
    with open(d / "hash_occupancy.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["hash", "lr_samples", "hr_samples"])
        for h, (a, b) in enumerate(zip(res["domains"]["lr"]["hash_occupancy"], res["domains"]["hr"]["hash_occupancy"])):
            w.writerow([h, a, b])
