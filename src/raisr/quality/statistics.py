"""Paired image-level statistics (spec 30): deterministic bootstrap, classification against a regression budget."""
from __future__ import annotations

import numpy as np

PSNR_CAP_DB = 100.0     # perfect reconstruction (MSE == 0) is capped instead of +inf; documented in statistical_evaluation.md


def clean_pairs(cand, ref, ids=None, cap=PSNR_CAP_DB):
    c, r = np.asarray(cand, np.float64), np.asarray(ref, np.float64)
    if c.shape != r.shape or c.ndim != 1:
        raise ValueError("candidate and reference must be 1-D arrays of equal length (one value per image)")
    c = np.where(np.isposinf(c), cap, c)
    r = np.where(np.isposinf(r), cap, r)
    ok = np.isfinite(c) & np.isfinite(r)
    ids = np.asarray(ids if ids is not None else np.arange(len(c)))
    return c[ok], r[ok], ids[ok], int((~ok).sum())


def paired_bootstrap(cand, ref, *, iterations: int = 10_000, confidence: float = 0.95, seed: int = 0,
                     groups=None, ids=None, margin: float | None = None, small_n: int = 10) -> dict:
    """Mean paired difference with a percentile bootstrap CI. Resamples SOURCE IMAGES (or groups, e.g. scenes /
    sequences), never pixels or patches. margin: regression budget (candidate - reference >= margin passes)."""
    c, r, ids, dropped = clean_pairs(cand, ref, ids)
    gl = None if groups is None else np.asarray(groups)[np.isfinite(np.asarray(cand, float)) | True][: len(np.asarray(cand))]
    d = c - r
    n = d.size
    if n == 0:
        raise ValueError("no finite paired observations")
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.integers(0, n, size=(iterations, n))
        means = d[idx].mean(axis=1)
    else:
        g_all = np.asarray(groups)
        mask = np.isfinite(np.where(np.isposinf(np.asarray(cand, float)), PSNR_CAP_DB, np.asarray(cand, float))) & \
            np.isfinite(np.where(np.isposinf(np.asarray(ref, float)), PSNR_CAP_DB, np.asarray(ref, float)))
        g = g_all[mask]
        uniq, inv = np.unique(g, return_inverse=True)
        gsum = np.bincount(inv, weights=d)
        gcnt = np.bincount(inv).astype(float)
        pick = rng.integers(0, len(uniq), size=(iterations, len(uniq)))
        means = gsum[pick].sum(axis=1) / gcnt[pick].sum(axis=1)
    a = (1 - confidence) / 2
    lo, hi = np.quantile(means, [a, 1 - a])
    worst = int(np.argmin(d))
    out = dict(n=int(n), dropped_nonfinite=dropped, mean_diff=float(d.mean()), median_diff=float(np.median(d)),
               std_diff=float(d.std(ddof=1)) if n > 1 else 0.0, ci_low=float(lo), ci_high=float(hi),
               confidence=confidence, iterations=iterations, seed=seed, resampling_unit="group" if groups is not None else "image",
               worst_regression=float(d[worst]), worst_image=str(ids[worst]),
               regression_frequency=float((d < 0).mean()), high_uncertainty=bool(n < small_n))
    if n < small_n:
        out["note"] = f"only {n} images: statistical uncertainty remains high"
    if margin is not None:
        out["margin"] = margin
        out["status"] = classify(out["mean_diff"], out["ci_low"], margin)
    return out


def classify(mean_diff: float, ci_low: float, margin: float) -> str:
    """margin is the (negative) allowed regression, e.g. -0.20 dB. Validated: CI lower bound within budget."""
    if mean_diff < margin:
        return "outside_budget"
    return "validated_within_budget" if ci_low >= margin else "promising_but_inconclusive"
