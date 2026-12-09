"""Bucket occupancy, conditioning and filter diagnostics (spec 15, 16).

Shared-hash models (V3, V4) have 216 FEATURE buckets x 4 phase filters; per-phase models (V1, V2, V5) have 864
independent bucket-phase statistics. Tables always carry both `hash` and `phase`; a `shared_bucket` flag says whether
the four rows of a hash come from one system.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..polyphase.accumulator import PolyAccumulator
from ..polyphase.solver import SOLVER_NAMES, SOURCE_NAMES

COND_WARN = 1.0e8


def q_diagnostics(Q: np.ndarray, rank_rtol: float = 1e-12) -> dict:
    w = np.linalg.eigvalsh(Q)
    wmax = float(w[-1])
    keep = w > rank_rtol * max(wmax, 0.0)
    rank = int(keep.sum()) if wmax > 0 else 0
    wmin_pos = float(w[keep].min()) if rank else 0.0
    return dict(trace=float(np.trace(Q)), eig_min=float(w[0]), eig_max=wmax, rank=rank,
                cond=(wmax / wmin_pos) if rank else float("inf"), cond_all=(wmax / w[0]) if w[0] > 0 else float("inf"))


def bucket_table(acc: PolyAccumulator, model=None, min_samples: int = 1000, usage: np.ndarray | None = None,
                 val_acc: PolyAccumulator | None = None, rank_rtol: float = 1e-12) -> list[dict]:
    """One row per (hash, phase). usage: evaluation pixel counts (hash,) shared or (hash, 4) per-phase."""
    hc, T, shared = acc.hash_count, acc.taps, acc.shared
    st = model.stats if model is not None else {}
    eff = acc.effective_counts()
    rows = []
    tot_use = float(usage.sum()) if usage is not None else 0.0
    for h in range(hc):
        qd = q_diagnostics(acc.Q[h], rank_rtol) if shared else None
        for p in range(4):
            if not shared:
                qd = q_diagnostics(acc.Q[h, p], rank_rtol)
            n = int(acc.counts[h] if shared else acc.counts[h, p])
            e = float(eff[h] if shared else eff[h, p])
            imgs = int(acc.image_counts[h] if shared else acc.image_counts[h, p])
            fb = int(st["fallback"][h, p]) if "fallback" in st else -1
            solver = int(st["solver"][h, p]) if "solver" in st else -1
            reg = float(st["reg"][h, p]) if "reg" in st else 0.0
            use = (usage[h] if usage is not None and usage.ndim == 1 else (usage[h, p] if usage is not None else 0.0))
            row = dict(hash=h, phase=p, shared_bucket=shared, accepted_samples=n, effective_samples=round(e, 3),
                       contributing_images=imgs, samples_per_tap=n / T, trace=qd["trace"], eig_min=qd["eig_min"],
                       eig_max=qd["eig_max"], rank=qd["rank"], cond=qd["cond"],
                       direct_eligible=bool(n >= min_samples and qd["rank"] == T and qd["cond"] <= COND_WARN),
                       solver=SOLVER_NAMES[solver] if solver >= 0 else "", fallback_source=SOURCE_NAMES[fb] if fb >= 0 else "",
                       regularization_abs=reg, eval_usage_pixels=float(use),
                       eval_usage_fraction=float(use / tot_use) if tot_use else 0.0)
            row.update(empty=(n == 0), undersampled=(0 < n < min_samples), rank_deficient=(qd["rank"] < T and n > 0),
                       poorly_conditioned=(qd["rank"] == T and qd["cond"] > COND_WARN),
                       directly_solved=(fb == 0), regularized=(reg > 0), pooled_fallback=(fb in (1, 2, 3)),
                       bilinear_fallback=(fb == 4))
            if model is not None:
                w = model.weights[h, :, p]
                row.update(coeff_sum=float(w.sum()), coeff_max_abs=float(np.abs(w).max()), l1=float(np.abs(w).sum()),
                           l2=float(np.sqrt((w ** 2).sum())), positive_sum=float(w[w > 0].sum()),
                           negative_sum=float(w[w < 0].sum()), constant_input_response=float(w.sum()),
                           train_residual=float(st["residual"][h, p]) if "residual" in st else None)
                if val_acc is not None:
                    Qv = val_acc.Q[h] if val_acc.shared else val_acc.Q[h, p]
                    Vv = val_acc.V[h][:, p] if val_acc.shared else val_acc.V[h, p]
                    nv = int(val_acc.counts[h] if val_acc.shared else val_acc.counts[h, p])
                    ysq = float(val_acc.target_sq[h, p])
                    row["val_samples"] = nv
                    row["val_residual"] = (max(ysq - 2 * float(w @ Vv) + float(w @ Qv @ w), 0.0) / nv) if nv else None
            rows.append(row)
    return rows


def coverage(rows: list[dict]) -> dict:
    """Occupancy-weighted shares of evaluation pixels by filter origin (spec 15.3)."""
    tot = sum(r["eval_usage_pixels"] for r in rows)
    if not tot:
        return {}
    f = lambda key: sum(r["eval_usage_pixels"] for r in rows if r[key]) / tot
    return dict(direct_filter_coverage=f("directly_solved"), pooled_fallback_coverage=f("pooled_fallback"),
                bilinear_fallback_coverage=f("bilinear_fallback"), regularized_coverage=f("regularized"),
                evaluation_pixels=tot)


def summary(rows: list[dict], shared: bool, hash_count: int) -> dict:
    n = len(rows)
    cat = lambda k: sum(1 for r in rows if r[k])
    out = dict(feature_buckets=hash_count, phase_specific_filters=n, shared_hash_buckets=shared,
               note=("each bucket owns 4 output filters solved from ONE normal-equation system" if shared else
                     "every (bucket, phase) is an independent system"),
               empty=cat("empty"), undersampled=cat("undersampled"), rank_deficient=cat("rank_deficient"),
               poorly_conditioned=cat("poorly_conditioned"), directly_solved=cat("directly_solved"),
               regularized=cat("regularized"), pooled_fallback=cat("pooled_fallback"),
               bilinear_fallback=cat("bilinear_fallback"), direct_eligible=cat("direct_eligible"))
    if rows and "coeff_max_abs" in rows[0]:
        out["max_abs_coefficient"] = max(r["coeff_max_abs"] for r in rows)
        out["max_l1"] = max(r["l1"] for r in rows)
    out.update(coverage(rows))
    return out


def weighted_percentiles(values, weights, qs=(50, 90, 99, 100)) -> dict:
    v, w = np.asarray(values, float), np.asarray(weights, float)
    if w.sum() <= 0:
        return {}
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return {f"p{q}": float(v[o][min(int(np.searchsorted(cw, q / 100, "left")), len(v) - 1)]) for q in qs}


def write_csv(rows: list[dict], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def bucket_usage(model, dataset, split: str = "val", max_images: int = 0) -> np.ndarray:
    """Evaluation-time usage: how many evaluation LR pixels select each (hash[, phase]) filter (valid margin only)."""
    from ..color import luma
    from ..polyphase.features import compute_hashes
    cfg = model.config
    m = cfg.margin
    shared = model.hash_granularity == "lr_pixel"
    use = np.zeros(model.hash_count if shared else (model.hash_count, 4))
    es = dataset.entries(split)
    if max_images:
        es = es[:max_images]
    for e in es:
        lr, _ = dataset.load_pair(e, 2)
        h, _, _ = compute_hashes(luma(lr), cfg)
        H, W = h.shape[:2]
        h = h[m:H - m, m:W - m]
        if shared:
            use += np.bincount(h.ravel(), minlength=model.hash_count)
        else:
            for p in range(4):
                use[:, p] += np.bincount(h[..., p].ravel(), minlength=model.hash_count)
    return use


def bucket_table_from_model(model, usage: np.ndarray | None = None, min_samples: int | None = None) -> list[dict]:
    """Model-only table (no accumulator): uses the per-filter statistics stored at solve time."""
    st, T = model.stats, model.taps
    shared = model.hash_granularity == "lr_pixel"
    ms = min_samples or model.metadata.get("solver_configuration", {}).get("min_samples", 1000)
    tot = float(usage.sum()) if usage is not None else 0.0
    rows = []
    for h in range(model.hash_count):
        for p in range(4):
            n, rank, cond = int(st["count"][h, p]), int(st["rank"][h, p]), float(st["cond"][h, p])
            fb, sv, reg = int(st["fallback"][h, p]), int(st["solver"][h, p]), float(st["reg"][h, p])
            use = 0.0 if usage is None else float(usage[h] if usage.ndim == 1 else usage[h, p])
            w = model.weights[h, :, p]
            rows.append(dict(hash=h, phase=p, shared_bucket=shared, accepted_samples=n, samples_per_tap=n / T,
                             rank=rank, cond=cond, solver=SOLVER_NAMES[sv], fallback_source=SOURCE_NAMES[fb],
                             regularization_abs=reg, eval_usage_pixels=use, eval_usage_fraction=use / tot if tot else 0.0,
                             empty=n == 0, undersampled=0 < n < ms, rank_deficient=(0 < rank < T and n > 0),
                             poorly_conditioned=(rank == T and cond > COND_WARN), directly_solved=fb == 0,
                             regularized=reg > 0, pooled_fallback=fb in (1, 2, 3), bilinear_fallback=fb == 4,
                             direct_eligible=bool(n >= ms and rank == T and cond <= COND_WARN),
                             coeff_sum=float(w.sum()), coeff_max_abs=float(np.abs(w).max()), l1=float(np.abs(w).sum()),
                             l2=float(np.sqrt((w ** 2).sum())), positive_sum=float(w[w > 0].sum()),
                             negative_sum=float(w[w < 0].sum()), constant_input_response=float(w.sum()),
                             train_residual=float(st["residual"][h, p])))
    return rows
