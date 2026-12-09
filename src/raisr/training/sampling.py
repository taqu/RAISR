"""Training-sample selection (spec 11.1): all_valid | uniform_random | stratified_hash | stratified_strength.

Every selection returns positions AND importance weights. weighting='none' -> all weights 1 (the stratified modes then
deliberately emphasise rare buckets and change the objective: documented, never silent). weighting='preserve' ->
weight 1/p so the weighted normal equations estimate the ORIGINAL (all_valid) objective."""
from __future__ import annotations

import numpy as np

from ..patches import select_pixels


def strata_map(mode: str, hash_map: np.ndarray, feats: dict) -> np.ndarray:
    """(H, W) integer stratum id per LR pixel."""
    h = hash_map if hash_map.ndim == 2 else hash_map[..., 0]
    if mode == "stratified_hash":
        return h
    sb = np.asarray(feats["strength_bin"])
    return sb if sb.shape == h.shape else sb[0::2, 0::2]


def select_samples(cfg, hash_map: np.ndarray, feats: dict, h: int, w: int, rng):
    """-> (ys, xs, weights|None, n_valid)."""
    t, sp = cfg.train, cfg.sampling
    if sp.mode in ("all_valid", "uniform_random"):
        ys, xs, n_valid = select_pixels(h, w, cfg.margin, t.max_pixels_per_image, rng)
        return ys, xs, None, n_valid
    ys, xs, n_valid = select_pixels(h, w, cfg.margin, 0, rng)
    if ys.size == 0:
        return ys, xs, None, n_valid
    strata = strata_map(sp.mode, hash_map, feats)[ys, xs]
    ids, inv, counts = np.unique(strata, return_inverse=True, return_counts=True)
    k = sp.samples_per_stratum or max(1, (t.max_pixels_per_image or ys.size) // max(len(ids), 1))
    keep_mask = np.zeros(ys.size, bool)
    p_of = np.minimum(1.0, k / counts)
    for s in range(len(ids)):
        members = np.flatnonzero(inv == s)
        if members.size > k:
            members = rng.choice(members, size=k, replace=False)
        keep_mask[members] = True
    sel = np.flatnonzero(keep_mask)
    weights = (1.0 / p_of[inv[sel]]) if sp.weighting == "preserve" else None
    return ys[sel], xs[sel], weights, n_valid
