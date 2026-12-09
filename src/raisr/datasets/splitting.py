"""Group-aware splitting (BEFORE augmentation or patch extraction) and nested training subsets."""
from __future__ import annotations

import numpy as np

from .manifest import Manifest


def _group_key(r: dict) -> str:
    return r.get("sequence_id") or r.get("scene_id") or r["source_group"]


def assign_splits(m: Manifest, val_fraction: float, test_fraction: float, seed: int,
                  respect_existing: bool = True) -> Manifest:
    """All records of one group (source image / scene / sequence) land in the same split. Records that already carry
    a split (e.g. DIV2K train/valid, external benchmarks = test) keep it; a group with mixed prior splits is an error
    that validation reports as leakage."""
    groups: dict[str, list[dict]] = {}
    for r in m.records:
        groups.setdefault(_group_key(r), []).append(r)
    order = sorted(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(order))
    n = len(order)
    n_test, n_val = int(round(n * test_fraction)), int(round(n * val_fraction))
    new = []
    for rank, pi in enumerate(perm):
        g = order[pi]
        sp = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
        for r in groups[g]:
            keep = respect_existing and r["split"] in ("train", "val", "test") and r["split"] != ""
            new.append(dict(r, split=r["split"] if keep else sp))
    return Manifest(new, m.root, m.header)


def nested_subsets(ids: list[str], sizes: list[int], seed: int) -> dict[int, list[str]]:
    """Nested learning-curve subsets: subset(n1) is a prefix of subset(n2) for n1 < n2 (one seeded permutation)."""
    order = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(order))
    shuffled = [order[i] for i in perm]
    if any(s > len(ids) or s < 1 for s in sizes):
        raise ValueError(f"subset sizes must be in [1, {len(ids)}]")
    return {s: sorted(shuffled[:s]) for s in sorted(sizes)}
