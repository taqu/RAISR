"""Group-aware split assignment for the Phase 9.5 Parquet manifest.

Distinct from src/raisr/datasets/splitting.py which operates on Phase 2 Manifest objects.
This module works directly on SampleRecord-like dicts.
"""
from __future__ import annotations

import numpy as np


def assign_splits(
    records: list[dict],
    training_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
    respect_official: bool = True,
    group_field: str = "group_id",
    official_split_field: str = "source_split",
    split_field: str = "split",
) -> list[dict]:
    """Assign train/val/test splits to records while keeping groups together.

    Groups are defined by group_field (falling back to scene_id, sequence_id,
    then sample_id).  When respect_official is True, records that already carry
    an official upstream split are assigned to the matching local split.

    Args:
        records: List of record dicts.
        training_frac: Fraction for training split.
        val_frac: Fraction for validation split.
        test_frac: Fraction for test split.
        seed: Numpy RNG seed for deterministic shuffling.
        respect_official: If True, honor upstream train/val/test designations.
        group_field: Primary grouping key.
        official_split_field: Field carrying the upstream split name.
        split_field: Output field name to write the assigned split.

    Returns:
        New list of records with split_field set.
    """
    total = training_frac + val_frac + test_frac
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split fractions must sum to 1.0, got {total}")

    def _group_key(r: dict) -> str:
        return (
            r.get(group_field)
            or r.get("scene_id")
            or r.get("sequence_id")
            or r.get("sample_id", str(id(r)))
        )

    def _official_split(r: dict) -> str | None:
        """Map upstream split names to local split names."""
        s = r.get(official_split_field, "")
        if not s:
            return None
        s = str(s).lower()
        if s in ("train", "training"):
            return "train"
        if s in ("val", "valid", "validation"):
            return "val"
        if s in ("test", "evaluation"):
            return "test"
        return None

    # Build groups
    groups: dict[str, list[dict]] = {}
    for r in records:
        gk = _group_key(r)
        groups.setdefault(gk, []).append(r)

    # If respecting official splits, partition groups by dominant official split
    official_groups: dict[str, str] = {}
    free_groups: list[str] = []

    if respect_official:
        for gk, grecs in groups.items():
            official = [_official_split(r) for r in grecs]
            official_set = set(o for o in official if o)
            if len(official_set) == 1:
                official_groups[gk] = official_set.pop()
            else:
                free_groups.append(gk)
    else:
        free_groups = list(groups.keys())

    # Sort free groups for determinism, then shuffle with RNG
    free_groups_sorted = sorted(free_groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(free_groups_sorted))
    shuffled = [free_groups_sorted[i] for i in perm]

    n = len(shuffled)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))

    assigned: dict[str, str] = {}
    for rank, gk in enumerate(shuffled):
        if rank < n_test:
            sp = "test"
        elif rank < n_test + n_val:
            sp = "val"
        else:
            sp = "train"
        assigned[gk] = sp

    # Build output records
    out: list[dict] = []
    for r in records:
        gk = _group_key(r)
        if gk in official_groups:
            sp = official_groups[gk]
        else:
            sp = assigned.get(gk, "train")
        out.append({**r, split_field: sp})

    return out
