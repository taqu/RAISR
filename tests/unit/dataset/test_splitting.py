"""Tests for tools/dataset/splitting.py"""
from __future__ import annotations

import pytest


def _make_records(n: int, group_prefix: str = "g", split: str | None = None) -> list[dict]:
    return [
        {
            "sample_id": f"img_{i:04d}",
            "group_id": f"{group_prefix}_{i // 3}",  # 3 images per group
            "source_split": split,
        }
        for i in range(n)
    ]


class TestAssignSplits:
    def test_all_records_assigned(self) -> None:
        from tools.dataset.splitting import assign_splits

        records = _make_records(30)
        out = assign_splits(records, 0.8, 0.1, 0.1, seed=42)
        assert len(out) == 30
        for r in out:
            assert r["split"] in ("train", "val", "test")

    def test_groups_stay_together(self) -> None:
        """All members of a group must land in the same split."""
        from tools.dataset.splitting import assign_splits

        records = _make_records(30)
        out = assign_splits(records, 0.8, 0.1, 0.1, seed=42)
        groups: dict[str, set[str]] = {}
        for r in out:
            groups.setdefault(r["group_id"], set()).add(r["split"])
        for gk, splits in groups.items():
            assert len(splits) == 1, f"Group {gk!r} spans splits: {splits}"

    def test_fractions_approximately_respected(self) -> None:
        from tools.dataset.splitting import assign_splits

        records = _make_records(90)
        out = assign_splits(records, 0.8, 0.1, 0.1, seed=42)
        n_train = sum(1 for r in out if r["split"] == "train")
        n_val = sum(1 for r in out if r["split"] == "val")
        n_test = sum(1 for r in out if r["split"] == "test")
        # With 30 groups of 3 images, group-level splits should be ~24/3/3
        assert n_train > n_val
        assert n_train > n_test
        assert n_train + n_val + n_test == 90

    def test_deterministic(self) -> None:
        from tools.dataset.splitting import assign_splits

        records = _make_records(60)
        a = assign_splits(records, 0.8, 0.1, 0.1, seed=99)
        b = assign_splits(records, 0.8, 0.1, 0.1, seed=99)
        assert [r["split"] for r in a] == [r["split"] for r in b]

    def test_different_seed_different_assignment(self) -> None:
        from tools.dataset.splitting import assign_splits

        records = _make_records(90)
        a = assign_splits(records, 0.8, 0.1, 0.1, seed=1)
        b = assign_splits(records, 0.8, 0.1, 0.1, seed=2)
        # Very likely to differ with 30 groups
        assert [r["split"] for r in a] != [r["split"] for r in b]

    def test_respect_official_splits(self) -> None:
        """Records with official upstream splits should keep them."""
        from tools.dataset.splitting import assign_splits

        records = [
            {"sample_id": "a", "group_id": "g1", "source_split": "train"},
            {"sample_id": "b", "group_id": "g2", "source_split": "test"},
            {"sample_id": "c", "group_id": "g3", "source_split": None},
        ]
        out = assign_splits(records, 0.8, 0.1, 0.1, seed=42, respect_official=True)
        by_id = {r["sample_id"]: r["split"] for r in out}
        assert by_id["a"] == "train"
        assert by_id["b"] == "test"
        # c should be assigned something
        assert by_id["c"] in ("train", "val", "test")

    def test_fractions_must_sum_to_one(self) -> None:
        from tools.dataset.splitting import assign_splits

        with pytest.raises(ValueError, match="sum"):
            assign_splits([], 0.5, 0.3, 0.3, seed=42)

    def test_no_leakage_between_splits(self) -> None:
        """Verify group isolation across all split pairs."""
        from tools.dataset.splitting import assign_splits

        records = _make_records(120)
        out = assign_splits(records, 0.7, 0.15, 0.15, seed=7)

        # Build {group: set_of_splits}
        from collections import defaultdict
        group_splits: dict = defaultdict(set)
        for r in out:
            group_splits[r["group_id"]].add(r["split"])

        for gk, splits in group_splits.items():
            assert len(splits) == 1, f"Leakage: group {gk!r} in splits {splits}"
