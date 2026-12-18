"""Tests for tools/dataset/sampling.py"""
from __future__ import annotations

import pytest


def _make_records(n: int, prefix: str = "img") -> list[dict]:
    return [{"sample_id": f"{prefix}_{i:04d}", "data": i} for i in range(n)]


class TestDeterministicSample:
    def test_same_seed_same_output(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        records = _make_records(100)
        a = deterministic_sample(records, 20, seed=42)
        b = deterministic_sample(records, 20, seed=42)
        assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]

    def test_different_seed_different_output(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        records = _make_records(100)
        a = deterministic_sample(records, 20, seed=42)
        b = deterministic_sample(records, 20, seed=99)
        assert [r["sample_id"] for r in a] != [r["sample_id"] for r in b]

    def test_returns_n_records(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        records = _make_records(50)
        result = deterministic_sample(records, 15, seed=1)
        assert len(result) == 15

    def test_returns_fewer_when_candidates_smaller(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        records = _make_records(5)
        result = deterministic_sample(records, 20, seed=1)
        assert len(result) == 5

    def test_zero_n_returns_empty(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        records = _make_records(50)
        result = deterministic_sample(records, 0, seed=1)
        assert result == []

    def test_no_python_hash_dependence(self) -> None:
        """Order must be stable across Python invocations (not rely on built-in hash)."""
        from tools.dataset.sampling import stable_key

        # The stable_key function uses SHA-256 so is deterministic across processes
        key = stable_key("hello")
        assert len(key) == 64  # SHA-256 hex digest
        assert key == stable_key("hello")

    def test_empty_candidates(self) -> None:
        from tools.dataset.sampling import deterministic_sample

        assert deterministic_sample([], 10, seed=42) == []


class TestAllocateQuotas:
    def test_sums_to_total(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        quotas = allocate_quotas(100, {"a": 0.4, "b": 0.3, "c": 0.3})
        assert sum(quotas.values()) == 100

    def test_proportional(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        quotas = allocate_quotas(10, {"a": 1.0, "b": 0.0})
        assert quotas["a"] == 10
        assert quotas["b"] == 0

    def test_equal_split(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        quotas = allocate_quotas(9, {"x": 1, "y": 1, "z": 1})
        assert sum(quotas.values()) == 9
        for v in quotas.values():
            assert v in (3,)  # equal split

    def test_odd_total(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        quotas = allocate_quotas(7, {"a": 0.5, "b": 0.5})
        assert sum(quotas.values()) == 7

    def test_empty_raises(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        with pytest.raises((ValueError, ZeroDivisionError)):
            allocate_quotas(10, {})

    def test_zero_ratio_sum_raises(self) -> None:
        from tools.dataset.sampling import allocate_quotas

        with pytest.raises(ValueError):
            allocate_quotas(10, {"a": 0.0})


class TestGameIRSequenceSample:
    def _make_frames(self, n_sequences: int, frames_per: int) -> list[dict]:
        frames = []
        for s in range(n_sequences):
            for f in range(frames_per):
                frames.append({
                    "sample_id": f"seq{s:02d}_frame{f:03d}",
                    "sequence_id": f"seq{s:02d}",
                    "frame_id": f"frame{f:03d}",
                })
        return frames

    def test_respects_max_per_sequence(self) -> None:
        from tools.dataset.sampling import gameir_sequence_sample

        frames = self._make_frames(5, 100)
        result = gameir_sequence_sample(frames, max_per_sequence=3, temporal_spacing=10, seed=42)
        # At most 3 frames per sequence, 5 sequences
        assert len(result) <= 5 * 3

    def test_temporal_spacing_applied(self) -> None:
        from tools.dataset.sampling import gameir_sequence_sample

        # Single sequence, 10 frames, spacing=3 → frames at indices 0,3,6,9
        frames = self._make_frames(1, 10)
        result = gameir_sequence_sample(frames, max_per_sequence=100, temporal_spacing=3, seed=42)
        # Should have ceil(10/3) = 4 frames from indices 0,3,6,9
        assert len(result) == 4

    def test_deterministic(self) -> None:
        from tools.dataset.sampling import gameir_sequence_sample

        frames = self._make_frames(3, 50)
        a = gameir_sequence_sample(frames, max_per_sequence=5, temporal_spacing=5, seed=7)
        b = gameir_sequence_sample(frames, max_per_sequence=5, temporal_spacing=5, seed=7)
        assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]
