"""Tests for tools/dataset/budget.py"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest


def test_reserve_and_release(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetManager

    bm = BudgetManager(max_bytes=10_000, reserve_bytes=0, root_path=tmp_path)
    assert bm.available() > 0
    with bm.reserve(100, label="test"):
        # Inside the context manager the reservation is held
        pass
    # After release, available should be restored


def test_budget_exceeded(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetExceeded, BudgetManager

    bm = BudgetManager(max_bytes=1000, reserve_bytes=0, root_path=tmp_path)
    # Requesting more than the budget should raise
    with pytest.raises(BudgetExceeded):
        with bm.reserve(2000, label="too big"):
            pass


def test_reserve_respects_working_reserve(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetExceeded, BudgetManager

    # 1000 max, 500 reserve → effective capacity 500
    bm = BudgetManager(max_bytes=1000, reserve_bytes=500, root_path=tmp_path)
    # Requesting anything that would exceed 500 (with overhead) should fail
    with pytest.raises(BudgetExceeded):
        with bm.reserve(600):
            pass


def test_overhead_applied(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetExceeded, BudgetManager

    # 1000 max, 0 reserve, overhead 1.05 → effective 952 bytes for a 1000-byte request
    bm = BudgetManager(max_bytes=1000, reserve_bytes=0, root_path=tmp_path)
    # 950 * 1.05 = 997.5 → fits
    with bm.reserve(950):
        pass
    # 960 * 1.05 = 1008 → exceeds
    with pytest.raises(BudgetExceeded):
        with bm.reserve(960):
            pass


def test_concurrent_reservations_are_serialised(tmp_path: Path) -> None:
    """Two threads competing for the same budget should not both succeed when total exceeds cap."""
    from tools.dataset.budget import BudgetExceeded, BudgetManager

    bm = BudgetManager(max_bytes=1000, reserve_bytes=0, root_path=tmp_path)
    # Each request is 600 bytes → 600 * 1.05 = 630; two would total 1260 > 1000
    errors: list[Exception] = []
    successes: list[int] = []
    barrier = threading.Barrier(2)

    def try_reserve(tid: int) -> None:
        barrier.wait()
        try:
            with bm.reserve(600, label=f"thread-{tid}"):
                successes.append(tid)
                # hold for a moment so the other thread sees contention
                import time; time.sleep(0.01)
        except BudgetExceeded as e:
            errors.append(e)

    threads = [threading.Thread(target=try_reserve, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Exactly one thread should succeed; exactly one should be rejected
    assert len(successes) + len(errors) == 2
    assert len(successes) == 1
    assert len(errors) == 1


def test_current_usage_counts_files(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetManager

    bm = BudgetManager(max_bytes=10_000_000, reserve_bytes=0, root_path=tmp_path)
    initial = bm.current_usage()

    # Write a known file
    f = tmp_path / "test.bin"
    f.write_bytes(b"X" * 1000)

    usage = bm.current_usage()
    assert usage >= initial + 1000


def test_available_capacity(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetManager

    bm = BudgetManager(max_bytes=5000, reserve_bytes=1000, root_path=tmp_path)
    cap = bm.available_capacity()
    assert cap == 4000


def test_budget_exceeded_message(tmp_path: Path) -> None:
    from tools.dataset.budget import BudgetExceeded, BudgetManager

    bm = BudgetManager(max_bytes=100, reserve_bytes=0, root_path=tmp_path)
    with pytest.raises(BudgetExceeded) as exc_info:
        with bm.reserve(200, label="myfile"):
            pass
    assert "myfile" in str(exc_info.value)
    assert "200" in str(exc_info.value) or "210" in str(exc_info.value)
