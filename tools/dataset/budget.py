"""Thread-safe storage budget manager (Phase 9.5)."""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path


class BudgetExceeded(Exception):
    """Raised when a reservation would exceed the available storage budget."""

    def __init__(self, requested: int, available: int, label: str = "") -> None:
        self.requested = requested
        self.available = available
        self.label = label
        desc = f" [{label}]" if label else ""
        super().__init__(
            f"Budget exceeded{desc}: requested {requested:,} bytes but only {available:,} available"
        )


class BudgetManager:
    """Thread-safe storage budget manager with reservation support.

    Args:
        max_bytes: Hard ceiling on total storage consumption.
        reserve_bytes: Bytes to hold in reserve (working space buffer).
        root_path: Directory root to scan for current disk usage.
    """

    # Filesystem overhead multiplier: account for inodes, block rounding, etc.
    OVERHEAD = 1.05

    def __init__(self, max_bytes: int, reserve_bytes: int, root_path: str | Path) -> None:
        self._max_bytes = max_bytes
        self._reserve_bytes = reserve_bytes
        self._root_path = Path(root_path)
        self._lock = threading.Lock()
        self._reserved: int = 0  # bytes currently reserved but not yet committed

    # ------------------------------------------------------------------ public API

    @contextmanager
    def reserve(self, n_bytes: int, label: str = ""):
        """Context manager that reserves n_bytes for the duration of the block.

        Raises BudgetExceeded if the reservation cannot be satisfied.
        The reservation is released automatically on exit (committed or not).
        """
        effective = int(n_bytes * self.OVERHEAD)
        with self._lock:
            avail = self._available_locked()
            if self._reserved + effective > avail:
                raise BudgetExceeded(effective, avail - self._reserved, label)
            self._reserved += effective
        try:
            yield
        finally:
            self.release(effective)

    def release(self, n_bytes: int) -> None:
        """Release a previously reserved amount (called automatically by the context manager)."""
        with self._lock:
            self._reserved = max(0, self._reserved - n_bytes)

    def commit(self, n_bytes: int) -> None:
        """Confirm that n_bytes have actually been written to disk.

        This does NOT deduct from reservations — the caller is expected to have
        held a reservation via ``reserve()`` while performing the write.  This
        method is a no-op hook for auditing; actual usage is re-measured by
        ``current_usage()``.
        """
        # No-op in this implementation: current_usage() scans the filesystem.
        pass

    def current_usage(self) -> int:
        """Return total bytes currently stored under root_path (actual disk scan)."""
        total = 0
        try:
            for dirpath, _dirnames, filenames in os.walk(self._root_path):
                for fname in filenames:
                    try:
                        total += os.path.getsize(os.path.join(dirpath, fname))
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    def available(self) -> int:
        """Return bytes available for new content (accounting for reserve and current usage)."""
        with self._lock:
            return self._available_locked()

    def available_capacity(self) -> int:
        """Return total capacity minus reserve (ignores current reservations and usage)."""
        return max(0, self._max_bytes - self._reserve_bytes)

    # ------------------------------------------------------------------ internals

    def _available_locked(self) -> int:
        """Must be called with self._lock held."""
        used = self.current_usage()
        capacity = max(0, self._max_bytes - self._reserve_bytes)
        return max(0, capacity - used)
