"""SQLite-backed resumable construction state (Phase 9.5)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class Status(str, Enum):
    PENDING = "PENDING"
    DOWNLOADING = "DOWNLOADING"
    VALIDATED = "VALIDATED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS samples (
    sample_id       TEXT PRIMARY KEY,
    source          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'PENDING',
    local_path      TEXT,
    file_sha256     TEXT,
    split           TEXT,
    metadata_json   TEXT
);

CREATE INDEX IF NOT EXISTS idx_samples_source_status ON samples (source, status);

CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    message         TEXT
);
"""


class ConstructionState:
    """SQLite-backed mutable state for dataset build progress.

    Uses WAL mode for concurrent read access from multiple threads.  All writes
    are serialised via an internal lock.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(Path(db_path))
        self._lock = threading.Lock()
        self._init_db()

    # ------------------------------------------------------------------ setup

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------ writes

    def add_candidate(self, sample_id: str, source: str, metadata: dict) -> None:
        """Add a candidate sample in PENDING state (idempotent: ignored if already exists)."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR IGNORE INTO samples (sample_id, source, status, metadata_json) VALUES (?,?,?,?)",
                    (sample_id, source, Status.PENDING.value, json.dumps(metadata, default=str)),
                )
                conn.commit()
            finally:
                conn.close()

    def update_status(self, sample_id: str, status: Status, **fields) -> None:
        """Update sample status and optional fields (local_path, file_sha256, split)."""
        allowed = {"local_path", "file_sha256", "split", "metadata_json"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        updates["status"] = status.value
        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [sample_id]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(f"UPDATE samples SET {set_clause} WHERE sample_id = ?", values)
                conn.commit()
            finally:
                conn.close()

    def recover_stale_downloading(self) -> int:
        """Reset any DOWNLOADING samples back to PENDING (left by a crashed prior run).

        Returns the number of samples recovered.
        """
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    "UPDATE samples SET status = ? WHERE status = ?",
                    (Status.PENDING.value, Status.DOWNLOADING.value),
                )
                conn.commit()
                n = cur.rowcount
            finally:
                conn.close()
        if n > 0:
            import logging
            logging.getLogger(__name__).info("Recovered %d stale DOWNLOADING samples to PENDING", n)
        return n

    def count_by_status(self, source: str, status: Status) -> int:
        """Return count of samples for a source with the given status."""
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT COUNT(*) as n FROM samples WHERE source = ? AND status = ?",
                (source, status.value),
            ).fetchone()
            return row["n"] if row else 0
        finally:
            conn.close()

    def log_event(self, event_type: str, message: str) -> None:
        """Append an event to the events log."""
        ts = datetime.now(timezone.utc).isoformat()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO events (timestamp, event_type, message) VALUES (?,?,?)",
                    (ts, event_type, message),
                )
                conn.commit()
            finally:
                conn.close()

    # ------------------------------------------------------------------ reads

    def get_pending(self, source: str, limit: int = 0) -> list[dict]:
        """Return PENDING samples for a source, up to limit (0 = all)."""
        return self._get_by_status(source, Status.PENDING, limit)

    def get_validated(self, source: str) -> list[dict]:
        """Return all VALIDATED samples for a source."""
        return self._get_by_status(source, Status.VALIDATED)

    def get_failed(self, source: str) -> list[dict]:
        """Return all FAILED samples for a source."""
        return self._get_by_status(source, Status.FAILED)

    def _get_by_status(self, source: str, status: Status, limit: int = 0) -> list[dict]:
        q = "SELECT * FROM samples WHERE source = ? AND status = ?"
        params: list[Any] = [source, status.value]
        if limit > 0:
            q += " LIMIT ?"
            params.append(limit)
        conn = self._connect()
        try:
            rows = conn.execute(q, params).fetchall()
            return [self._row_to_dict(r) for r in rows]
        finally:
            conn.close()

    def summary(self) -> dict:
        """Return counts per source and status."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT source, status, COUNT(*) as n FROM samples GROUP BY source, status"
            ).fetchall()
        finally:
            conn.close()
        result: dict[str, dict[str, int]] = {}
        for row in rows:
            src = row["source"]
            st = row["status"]
            if src not in result:
                result[src] = {}
            result[src][st] = row["n"]
        return result

    def get_all_validated(self) -> list[dict]:
        """Return all VALIDATED samples across all sources."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM samples WHERE status = ?", (Status.VALIDATED.value,)
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]
        finally:
            conn.close()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        if d.get("metadata_json"):
            try:
                d["metadata"] = json.loads(d["metadata_json"])
            except (json.JSONDecodeError, TypeError):
                d["metadata"] = {}
        else:
            d["metadata"] = {}
        return d
