"""Deterministic, reproducible sampling utilities (Phase 9.5).

All sampling uses SHA-256-based stable ordering so that results are identical
across Python versions, platforms, and processes (unlike Python's hash()).
"""
from __future__ import annotations

import hashlib
import math
from typing import Sequence


def stable_key(identifier: str) -> str:
    """Return a stable hex digest for ordering — never use Python hash()."""
    return hashlib.sha256(identifier.encode("utf-8")).hexdigest()


def sample_sort_key(sample_id: str, seed: int) -> str:
    """Return the deterministic sort key used by deterministic_sample."""
    combined = str(seed) + ":" + sample_id
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def deterministic_sample(candidates: list[dict], n: int, seed: int, id_field: str = "sample_id") -> list[dict]:
    """Select n records from candidates using stable hash-based ordering.

    The seed is mixed into the hash so different seeds produce different orderings
    while remaining fully deterministic (same seed → same output on any machine).

    Args:
        candidates: List of record dicts.
        n: Number of records to select.
        seed: Integer seed mixed into the ordering key.
        id_field: Name of the identifier field in each record.

    Returns:
        A list of n records (or fewer if candidates has fewer than n).
    """
    if n <= 0:
        return []
    seed_str = str(seed)

    def sort_key(rec: dict) -> str:
        ident = str(rec.get(id_field, id(rec)))
        combined = seed_str + ":" + ident
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    ordered = sorted(candidates, key=sort_key)
    return ordered[:n]


def allocate_quotas(total: int, source_ratios: dict[str, float]) -> dict[str, int]:
    """Allocate integer quotas summing to total, proportional to source_ratios.

    Uses largest-remainder (Hamilton) method to ensure sum == total.

    Args:
        total: Total number of samples to allocate.
        source_ratios: Dict mapping source name → relative ratio (need not sum to 1).

    Returns:
        Dict mapping source name → integer quota.
    """
    if not source_ratios:
        raise ValueError("source_ratios must not be empty")
    ratio_sum = sum(source_ratios.values())
    if ratio_sum <= 0:
        raise ValueError("source_ratios must have positive sum")

    # Exact fractional quotas
    exact: dict[str, float] = {s: (r / ratio_sum) * total for s, r in source_ratios.items()}

    # Floor allocation
    floors: dict[str, int] = {s: int(math.floor(v)) for s, v in exact.items()}
    remainder = total - sum(floors.values())

    # Distribute remainder by largest fractional part (stable tie-break by name)
    fractional = sorted(
        ((v - math.floor(v), s) for s, v in exact.items()),
        key=lambda x: (-x[0], x[1]),
    )
    for i in range(remainder):
        s = fractional[i][1]
        floors[s] += 1

    return floors


def gameir_sequence_sample(
    frames: list[dict],
    max_per_sequence: int,
    temporal_spacing: int,
    seed: int,
    sequence_field: str = "sequence_id",
    frame_field: str = "frame_id",
) -> list[dict]:
    """Sample frames from GameIR sequences with temporal spacing constraints.

    Within each sequence, frames are sorted by frame_id and sampled at regular
    intervals (temporal_spacing).  If more frames are available than
    max_per_sequence, the starting offset within the sequence is chosen
    deterministically from the seed.

    Args:
        frames: List of frame records; each must have sequence_field and frame_field.
        max_per_sequence: Maximum frames to include from one sequence.
        temporal_spacing: Minimum frame distance between selected frames.
        seed: Deterministic seed for start-offset selection.
        sequence_field: Record key identifying the sequence.
        frame_field: Record key identifying the frame within the sequence.

    Returns:
        Sampled frame records.
    """
    # Group by sequence
    sequences: dict[str, list[dict]] = {}
    for f in frames:
        seq = str(f.get(sequence_field, ""))
        sequences.setdefault(seq, []).append(f)

    result: list[dict] = []
    for seq_id in sorted(sequences):
        seq_frames = sorted(sequences[seq_id], key=lambda f: str(f.get(frame_field, "")))
        # Build spaced indices
        spaced = list(range(0, len(seq_frames), max(1, temporal_spacing)))
        if len(spaced) <= max_per_sequence:
            result.extend(seq_frames[i] for i in spaced)
        else:
            # Deterministic start offset
            offset_key = hashlib.sha256(f"{seed}:{seq_id}".encode()).hexdigest()
            offset = int(offset_key[:8], 16) % (len(spaced) - max_per_sequence + 1)
            selected_indices = spaced[offset: offset + max_per_sequence]
            result.extend(seq_frames[i] for i in selected_indices)

    return result
