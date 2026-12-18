"""Duplicate detection for the dataset pipeline (Phase 9.5).

Operates on a list of candidate records, NOT on the full upstream millions.
Distinct from src/raisr/datasets/deduplication.py which works on Phase 2 manifests.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import NamedTuple

try:
    from PIL import Image
    import numpy as np
except ImportError as e:
    raise ImportError("Pillow and numpy are required") from e


# ------------------------------------------------------------------ perceptual hash

def compute_phash(path: str | Path, hash_size: int = 8) -> int:
    """Compute a DCT-based perceptual hash (pHash) of an image.

    Returns a 64-bit integer (for hash_size=8).  Images that look visually
    similar (regardless of minor edits, resizing, or compression) will have
    similar hashes with low Hamming distance.

    Algorithm:
        1. Convert to greyscale, resize to (hash_size*4) x (hash_size*4).
        2. Apply 2D DCT.
        3. Take the top-left hash_size x hash_size DCT coefficients (excluding DC).
        4. Threshold at the median → bit string → integer.
    """
    path = Path(path)
    large = hash_size * 4
    with Image.open(path) as im:
        grey = im.convert("L").resize((large, large), Image.LANCZOS)
    pixels = np.asarray(grey, dtype=np.float64)

    # Compute 2D DCT via separable 1D DCTs
    dct_rows = _dct2d(pixels)
    low_freq = dct_rows[:hash_size, :hash_size]

    # Exclude the DC component (position [0,0]) for thresholding
    flat = low_freq.flatten()[1:]
    median = np.median(flat)
    bits = (flat > median).astype(np.uint8)

    # Convert to integer (bit 0 = most significant)
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def _dct2d(a: np.ndarray) -> np.ndarray:
    """2D DCT-II via separable row-then-column 1D DCT."""
    return _dct1d(_dct1d(a, axis=1), axis=0)


def _dct1d(a: np.ndarray, axis: int) -> np.ndarray:
    """Ortho-normalized DCT-II along the given axis using numpy."""
    n = a.shape[axis]
    # Build DCT-II matrix
    idx = np.arange(n)
    k = idx[:, None]  # (n,1)
    freqs = np.cos(math.pi * k * (2 * idx + 1) / (2 * n))  # (n,n)
    # Ortho normalization
    freqs[0] /= math.sqrt(n)
    freqs[1:] /= math.sqrt(n / 2)
    if axis == 0:
        return freqs @ a
    return a @ freqs.T


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


# ------------------------------------------------------------------ duplicate finding

class DuplicatePair(NamedTuple):
    kept_id: str
    dup_id: str
    reason: str  # 'file_sha256' | 'pixel_hash' | 'phash'
    distance: int  # 0 for exact matches


def find_exact_duplicates(
    records: list[dict],
    id_field: str = "sample_id",
    sha256_field: str = "file_sha256",
    pixel_field: str = "decoded_pixel_hash",
) -> list[DuplicatePair]:
    """Identify exact (file-level and pixel-level) duplicates.

    Records are expected to already have their hash fields populated.
    Within a duplicate group, the first record by id (lexicographic) is kept.

    Returns list of (kept_id, dup_id, reason) pairs.
    """
    pairs: list[DuplicatePair] = []

    for field, reason in [(sha256_field, "file_sha256"), (pixel_field, "pixel_hash")]:
        groups: dict[str, list[str]] = {}
        for r in records:
            val = r.get(field)
            if not val:
                continue
            groups.setdefault(val, []).append(str(r[id_field]))

        for group_ids in groups.values():
            if len(group_ids) < 2:
                continue
            sorted_ids = sorted(group_ids)
            kept = sorted_ids[0]
            for dup in sorted_ids[1:]:
                pairs.append(DuplicatePair(kept_id=kept, dup_id=dup, reason=reason, distance=0))

    return pairs


def find_near_duplicates(
    records: list[dict],
    threshold: int = 10,
    id_field: str = "sample_id",
    phash_field: str = "phash",
) -> list[tuple[str, str, int]]:
    """Find near-duplicate pairs within the candidate population using pHash.

    Only compares within the provided records list (not upstream millions).

    Args:
        records: Candidate records with phash_field populated (integer phash).
        threshold: Maximum Hamming distance to consider near-duplicate.
        id_field: Record field for the identifier.
        phash_field: Record field for the perceptual hash integer.

    Returns:
        List of (id1, id2, hamming_distance) sorted by ascending distance.
    """
    hashed = [
        (str(r[id_field]), int(r[phash_field]))
        for r in records
        if r.get(phash_field) is not None
    ]
    if not hashed:
        return []

    hashed.sort(key=lambda x: x[0])
    result: list[tuple[str, str, int]] = []
    n = len(hashed)
    for i in range(n):
        id_a, hash_a = hashed[i]
        for j in range(i + 1, n):
            id_b, hash_b = hashed[j]
            dist = _hamming(hash_a, hash_b)
            if dist <= threshold:
                result.append((id_a, id_b, dist))

    result.sort(key=lambda x: x[2])
    return result
