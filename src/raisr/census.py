"""Census Transform descriptors and census-based blending.

Bit i (value 1<<i), neighbors in raster order around the center C:
    b0 b1 b2
    b3 C  b4
    b5 b6 b7
bit = 1 iff neighbor > center + threshold. Clamp-to-edge boundaries.

Structure weight (paper IV-D scheme 1, mapping is an implementation decision):
  the 8 bits form a circular ring (b0 b1 b2 b4 b7 b6 b5 b3). LCC = length of the
  smallest run of equal bits on the ring; 0 if the ring has a single run (flat).
  weight = min(LCC, lcc_saturation) / lcc_saturation  -> weight of FILTERED output.
Hamming weight (scheme 2): d = popcount(CT(initial) ^ CT(filtered));
  weight = clip(1 - d / hamming_max, 0, 1) -> weight of FILTERED output
  (large structural change -> fall back to the initial interpolation).
"""
from __future__ import annotations

import numpy as np

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
RING = [0, 1, 2, 4, 7, 6, 5, 3]  # bit indices in circular order


def _popcount_table() -> np.ndarray:
    return np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _lcc_of(desc: int) -> int:
    ring = [(desc >> b) & 1 for b in RING]
    runs, cur = [], 1
    # rotate so the sequence starts at a run boundary
    start = next((i for i in range(8) if ring[i] != ring[i - 1]), None)
    if start is None:
        return 0
    seq = ring[start:] + ring[:start]
    for a, b in zip(seq, seq[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return min(runs)


POPCOUNT = _popcount_table()
LCC_TABLE = np.array([_lcc_of(i) for i in range(256)], dtype=np.uint8)


def census_transform(img: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    p = np.pad(a, 1, mode="edge")
    desc = np.zeros((h, w), dtype=np.uint8)
    for i, (dy, dx) in enumerate(OFFSETS):
        nb = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        desc |= ((nb > a + threshold).astype(np.uint8) << i)
    return desc


def hamming_distance(d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
    return POPCOUNT[np.bitwise_xor(d0, d1)]


def structure_weight(init: np.ndarray, threshold: float, lcc_saturation: int) -> np.ndarray:
    lcc = LCC_TABLE[census_transform(init, threshold)].astype(np.float64)
    return np.minimum(lcc, lcc_saturation) / lcc_saturation


def hamming_weight(init: np.ndarray, filtered: np.ndarray, threshold: float, hamming_max: int) -> np.ndarray:
    d = hamming_distance(census_transform(init, threshold), census_transform(filtered, threshold))
    return np.clip(1.0 - d.astype(np.float64) / hamming_max, 0.0, 1.0)


def blend(init: np.ndarray, filtered: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """weight = share of the filtered output; out = init + w * (filtered - init)."""
    return init + weight * (filtered - init)
