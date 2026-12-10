"""H1: direct angle-bin classification from the doubled-angle direction (x, y) = (A - C, 2B). No atan2, no continuous angle.

Reference: theta = 0.5*atan2(y, x) wrapped to [0, pi); bin = min(int(theta/pi*N), N-1).  With phi = atan2(y, x) in (-pi, pi] the bin is
floor(phi / (2 pi/N)) for phi >= 0 and floor((phi + 2 pi) / (2 pi/N)) for phi < 0 (half-open sectors, lower edge inclusive).  Sector
boundaries for N = 8 are x = 0, y = 0 and |x| = |y|, all decidable with sign tests and ONE magnitude comparison; every comparison is
exact in any IEEE precision (no rounding enters the decision once x and y are given).
"""
from __future__ import annotations

import numpy as np


def classify_angle8(x, y, iso=None, flat=None):
    """Vectorised eight-sector classifier equal to the HLSL ``ClassifyAngle8`` (docs/work/phase8.md section 21) plus the audited
    degeneracy overrides: ``iso`` or ``flat`` -> bin 0.  x == 0 and y == 0 (any signed zero) -> bin 0."""
    x = np.asarray(x)
    y = np.asarray(y)
    ax, ay = np.abs(x), np.abs(y)
    top = y >= 0                                    # includes +0 and -0
    right = x > 0
    # y >= 0
    b_top_right = np.where(y < x, 0, 1)                                    # x > 0
    b_top_left = np.where(y > 0, np.where(y > -x, 2, 3), 4)                # x <= 0
    top_bin = np.where(right, b_top_right, b_top_left)
    # y < 0
    left = x < 0
    b_bot_left = np.where(-y < -x, 4, 5)                                   # x < 0
    b_bot_right = np.where(-y > x, 6, 7)                                   # x >= 0
    bot_bin = np.where(left, b_bot_left, b_bot_right)
    out = np.where(top, top_bin, bot_bin).astype(np.int64)
    zero = (x == 0) & (y == 0)
    out = np.where(zero, 0, out)
    if iso is not None:
        out = np.where(iso, 0, out)
    if flat is not None:
        out = np.where(flat, 0, out)
    return out


def boundary_vectors(n: int) -> np.ndarray:
    """Offline-generated sector boundary directions for ``n`` bins, shape (n, 2); boundary k is at doubled angle 2*pi*k/n.
    Exact (+-1, 0), (0, +-1), (+-1, +-1) integers for n = 8 (unnormalised: only the cross-product sign matters)."""
    if n == 8:
        return np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=np.float64)
    k = np.arange(n)
    ang = 2.0 * np.pi * k / n
    return np.stack([np.cos(ang), np.sin(ang)], axis=1)


def classify_angle_general(x, y, n: int, iso=None, flat=None):
    """Quadrant-aware cross-product classifier for any N (documented as exact only where boundary vectors are exactly representable,
    i.e. N dividing 8; for other N the offline cos/sin constants are rounded and boundaries inherit that rounding)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    upper = (y > 0) | ((y == 0) & (x > 0))          # doubled angle in [0, pi)
    bv = boundary_vectors(n)
    count = np.zeros(x.shape, dtype=np.int64)
    for k in range(1, n):
        bx, by = bv[k]
        b_upper = (by > 0) or (by == 0 and bx > 0)
        cross = bx * y - by * x
        # direction past boundary k <=> angle(d) >= angle(b_k)
        ge = np.where(upper, (cross >= 0) if b_upper else np.zeros(x.shape, bool),
                      np.ones(x.shape, bool) if b_upper else (cross >= 0))
        count += ge
    out = count
    out = np.where((x == 0) & (y == 0), 0, out)
    if iso is not None:
        out = np.where(iso, 0, out)
    if flat is not None:
        out = np.where(flat, 0, out)
    return out.astype(np.int64)
