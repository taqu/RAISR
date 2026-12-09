"""Explicit-offset kernel support definitions for Phase 5 sparse filter experiments.

A KernelSupport describes the set of active LR tap positions relative to the
centre pixel.  Coordinates use signed integers; (dx=0, dy=0) is the centre tap.
Canonical ordering is increasing dy, then increasing dx (row-major).

Standard supports (§15–§16 of docs/work/phase5.md):
  dense_1x1   — single tap
  dense_3x3   — 3×3 square (9 taps)
  s9          — alias for dense_3x3
  d13         — diamond |dx|+|dy|<=2 (13 taps)
  k17         — D4-symmetric 17-tap (3×3 + 8 knight's-move taps)
  n21         — 5×5 without corners (21 taps)
  s25 / dense_5x5 — full 5×5 (25 taps)
  dense_7x7   — 7×7 square (49 taps)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


class KernelSupportError(ValueError):
    pass


@dataclass(frozen=True)
class KernelSupport:
    """Explicit sparse filter kernel support.

    offsets: tuple of (dx, dy) pairs in canonical row-major order
             (increasing dy, then increasing dx).  All coordinates are
             signed integer LR-pixel offsets from the centre tap.
    """

    name: str
    width: int    # bounding box width (odd, >= 2*radius+1)
    height: int   # bounding box height

    offsets: tuple[tuple[int, int], ...]

    # --- derived properties ---------------------------------------------------

    @property
    def tap_count(self) -> int:
        return len(self.offsets)

    @property
    def radius(self) -> int:
        """Chebyshev radius (max of |dx|, |dy| over all taps)."""
        return max(max(abs(dx), abs(dy)) for dx, dy in self.offsets)

    @property
    def filter_radius_x(self) -> int:
        return max(abs(dx) for dx, _ in self.offsets)

    @property
    def filter_radius_y(self) -> int:
        return max(abs(dy) for _, dy in self.offsets)

    @property
    def feature_halo(self) -> int:
        """Required gradient+tensor halo for the standard 3×3 structure tensor:
        gradient radius 1 + tensor window radius 1 = 2."""
        return 2

    @property
    def required_lr_halo(self) -> int:
        """Full required LR input halo covering both filter taps and feature extraction."""
        return max(self.radius, self.feature_halo)

    def has_center(self) -> bool:
        return (0, 0) in self.offsets

    def is_d4_symmetric(self) -> bool:
        """True if the tap set is closed under 90-degree rotation and reflection."""
        s = set(self.offsets)
        for dx, dy in self.offsets:
            if (-dy, dx) not in s:   # 90° rotation
                return False
            if (-dx, -dy) not in s:  # 180° rotation
                return False
            if (dy, -dx) not in s:   # 270° rotation
                return False
            if (-dx, dy) not in s:   # horizontal reflection
                return False
        return True

    def ascii_art(self, bounding: int | None = None) -> str:
        """Return a text representation of the support within a bounding box."""
        r = bounding if bounding is not None else self.radius
        active = set(self.offsets)
        lines = []
        for dy in range(-r, r + 1):
            row = []
            for dx in range(-r, r + 1):
                if (dx, dy) in active:
                    row.append("X" if (dx, dy) != (0, 0) else "O")
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)

    def iter_taps(self) -> Iterator[tuple[int, int]]:
        """Iterate active taps in canonical order (increasing dy, then dx)."""
        return iter(self.offsets)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _canonical(offsets: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Sort into canonical row-major order and return as a tuple."""
    return tuple(sorted(offsets, key=lambda p: (p[1], p[0])))


def make_kernel_support(
    name: str,
    offsets: list[tuple[int, int]],
    *,
    require_center: bool = True,
    require_d4_sym: bool = False,
) -> KernelSupport:
    """Construct and validate a KernelSupport from an offset list."""
    if not offsets:
        raise KernelSupportError("kernel support must be non-empty")
    offsets = list(offsets)
    # Canonicalise ordering
    offsets = list(_canonical(offsets))
    if len(offsets) != len(set(offsets)):
        raise KernelSupportError("duplicate tap offset found")
    if require_center and (0, 0) not in offsets:
        raise KernelSupportError("centre tap (0,0) is required")
    xs = [dx for dx, _ in offsets]
    ys = [dy for _, dy in offsets]
    w = max(xs) - min(xs) + 1
    h = max(ys) - min(ys) + 1
    ks = KernelSupport(name=name, width=w, height=h, offsets=tuple(offsets))
    if require_d4_sym and not ks.is_d4_symmetric():
        raise KernelSupportError(f"support '{name}' is not D4-symmetric")
    return ks


# ---------------------------------------------------------------------------
# Standard predefined supports
# ---------------------------------------------------------------------------

def _dense_square(radius: int, name: str) -> KernelSupport:
    offs = [(dx, dy) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)]
    return make_kernel_support(name, offs, require_d4_sym=True)


def _diamond(radius: int, name: str) -> KernelSupport:
    offs = [(dx, dy) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)
            if abs(dx) + abs(dy) <= radius]
    return make_kernel_support(name, offs, require_d4_sym=True)


def _k17() -> KernelSupport:
    """D4-symmetric 17-tap: central 3×3 + 8 knight's-move taps at (±1,±2) and (±2,±1)."""
    central = [(dx, dy) for dy in range(-1, 2) for dx in range(-1, 2)]
    outer = [(dx, dy)
             for dx, dy in [(1, 2), (-1, 2), (1, -2), (-1, -2),
                             (2, 1), (-2, 1), (2, -1), (-2, -1)]]
    return make_kernel_support("k17", central + outer, require_d4_sym=True)


def _n21() -> KernelSupport:
    """5×5 without corners (21 taps)."""
    offs = [(dx, dy) for dy in range(-2, 3) for dx in range(-2, 3)
            if not (abs(dx) == 2 and abs(dy) == 2)]
    return make_kernel_support("n21", offs, require_d4_sym=True)


DENSE_1X1: KernelSupport = make_kernel_support("dense_1x1", [(0, 0)])
DENSE_3X3: KernelSupport = _dense_square(1, "dense_3x3")
S9: KernelSupport = DENSE_3X3
D13: KernelSupport = _diamond(2, "d13")
K17: KernelSupport = _k17()
N21: KernelSupport = _n21()
S25: KernelSupport = _dense_square(2, "s25")
DENSE_5X5: KernelSupport = S25
DENSE_7X7: KernelSupport = _dense_square(3, "dense_7x7")

_REGISTRY: dict[str, KernelSupport] = {
    "dense_1x1": DENSE_1X1,
    "dense_3x3": DENSE_3X3,
    "s9": S9,
    "d13": D13,
    "k17": K17,
    "n21": N21,
    "n21_no_corners": N21,  # alias
    "s25": S25,
    "dense_5x5": DENSE_5X5,
    "dense_7x7": DENSE_7X7,
}

# Phase 5 mandatory candidate matrix supports (§28)
PHASE5_CANDIDATES: dict[str, KernelSupport] = {
    "P00": S25, "P01": S9, "P02": S9, "P03": S9, "P04": D13, "P05": D13,
    "P06": K17, "P07": N21, "P08": S25, "P09": S25, "P10": S25, "P11": S25,
    "P12": S25, "P13": DENSE_7X7, "P14": S25,
}


def get_kernel(name: str) -> KernelSupport:
    """Look up a kernel by name (case-insensitive)."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KernelSupportError(
            f"unknown kernel '{name}'; available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key]


def all_standard_kernels() -> list[KernelSupport]:
    """Return one instance of each distinct standard kernel."""
    seen: set[str] = set()
    out = []
    for ks in _REGISTRY.values():
        if ks.name not in seen:
            out.append(ks)
            seen.add(ks.name)
    return out
