"""Derivation of the exact LR support of an HR filter fused with an interpolator."""
from __future__ import annotations

from dataclasses import dataclass

from .interpolation_basis import bilinear_taps_1d, check_interpolation


@dataclass(frozen=True)
class LRSupport:
    scale: int
    hr_filter_size: tuple[int, int]            # (height, width)
    interpolation: str
    per_phase_x: tuple[tuple[int, int], ...]   # (min, max) LR offsets along x for each phase bit
    per_phase_y: tuple[tuple[int, int], ...]
    min_x: int
    max_x: int
    min_y: int
    max_y: int

    @property
    def width(self) -> int:
        return self.max_x - self.min_x + 1

    @property
    def height(self) -> int:
        return self.max_y - self.min_y + 1

    @property
    def is_square(self) -> bool:
        return self.width == self.height

    @property
    def radius(self) -> int:
        """Smallest centered radius covering the support (kernel centered on the LR pixel)."""
        return max(-self.min_x, self.max_x, -self.min_y, self.max_y)

    @property
    def size(self) -> int:
        return 2 * self.radius + 1


def _axis_support(n_hr: int, scale: int):
    if n_hr < 1 or n_hr % 2 == 0:
        raise ValueError("HR filter dimensions must be odd and positive")
    r = n_hr // 2
    per = []
    for p in range(scale):
        offs = [o for d in range(-r, r + 1) for o, _ in bilinear_taps_1d(p, d, scale)]
        per.append((min(offs), max(offs)))
    return tuple(per)


def derive_lr_support(hr_filter_size, scale: int = 2, interpolation: str = "bilinear",
                      coordinate_convention: str = "half_pixel") -> LRSupport:
    """hr_filter_size: int or (height, width). Raises UnsupportedInterpolationError for non-bilinear."""
    check_interpolation(interpolation, coordinate_convention)
    hh, hw = (hr_filter_size, hr_filter_size) if isinstance(hr_filter_size, int) else tuple(hr_filter_size)
    px, py = _axis_support(hw, scale), _axis_support(hh, scale)
    return LRSupport(scale, (hh, hw), interpolation, px, py,
                     min(a for a, _ in px), max(b for _, b in px),
                     min(a for a, _ in py), max(b for _, b in py))
