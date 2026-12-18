"""Phase 9 extended synthetic evaluation suite.

Extends the base generate_suite with additional patterns required by Phase 9 §6.2:
- Sinusoidal gratings at multiple spatial frequencies
- Smooth noise (bandlimited)
- Near-black gradient
- HDR (outside [0,1]) content
- Diagonal thin lines
- Subpixel-shifted step edges (not just lines)
- High-contrast text-like pattern

All images are float32 with shape (H, W, 3). Deterministic (fixed seeds).
"""
from __future__ import annotations

import math

import numpy as np

from ..synthetic import generate_suite, _render, _edge, _line, _checker


def _sinusoidal(h: int, w: int, freq_x: float = 0.0, freq_y: float = 0.0,
                phase: float = 0.0) -> np.ndarray:
    """Sinusoidal grating: freq in cycles/pixel."""
    return _render(lambda Y, X: 0.5 + 0.4 * np.sin(
        2 * math.pi * (freq_x * X + freq_y * Y) + phase), h, w, ss=4)


def _smooth_noise(h: int, w: int, rng: np.random.Generator, sigma: float = 4.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    base = rng.random((h, w, 3), dtype=np.float32) * 0.4 + 0.3
    smooth = gaussian_filter(base, sigma=(sigma, sigma, 0), mode="reflect")
    mn, mx = smooth.min(), smooth.max()
    return np.clip((smooth - mn) / (mx - mn + 1e-8) * 0.6 + 0.2, 0, 1).astype(np.float32)


def _near_black_gradient(h: int, w: int) -> np.ndarray:
    return _render(lambda Y, X: 0.001 + 0.1 * X / w, h, w, ss=1)


def _hdr_content(h: int, w: int) -> np.ndarray:
    """HDR image with values outside [0, 1] — typical of linear-light rendering.

    Note: intentionally NOT clipped so values in [-0.1, 1.3] are preserved.
    """
    xs = (np.arange(w) + 0.5) / w  # (w,)
    row = (-0.1 + 1.4 * xs).astype(np.float32)   # [-0.1, 1.3]
    img = np.broadcast_to(row[None, :, None], (h, w, 3)).copy()
    return img.astype(np.float32)


def _text_like(h: int, w: int) -> np.ndarray:
    char_h, char_w = max(h // 8, 4), max(w // 6, 4)

    def fn(Y, X):
        row = (Y // char_h).astype(int) % 2
        col = (X // char_w).astype(int) % 2
        return np.where((row == 0) & (col == 0), 0.9, 0.05)
    return _render(fn, h, w)


def _diagonal_line(h: int, w: int, angle_deg: float = 45.0, offset: float = 0.0,
                   width: float = 1.0) -> np.ndarray:
    t = math.radians(angle_deg)
    nx, ny = -math.sin(t), math.cos(t)
    cx, cy = w / 2 + offset, h / 2 + offset

    def fn(Y, X):
        d = np.abs((X - cx) * nx + (Y - cy) * ny)
        return (d < width / 2).astype(float) * 0.8 + 0.1
    return _render(fn, h, w, ss=8)


def _step_subpixel(angle_deg: float, h: int, w: int, subpixel_offset: float = 0.3) -> np.ndarray:
    t = math.radians(angle_deg)
    nx, ny = math.cos(t), math.sin(t)
    cx = w / 2 + subpixel_offset
    cy = h / 2 + subpixel_offset
    return _render(lambda Y, X: ((X - cx) * nx + (Y - cy) * ny > 0).astype(float) * 0.8 + 0.1, h, w)


def generate_phase9_suite(h: int = 256, w: int = 256, seed: int = 42) -> dict[str, np.ndarray]:
    """Full Phase 9 synthetic suite including all §6.2 categories.

    h, w must be even and >= 32.
    """
    if h < 32 or w < 32 or h % 2 or w % 2:
        raise ValueError(f"h={h}, w={w} must be even and >= 32")
    rng = np.random.default_rng(seed)

    # Base suite (at the requested size, scenes disabled for determinism)
    base = generate_suite(h, w, seed=seed, scenes=0)
    out = dict(base)

    # Sinusoidal gratings at multiple frequencies
    for cycles_per_width in (2, 4, 8, 16):
        freq = cycles_per_width / w
        out[f"sinusoid_h_{cycles_per_width:02d}"] = _sinusoidal(h, w, freq_x=freq)
        out[f"sinusoid_v_{cycles_per_width:02d}"] = _sinusoidal(h, w, freq_y=freq)
    out["sinusoid_diag_08"] = _sinusoidal(h, w, freq_x=8 / w, freq_y=8 / h)

    # Smooth noise (bandlimited)
    out["smooth_noise"] = _smooth_noise(h, w, rng, sigma=max(h / 32, 2.0))

    # Near-black gradient
    out["near_black_gradient"] = _near_black_gradient(h, w)

    # HDR content (values outside [0,1])
    out["hdr_ramp"] = _hdr_content(h, w)

    # Diagonal thin lines
    for ang in (30, 45, 60):
        out[f"line_diag_{ang}"] = _diagonal_line(h, w, angle_deg=ang)
    out["line_diag_45_subpixel"] = _diagonal_line(h, w, angle_deg=45.0, offset=0.37)

    # Subpixel-shifted step edges
    for ang in (0, 90, 45):
        out[f"step_subpixel_{ang}"] = _step_subpixel(ang, h, w, subpixel_offset=0.3)

    # High-contrast text-like
    out["text_like"] = _text_like(h, w)

    # Low-contrast texture is already in base as "texture"
    # White noise is already "noise"

    return out


def describe_suite(suite: dict[str, np.ndarray]) -> dict:
    """Return per-image metadata for the synthetic manifest."""
    records = {}
    for name, img in suite.items():
        records[name] = {
            "shape": list(img.shape),
            "dtype": str(img.dtype),
            "min": float(img.min()),
            "max": float(img.max()),
            "mean": float(img.mean()),
            "has_hdr": bool(img.min() < 0.0 or img.max() > 1.0),
            "category": _categorize(name),
        }
    return records


def _categorize(name: str) -> str:
    if name.startswith("const"):      return "constant_field"
    if name.startswith("gradient"):   return "gradient"
    if name.startswith("near_black"): return "gradient"
    if name.startswith("hdr"):        return "hdr"
    if name.startswith("step") or name.startswith("edge"): return "edge"
    if name.startswith("line"):       return "line"
    if name.startswith("checker"):    return "checkerboard"
    if name.startswith("sinusoid"):   return "sinusoidal_grating"
    if name.startswith("zone"):       return "zone_plate"
    if "noise" in name:               return "noise"
    if name.startswith("impulse"):    return "impulse"
    if name.startswith("texture"):    return "texture"
    if name.startswith("color"):      return "color_boundary"
    if name.startswith("text"):       return "text_like"
    if name.startswith("siemens"):    return "siemens_star"
    return "other"
