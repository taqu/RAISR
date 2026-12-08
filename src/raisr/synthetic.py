"""Deterministic synthetic test images (float32 RGB in [0,1]).

Patterns are rendered with ss x ss supersampling for meaningful antialiased
edges. HR coordinates: pixel (x, y) covers [x, x+1) x [y, y+1); centers at +0.5.
"""
from __future__ import annotations

import math

import numpy as np


def _render(fn, h: int, w: int, ss: int = 4) -> np.ndarray:
    sub = (np.arange(ss) + 0.5) / ss
    ys = (np.arange(h)[:, None] + sub[None, :]).reshape(-1)
    xs = (np.arange(w)[:, None] + sub[None, :]).reshape(-1)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    v = np.asarray(fn(Y, X), dtype=np.float64)
    if v.ndim == 2:
        v = np.repeat(v[..., None], 3, axis=2)
    v = v.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    return np.clip(v, 0, 1).astype(np.float32)


def _const(h, w, v):
    return np.full((h, w, 3), v, dtype=np.float32)


def _edge(theta_deg, h, w, offset=0.0):
    t = math.radians(theta_deg)
    nx, ny = math.cos(t), math.sin(t)
    cx, cy = w / 2 + offset, h / 2 + offset
    return _render(lambda Y, X: ((X - cx) * nx + (Y - cy) * ny > 0).astype(float) * 0.8 + 0.1, h, w)


def _line(horizontal, h, w, offset=0.0, width=1.0):
    c = (h if horizontal else w) / 2 + offset

    def fn(Y, X):
        d = np.abs((Y if horizontal else X) - c)
        return (d < width / 2).astype(float) * 0.8 + 0.1
    return _render(fn, h, w, ss=8)


def _checker(h, w, period):
    return _render(lambda Y, X: (((Y // period) + (X // period)) % 2).astype(float) * 0.8 + 0.1, h, w)


def _siemens(h, w, spokes=24):
    cy, cx = h / 2, w / 2
    return _render(lambda Y, X: (np.sin(spokes * np.arctan2(Y - cy, X - cx)) > 0).astype(float) * 0.8 + 0.1,
                   h, w, ss=6)


def _zone_plate(h, w):
    cy, cx = h / 2, w / 2
    k = math.pi / (2.0 * max(h, w) / 4)  # chirp reaching ~Nyquist near the border
    return _render(lambda Y, X: 0.5 + 0.4 * np.cos(0.5 * k * ((Y - cy) ** 2 + (X - cx) ** 2) / 4), h, w)


def _texture(h, w):
    def fn(Y, X):
        return 0.5 + 0.12 * (np.sin(1.9 * X + 0.3 * Y) + np.sin(2.3 * Y - 0.7 * X)
                              + np.cos(0.9 * (X + Y)) + np.sin(2.9 * X * 0.5 + 1.7 * Y))
    return _render(fn, h, w)


def _color_boundaries(h, w):
    cols = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1], [1, 1, 1], [0, 0, 0]], float)

    def fn(Y, X):
        i = (np.floor(X / (w / 4)).astype(int) % 4) + 4 * (np.floor(Y / (h / 2)).astype(int) % 2)
        # slanted boundary so edges are not axis aligned
        i = (i + (X + 0.35 * Y > w * 0.9).astype(int)) % 8
        return cols[i]
    return _render(fn, h, w)


def _noise(h, w, rng):
    return rng.random((h, w, 3)).astype(np.float32)


def random_scene(h: int, w: int, rng: np.random.Generator, shapes: int = 14) -> np.ndarray:
    """Piecewise-smooth scene: gradient background + random rotated ellipses/bars/texture."""
    bg = rng.random((2, 3))
    shp = []
    for _ in range(shapes):
        shp.append(dict(kind=rng.integers(0, 3), cx=rng.uniform(0, w), cy=rng.uniform(0, h),
                        a=rng.uniform(4, max(6, w / 3)), b=rng.uniform(3, max(5, h / 3)),
                        th=rng.uniform(0, math.pi), col=rng.random(3), fr=rng.uniform(0.2, 1.2)))

    def fn(Y, X):
        t = (Y / h)[..., None]
        out = bg[0] * (1 - t) + bg[1] * t
        for s in shp:
            c, sn = math.cos(s["th"]), math.sin(s["th"])
            u = (X - s["cx"]) * c + (Y - s["cy"]) * sn
            v = -(X - s["cx"]) * sn + (Y - s["cy"]) * c
            if s["kind"] == 0:
                m = (u / s["a"]) ** 2 + (v / s["b"]) ** 2 < 1
            elif s["kind"] == 1:
                m = (np.abs(u) < s["a"]) & (np.abs(v) < s["b"] * 0.4)
            else:
                m = (np.abs(u) < s["a"]) & (np.abs(v) < s["b"])
                col = s["col"] * (0.6 + 0.4 * np.sin(s["fr"] * 2.0 * u))[..., None]
                out = np.where(m[..., None], col, out)
                continue
            out = np.where(m[..., None], s["col"], out)
        return out
    return _render(fn, h, w, ss=3)


def generate_suite(h: int = 64, w: int = 64, seed: int = 42, scenes: int = 6) -> dict[str, np.ndarray]:
    """All named patterns of docs section 24 plus `scenes` random scenes. h, w should be even."""
    if h < 8 or w < 8:
        raise ValueError("synthetic images must be at least 8x8")
    rng = np.random.default_rng(seed)
    imp = _const(h, w, 0.1)
    imp[h // 2, w // 2] = 1.0
    out = {
        "const_black": _const(h, w, 0.0), "const_gray": _const(h, w, 0.5), "const_white": _const(h, w, 1.0),
        "gradient_h": _render(lambda Y, X: X / w, h, w, 1), "gradient_v": _render(lambda Y, X: Y / h, h, w, 1),
        "step_h": _edge(90, h, w), "step_v": _edge(0, h, w),
        "line_h": _line(True, h, w), "line_v": _line(False, h, w),
        "line_h_subpixel": _line(True, h, w, 0.37), "line_v_subpixel": _line(False, h, w, 0.37, 1.3),
        "checker_2": _checker(h, w, 2), "checker_8": _checker(h, w, 8),
        "siemens_star": _siemens(h, w), "zone_plate": _zone_plate(h, w), "impulse": imp,
        "texture": _texture(h, w), "noise": _noise(h, w, rng), "color_boundaries": _color_boundaries(h, w),
    }
    for ang in (15, 30, 45, 60, 75, 120, 150):
        out[f"edge_{ang}"] = _edge(ang, h, w)
    for i in range(scenes):
        out[f"scene_{i:02d}"] = random_scene(h, w, rng)
    return out
