"""Scalar (per-pixel, pure Python/math) RAISR reference.

Deliberately simple and slow: every function mirrors the formulas in
docs/algorithm.md with explicit loops and clamp-to-edge index helpers. It shares
NO numerical code with the vectorized implementation (only the config
dataclasses) and is the oracle for tests and the golden data.
"""
from __future__ import annotations

import math
from bisect import bisect_right

import numpy as np


def _clamp(v: int, n: int) -> int:
    return 0 if v < 0 else n - 1 if v >= n else v


def upscale_bilinear(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """lr_coord = (hr + 0.5)/scale - 0.5, clamp-to-edge, 2-tap linear."""
    h, w = lr.shape
    out = np.zeros((h * scale, w * scale))
    for y in range(h * scale):
        sy = (y + 0.5) / scale - 0.5
        y0 = math.floor(sy)
        fy = sy - y0
        ya, yb = _clamp(y0, h), _clamp(y0 + 1, h)
        for x in range(w * scale):
            sx = (x + 0.5) / scale - 0.5
            x0 = math.floor(sx)
            fx = sx - x0
            xa, xb = _clamp(x0, w), _clamp(x0 + 1, w)
            top = (1 - fx) * lr[ya, xa] + fx * lr[ya, xb]
            bot = (1 - fx) * lr[yb, xa] + fx * lr[yb, xb]
            out[y, x] = (1 - fy) * top + fy * bot
    return out


def gradients_scalar(img: np.ndarray):
    h, w = img.shape
    gx, gy = np.zeros((h, w)), np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            gx[y, x] = (img[y, _clamp(x + 1, w)] - img[y, _clamp(x - 1, w)]) / 2
            gy[y, x] = (img[_clamp(y + 1, h), x] - img[_clamp(y - 1, h), x]) / 2
    return gx, gy


def gaussian_window_scalar(size: int, sigma: float) -> list[list[float]]:
    r = size // 2
    k = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-r, r + 1)]
    s = sum(k)
    k = [v / s for v in k]
    return [[a * b for b in k] for a in k]


def tensor_scalar(gx: np.ndarray, gy: np.ndarray, size: int, sigma: float):
    h, w = gx.shape
    r = size // 2
    win = gaussian_window_scalar(size, sigma)
    A, B, C = (np.zeros((h, w)) for _ in range(3))
    for y in range(h):
        for x in range(w):
            a = b = c = 0.0
            for j in range(-r, r + 1):
                yy = _clamp(y + j, h)
                for i in range(-r, r + 1):
                    xx = _clamp(x + i, w)
                    wt = win[j + r][i + r]
                    u, v = gx[yy, xx], gy[yy, xx]
                    a += wt * u * u
                    b += wt * u * v
                    c += wt * v * v
            A[y, x], B[y, x], C[y, x] = a, b, c
    return A, B, C


def eigen_scalar(a: float, b: float, c: float, flat_eps: float, snap_rel: float):
    """Returns (lambda1, lambda2, angle, strength, coherence) for one pixel."""
    tr = a + c
    snap = snap_rel * tr
    if abs(b) <= snap:
        b = 0.0
    isotropic = abs(a - c) <= snap and b == 0.0
    delta = math.sqrt((a - c) ** 2 + 4 * b * b)
    l1 = 0.5 * (tr + delta)
    l2 = max(0.5 * (tr - delta), 0.0)
    if l1 <= flat_eps:
        return l1, l2, 0.0, 0.0, 0.0
    theta = 0.5 * math.atan2(2 * b, a - c)
    if theta < 0:
        theta += math.pi
    if theta >= math.pi or isotropic:
        theta = 0.0
    s1, s2 = math.sqrt(l1), math.sqrt(l2)
    coh = (s1 - s2) / (s1 + s2) if s1 + s2 > 0 else 0.0
    return l1, l2, theta, l1, coh


def features_scalar(init: np.ndarray, fcfg) -> dict[str, np.ndarray]:
    gx, gy = gradients_scalar(init)
    A, B, C = tensor_scalar(gx, gy, fcfg.gradient_window, fcfg.gaussian_sigma)
    h, w = init.shape
    out = {k: np.zeros((h, w)) for k in ("lambda1", "lambda2", "angle", "strength", "coherence")}
    for y in range(h):
        for x in range(w):
            l1, l2, th, st, co = eigen_scalar(A[y, x], B[y, x], C[y, x],
                                              fcfg.flat_epsilon, fcfg.tensor_snap_rel)
            out["lambda1"][y, x], out["lambda2"][y, x] = l1, l2
            out["angle"][y, x], out["strength"][y, x], out["coherence"][y, x] = th, st, co
    out.update(gx=gx, gy=gy, A=A, B=B, C=C)
    return out


def hash_scalar(theta: float, strength: float, coherence: float, fcfg) -> int:
    a = min(int(theta / math.pi * fcfg.angle_bins), fcfg.angle_bins - 1)
    s = bisect_right(list(fcfg.strength_thresholds), strength)
    c = bisect_right(list(fcfg.coherence_thresholds), coherence)
    return (a * fcfg.strength_bins + s) * fcfg.coherence_bins + c


def filter_ids_scalar(feats: dict, cfg, y0: int = 0, x0: int = 0) -> np.ndarray:
    h, w = feats["angle"].shape
    sc = cfg.scale
    out = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            hid = hash_scalar(feats["angle"][y, x], feats["strength"][y, x],
                              feats["coherence"][y, x], cfg.features)
            ptype = ((y + y0) % sc) * sc + ((x + x0) % sc)
            out[y, x] = hid * cfg.pixel_types + ptype
    return out


def apply_filters_scalar(init: np.ndarray, fids: np.ndarray, weights_flat: np.ndarray,
                         filter_size: int) -> np.ndarray:
    h, w = init.shape
    r = filter_size // 2
    out = np.zeros((h, w))
    for y in range(h):
        for x in range(w):
            wt = weights_flat[fids[y, x]]
            acc = 0.0
            for ky in range(filter_size):
                yy = _clamp(y + ky - r, h)
                for kx in range(filter_size):
                    acc += init[yy, _clamp(x + kx - r, w)] * wt[ky * filter_size + kx]
            out[y, x] = acc
    return out


# ---- Census ---------------------------------------------------------------
_NEIGH = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
_RING = [0, 1, 2, 4, 7, 6, 5, 3]


def census_scalar(img: np.ndarray, threshold: float) -> np.ndarray:
    h, w = img.shape
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            d = 0
            for i, (dy, dx) in enumerate(_NEIGH):
                if img[_clamp(y + dy, h), _clamp(x + dx, w)] > img[y, x] + threshold:
                    d |= 1 << i
            out[y, x] = d
    return out


def lcc_scalar(desc: int) -> int:
    bits = [(desc >> b) & 1 for b in _RING]
    if all(v == bits[0] for v in bits):
        return 0
    # run lengths on the circle: count of positions where bit == previous bit forms runs;
    # find run lengths by walking from the first boundary.
    n = 8
    b0 = next(i for i in range(n) if bits[i] != bits[i - 1])
    best, run = n, 0
    for k in range(n):
        if k > 0 and bits[(b0 + k) % n] != bits[(b0 + k - 1) % n]:
            best = min(best, run)
            run = 0
        run += 1
    return min(best, run)


def structure_weight_scalar(init: np.ndarray, threshold: float, sat: int) -> np.ndarray:
    d = census_scalar(init, threshold)
    out = np.zeros(init.shape)
    for y in range(init.shape[0]):
        for x in range(init.shape[1]):
            out[y, x] = min(lcc_scalar(int(d[y, x])), sat) / sat
    return out


def hamming_weight_scalar(init: np.ndarray, filtered: np.ndarray, threshold: float, hmax: int):
    d0, d1 = census_scalar(init, threshold), census_scalar(filtered, threshold)
    out = np.zeros(init.shape)
    for y in range(init.shape[0]):
        for x in range(init.shape[1]):
            dist = bin(int(d0[y, x]) ^ int(d1[y, x])).count("1")
            out[y, x] = min(max(1.0 - dist / hmax, 0.0), 1.0)
    return out
