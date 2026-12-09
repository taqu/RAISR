"""Scalar (loop-based) polyphase reference: LR/HR features, hashing, 4-phase filtering, chroma phases.

Independent of the vectorized implementation (shares only the Phase 0 scalar feature math, which is
domain-agnostic: it operates on any 2-D image). Intended as the oracle for tests and golden data.
"""
from __future__ import annotations

import math

import numpy as np

from . import scalar as S


def clamp(v: int, n: int) -> int:
    return 0 if v < 0 else n - 1 if v >= n else v


def lr_features_scalar(lr_luma: np.ndarray, fcfg) -> dict:
    """V3 features: one evaluation per LR pixel. Returns feature arrays + 'hash' (H, W)."""
    f = S.features_scalar(lr_luma, fcfg)
    h, w = lr_luma.shape
    hashes = np.zeros((h, w), dtype=np.int64)
    bins = np.zeros((h, w, 3), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            a = min(int(f["angle"][y, x] / math.pi * fcfg.angle_bins), fcfg.angle_bins - 1)
            s = sum(1 for t in fcfg.strength_thresholds if f["strength"][y, x] >= t)
            c = sum(1 for t in fcfg.coherence_thresholds if f["coherence"][y, x] >= t)
            bins[y, x] = (a, s, c)
            hashes[y, x] = (a * fcfg.strength_bins + s) * fcfg.coherence_bins + c
    f["hash"], f["bins"] = hashes, bins
    return f


def hr_hash_per_phase_scalar(lr_luma: np.ndarray, fcfg):
    """V1/V2 features: HR features of the bilinear-upscaled luma; returns (hash (H,W,4), init_hr, feats)."""
    init = S.upscale_bilinear(lr_luma, 2)
    f = S.features_scalar(init, fcfg)
    hh, ww = init.shape
    hr_hash = np.zeros((hh, ww), dtype=np.int64)
    for y in range(hh):
        for x in range(ww):
            hr_hash[y, x] = S.hash_scalar(f["angle"][y, x], f["strength"][y, x], f["coherence"][y, x], fcfg)
    h, w = hh // 2, ww // 2
    per_phase = np.zeros((h, w, 4), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            for p in range(4):
                per_phase[y, x, p] = hr_hash[2 * y + (p >> 1), 2 * x + (p & 1)]
    return per_phase, init, f


def extract_patch_scalar(lr: np.ndarray, y: int, x: int, fs: int) -> np.ndarray:
    r = fs // 2
    h, w = lr.shape
    return np.array([lr[clamp(y + ky - r, h), clamp(x + kx - r, w)]
                     for ky in range(fs) for kx in range(fs)], dtype=np.float64)


def apply_polyphase_filter(patch, hash_id: int, weights) -> np.ndarray:
    """result[phase] = sum_tap patch[tap] * weights[hash_id, tap, phase]   (FP64)."""
    result = np.zeros(4, dtype=np.float64)
    for tap_id in range(len(patch)):
        sample = float(patch[tap_id])
        for phase in range(4):
            result[phase] += sample * weights[hash_id, tap_id, phase]
    return result


def polyphase_phases_scalar(lr: np.ndarray, hash_map: np.ndarray, weights: np.ndarray, fs: int) -> np.ndarray:
    """hash_map (H,W): shared hash (V3); (H,W,4): independent hash per output phase (V1/V2).
    Returns output_phases[y][x][phase]."""
    h, w = lr.shape
    out = np.zeros((h, w, 4))
    for y in range(h):
        for x in range(w):
            patch = extract_patch_scalar(lr, y, x, fs)
            if hash_map.ndim == 2:
                out[y, x] = apply_polyphase_filter(patch, int(hash_map[y, x]), weights)
            else:
                for p in range(4):
                    out[y, x, p] = apply_polyphase_filter(patch, int(hash_map[y, x, p]), weights)[p]
    return out


def interleave_scalar(phases: np.ndarray) -> np.ndarray:
    h, w = phases.shape[:2]
    out = np.zeros((2 * h, 2 * w))
    for y in range(h):
        for x in range(w):
            out[2 * y, 2 * x] = phases[y, x, 0]
            out[2 * y, 2 * x + 1] = phases[y, x, 1]
            out[2 * y + 1, 2 * x] = phases[y, x, 2]
            out[2 * y + 1, 2 * x + 1] = phases[y, x, 3]
    return out


def phase_bilinear_scalar(chan: np.ndarray) -> np.ndarray:
    """Bilinear chroma value of each of the four HR pixels of every LR pixel (clamp-to-edge)."""
    h, w = chan.shape
    out = np.zeros((h, w, 4))
    for y in range(h):
        for x in range(w):
            for p in range(4):
                sy = y + ((p >> 1) + 0.5) / 2 - 0.5
                sx = x + ((p & 1) + 0.5) / 2 - 0.5
                y0, x0 = math.floor(sy), math.floor(sx)
                fy, fx = sy - y0, sx - x0
                ya, yb, xa, xb = clamp(y0, h), clamp(y0 + 1, h), clamp(x0, w), clamp(x0 + 1, w)
                out[y, x, p] = ((1 - fy) * ((1 - fx) * chan[ya, xa] + fx * chan[ya, xb])
                                + fy * ((1 - fx) * chan[yb, xa] + fx * chan[yb, xb]))
    return out


# ------------------------------------------------------------------ Phase 2: V4 / V5 hashes (independent loops)
def v4_hash_scalar(lr_luma: np.ndarray, fcfg, mode: str):
    """V4 shared HR-feature hash per LR pixel. mode 'anchor' (HR phase 0 tensor) or 'pooled' (mean of the 4 tensors)."""
    init = S.upscale_bilinear(lr_luma, 2)
    f = S.features_scalar(init, fcfg)
    h, w = lr_luma.shape
    out = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            if mode == "anchor":
                out[y, x] = S.hash_scalar(f["angle"][2 * y, 2 * x], f["strength"][2 * y, 2 * x],
                                          f["coherence"][2 * y, 2 * x], fcfg)
                continue
            a = b = c = 0.0
            for py in (0, 1):
                for px in (0, 1):
                    a += f["A"][2 * y + py, 2 * x + px]
                    b += f["B"][2 * y + py, 2 * x + px]
                    c += f["C"][2 * y + py, 2 * x + px]
            _, _, th, st, co = S.eigen_scalar(a / 4, b / 4, c / 4, fcfg.flat_epsilon, fcfg.tensor_snap_rel)
            out[y, x] = S.hash_scalar(th, st, co, fcfg)
    return out, init, f


def _bilerp(field: np.ndarray, y: float, x: float) -> float:
    h, w = field.shape
    y0, x0 = math.floor(y), math.floor(x)
    fy, fx = y - y0, x - x0
    v = 0.0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            v += wy * wx * field[clamp(y0 + dy, h), clamp(x0 + dx, w)]
    return v


def v5_hash_scalar(lr_luma: np.ndarray, fcfg):
    """V5: LR tensor field sampled bilinearly at (x -/+ 0.25, y -/+ 0.25) per phase, then eigen + hash."""
    f = S.features_scalar(lr_luma, fcfg)
    h, w = lr_luma.shape
    out = np.zeros((h, w, 4), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            for p in range(4):
                yy, xx = y + (0.25 if p >> 1 else -0.25), x + (0.25 if p & 1 else -0.25)
                a, b, c = (_bilerp(f[k], yy, xx) for k in ("A", "B", "C"))
                _, _, th, st, co = S.eigen_scalar(a, b, c, fcfg.flat_epsilon, fcfg.tensor_snap_rel)
                out[y, x, p] = S.hash_scalar(th, st, co, fcfg)
    return out, f


def hashes_scalar(lr_luma: np.ndarray, cfg):
    """Variant dispatcher for the scalar oracle -> (hash_map, init_or_None, feats, feature_evaluations)."""
    fcfg, f = cfg.feature_config(), cfg.features
    if f.hash_mode == "auto":
        if f.domain == "lr":
            r = lr_features_scalar(lr_luma, fcfg)
            return r["hash"], None, r, lr_luma.size
        hm, init, r = hr_hash_per_phase_scalar(lr_luma, fcfg)
        return hm, init, r, init.size
    if f.hash_mode == "phase_aware":
        hm, r = v5_hash_scalar(lr_luma, fcfg)
        return hm, None, r, lr_luma.size
    hm, init, r = v4_hash_scalar(lr_luma, fcfg, f.hash_mode)
    return hm, init, r, init.size
