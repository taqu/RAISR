"""Phase-consistency / 2x2-periodic artifact metrics on the RECONSTRUCTION ERROR E = estimate - reference (spec 24).

Phase 1's `block_boundary_ratio` (on the output image) is preserved in polyphase.diagnostics for historical
comparison; the metrics here use E so genuine image edges are not mistaken for block artifacts. Coordinates: pixel
(x, y) has phase (y&1)*2 + (x&1); a horizontal step from odd x to x+1 crosses a 2x2 block boundary.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def _crop(e: np.ndarray, border: int) -> np.ndarray:
    h, w = (e.shape[0] // 2) * 2, (e.shape[1] // 2) * 2
    e = e[:h, :w]
    if border:
        b = (border // 2) * 2          # keep the 2x2 grid aligned after cropping
        e = e[b:h - b, b:w - b]
    return e


def per_phase_error(E: np.ndarray, border: int = 0) -> dict:
    E = _crop(np.asarray(E, np.float64), border)
    out = {}
    for p in range(4):
        v = E[p >> 1::2, p & 1::2]
        out[f"p{p}"] = dict(mean=float(v.mean()), mae=float(np.abs(v).mean()), rmse=float(np.sqrt((v ** 2).mean())),
                            variance=float(v.var()))
    means = np.array([out[f"p{p}"]["mean"] for p in range(4)])
    rm = np.array([out[f"p{p}"]["rmse"] for p in range(4)])
    out["bias_spread"] = float(means.max() - means.min())
    out["rmse_spread"] = float(rm.max() - rm.min())
    return out


def boundary_gradient_error(E: np.ndarray, border: int = 0, eps: float = 1e-9) -> dict:
    """Mean |E(x+1) - E(x)| (and vertical) split into between-block (odd -> even coordinate) and within-block."""
    E = _crop(np.asarray(E, np.float64), border)
    dx, dy = np.abs(np.diff(E, axis=1)), np.abs(np.diff(E, axis=0))
    within = np.concatenate([dx[:, 0::2].ravel(), dy[0::2, :].ravel()])
    between = np.concatenate([dx[:, 1::2].ravel(), dy[1::2, :].ravel()])
    wm, bm = float(within.mean()), float(between.mean())
    return dict(within_block_gradient_error=wm, boundary_gradient_error=bm, boundary_minus_within=bm - wm,
                boundary_ratio=bm / max(wm, eps), ratio_epsilon=eps,
                ratio_reliable=bool(wm > 100 * eps))          # near-perfect reconstructions make the ratio unstable


def periodic_energy(E: np.ndarray, border: int = 0, window: int = 16) -> dict:
    """Energy of the three alternating-sign components (-1)^x, (-1)^y, (-1)^(x+y) of the residual.

    Global coefficients cancel when the artifact's sign varies across the image, so a windowed version (mean of squared
    per-window coefficients) is reported too. Normalised by the mean squared residual (0 = none, 1 = all energy)."""
    E = _crop(np.asarray(E, np.float64), border)
    h, w = E.shape
    sx = np.where(np.arange(w) % 2 == 0, 1.0, -1.0)[None, :]
    sy = np.where(np.arange(h) % 2 == 0, 1.0, -1.0)[:, None]
    pats = dict(x=sx, y=sy, xy=sx * sy)
    mse = float((E ** 2).mean())
    out = dict(mse=mse, signed=dict(), global_energy=dict(), windowed_energy=dict())
    for k, pat in pats.items():
        c = float((E * pat).mean())
        out["signed"][k] = c
        out["global_energy"][k] = c * c / mse if mse > EPS else 0.0
        ws = []
        for y0 in range(0, h - window + 1, window):
            for x0 in range(0, w - window + 1, window):
                blk = E[y0:y0 + window, x0:x0 + window] * pat[(slice(y0, y0 + window) if pat.shape[0] > 1 else slice(0, 1)),
                                                               (slice(x0, x0 + window) if pat.shape[1] > 1 else slice(0, 1))]
                ws.append(float(blk.mean()) ** 2)
        out["windowed_energy"][k] = (float(np.mean(ws)) / mse) if (ws and mse > EPS) else 0.0
    out["global_total"] = float(sum(out["global_energy"].values()))
    out["windowed_total"] = float(sum(out["windowed_energy"].values()))
    return out


def phase_report(est: np.ndarray, ref: np.ndarray, border: int = 0) -> dict:
    E = np.asarray(est, np.float64) - np.asarray(ref, np.float64)
    return dict(per_phase=per_phase_error(E, border), boundary=boundary_gradient_error(E, border),
                periodic=periodic_energy(E, border))


def flat_row(prefix: str, rep: dict) -> dict:
    """Flatten phase_report for CSV."""
    r = {}
    for p in range(4):
        for k, v in rep["per_phase"][f"p{p}"].items():
            r[f"{prefix}phase{p}_{k}"] = v
    r[f"{prefix}phase_bias_spread"] = rep["per_phase"]["bias_spread"]
    r[f"{prefix}phase_rmse_spread"] = rep["per_phase"]["rmse_spread"]
    for k, v in rep["boundary"].items():
        r[f"{prefix}{k}"] = v
    r[f"{prefix}periodic_global_total"] = rep["periodic"]["global_total"]
    r[f"{prefix}periodic_windowed_total"] = rep["periodic"]["windowed_total"]
    for k, v in rep["periodic"]["signed"].items():
        r[f"{prefix}periodic_signed_{k}"] = v
    return r


# ---------------------------------------------------------------- diagnostic images (spec 24.1)
def diagnostic_images(size: int = 64, seed: int = 7) -> dict:
    """Deterministic HR diagnostic luma images (float64 in [0, 1]); LR is obtained through the degradation profile."""
    n = 2 * size
    y, x = np.mgrid[0:n, 0:n].astype(np.float64)
    rng = np.random.default_rng(seed)
    d = {}
    d["constant"] = np.full((n, n), 0.5)
    d["ramp_horizontal"] = 0.1 + 0.8 * x / (n - 1)
    d["ramp_vertical"] = 0.1 + 0.8 * y / (n - 1)
    d["ramp_diagonal"] = 0.1 + 0.8 * (x + y) / (2 * (n - 1))
    d["sinusoid_low"] = 0.5 + 0.35 * np.sin(2 * np.pi * (x * 3 + y * 2) / n)
    line = np.full((n, n), 0.15)
    for off, col in ((0.0, 0.85), (0.5, 0.85)):          # sub-pixel positioned thin lines (HR phase 0 and 1 offsets)
        c = n * 0.3 + off
        line += np.clip(1 - np.abs(x - c), 0, 1) * (col - 0.15) * 0.5
    d["thin_lines"] = np.clip(line + np.clip(1 - np.abs(y - n * 0.7 - 0.5), 0, 1) * 0.35, 0, 1)
    ang = np.deg2rad(23.0)
    d["slanted_edge"] = 1 / (1 + np.exp(-((x - n / 2) * np.cos(ang) + (y - n / 2) * np.sin(ang)) / 0.8)) * 0.7 + 0.15
    d["checkerboard_2"] = 0.2 + 0.6 * (((x // 2) + (y // 2)) % 2)
    d["checkerboard_8"] = 0.2 + 0.6 * (((x // 8) + (y // 8)) % 2)
    d["noise_texture"] = np.clip(0.5 + 0.15 * rng.standard_normal((n, n)), 0, 1)
    return d


def natural_regions(gt_luma: np.ndarray, thr: float = 0.02):
    """(smooth_mask, textured_mask) from the reference gradient magnitude (natural-image smooth vs textured regions)."""
    gy, gx = np.gradient(np.asarray(gt_luma, np.float64))
    mag = np.hypot(gx, gy)
    return mag < thr * 0.25, mag > thr
