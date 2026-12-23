"""Independent FP64 CPU evaluation of the raw runtime models and baselines (no GPU, no shader code shared).

Follows the definitions of reference/scalar.py and reference/polyphase_scalar.py (the loop oracle, against which
tests/unit/phase10_6_1 checks this vectorised form), plus explicit tap offsets for the sparse D13 support.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KR, KG, KB = 0.299, 0.587, 0.114


@dataclass
class Model:
    size: int
    offsets: list[tuple[int, int]]          # (dx, dy) in tap order
    weights: np.ndarray                     # [hash][tap][phase]
    bins: tuple[int, int, int]              # angle, strength, coherence
    s_thr: list[float]
    c_thr: list[float]
    window: int
    sigma: float
    flat_eps: float
    snap_rel: float


def load_model(directory: Path) -> Model:
    m = json.loads((Path(directory) / "metadata.json").read_text(encoding="utf-8"))
    f = m["features"]
    r = m["filter_size"] // 2
    if "tap_offsets_x" in m:
        offs = list(zip(m["tap_offsets_x"], m["tap_offsets_y"]))
    else:
        offs = [(x, y) for y in range(-r, r + 1) for x in range(-r, r + 1)]
    w = np.fromfile(Path(directory) / m["weights_file"], dtype="<f4").reshape(m["weights_shape"]).astype(np.float64)
    if w.shape[1] != len(offs):
        raise ValueError("tap count does not match the weight stride")
    return Model(m["filter_size"], offs, w, (f["angle_bins"], f["strength_bins"], f["coherence_bins"]),
                 f["strength_thresholds"], f["coherence_thresholds"], f["gradient_window"], f["gaussian_sigma"],
                 f["flat_epsilon"], f["tensor_snap_rel"])


def shift(a: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """a[clamp(y + dy), clamp(x + dx)]."""
    h, w = a.shape[:2]
    return a[np.clip(np.arange(h) + dy, 0, h - 1)][:, np.clip(np.arange(w) + dx, 0, w - 1)]


def features(y: np.ndarray, m: Model, causes: dict | None = None):
    """Returns (hash (H,W), threshold-sensitive mask (H,W)). `causes` receives per-pixel ill-conditioning masks."""
    n_a, n_s, n_c = m.bins
    if n_a * n_s * n_c == 1:
        return np.zeros(y.shape, np.int64), np.zeros(y.shape, bool)
    gx = (shift(y, 1, 0) - shift(y, -1, 0)) * 0.5
    gy = (shift(y, 0, 1) - shift(y, 0, -1)) * 0.5
    r = m.window // 2
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / m.sigma) ** 2)
    k /= k.sum()
    A, B, C = np.zeros_like(y), np.zeros_like(y), np.zeros_like(y)
    for j in range(-r, r + 1):
        for i in range(-r, r + 1):
            u, v, wt = shift(gx, i, j), shift(gy, i, j), k[j + r] * k[i + r]   # gradient-field clamp
            A += wt * u * u
            B += wt * u * v
            C += wt * v * v
    tr = A + C
    snap = m.snap_rel * tr
    B = np.where(np.abs(B) <= snap, 0.0, B)
    diff = A - C
    iso = (np.abs(diff) <= snap) & (B == 0)
    delta = np.sqrt(diff * diff + 4 * B * B)
    l1 = 0.5 * (tr + delta)
    l2 = np.maximum(0.5 * (tr - delta), 0.0)
    flat = l1 <= m.flat_eps
    theta = 0.5 * np.arctan2(2 * B, diff)
    theta = np.where(theta < 0, theta + np.pi, theta)
    theta = np.where((theta >= np.pi) | iso | flat, 0.0, theta)
    s1, s2 = np.sqrt(l1), np.sqrt(l2)
    coh = np.where(flat | (s1 + s2 == 0), 0.0, (s1 - s2) / np.where(s1 + s2 == 0, 1.0, s1 + s2))
    strength = np.where(flat, 0.0, l1)
    pos = theta / np.pi * n_a
    a = np.minimum(pos.astype(np.int64), n_a - 1)
    s = sum(((strength >= t).astype(np.int64) for t in m.s_thr), np.zeros(y.shape, np.int64))
    c = sum(((coh >= t).astype(np.int64) for t in m.c_thr), np.zeros(y.shape, np.int64))
    # FP32-vs-FP64 decisions can legitimately differ near a boundary; flag them (still counted in full-image totals).
    angle_edge = (np.abs(pos - np.round(pos)) <= 1e-4) & ~flat & ~iso
    s_edge, c_edge = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
    for t in m.s_thr:
        s_edge |= np.abs(strength - t) <= 1e-4 * t
    for t in m.c_thr:
        c_edge |= np.abs(coh - t) <= 1e-4 * t
    near = angle_edge | s_edge | c_edge
    if causes is not None:
        # isotropic within FP32 resolution: orientation is atan2 of rounding noise (the 1e-12 snap cannot catch it)
        causes["isotropic_orientation_indeterminate"] = (np.abs(diff) <= 1e-6 * tr) & (np.abs(2 * B) <= 1e-6 * tr) & ~flat
        causes["angle_bin_boundary"] = angle_edge
        causes["strength_threshold"] = s_edge
        causes["coherence_threshold"] = c_edge
    return (a * n_s + s) * n_c + c, near


def luma(rgb: np.ndarray) -> np.ndarray:
    return KR * rgb[..., 0] + KG * rgb[..., 1] + KB * rgb[..., 2]


def raisr(rgb_lr: np.ndarray, m: Model, hash_map: np.ndarray | None = None):
    """Returns (hr_rgb (2H,2W,3), hash (H,W), sensitive (H,W)). hash_map replays another classification."""
    rgb = np.asarray(rgb_lr, np.float64)
    y = luma(rgb)
    own, sensitive = features(y, m)
    hashes = own if hash_map is None else np.asarray(hash_map, np.int64)
    h, w = y.shape
    phases = np.zeros((h, w, 4))
    for tap, (dx, dy) in enumerate(m.offsets):
        phases += shift(y, dx, dy)[..., None] * m.weights[hashes, tap, :]
    cb = 0.5 + (rgb[..., 2] - y) / (2 * (1 - KB))
    cr = 0.5 + (rgb[..., 0] - y) / (2 * (1 - KR))
    out = np.zeros((2 * h, 2 * w, 3))
    for p in range(4):
        px, py = p & 1, p >> 1
        x0, y0 = (0 if px else -1), (0 if py else -1)
        fx, fy = (0.25 if px else 0.75), (0.25 if py else 0.75)

        def bil(c):
            top = (1 - fx) * shift(c, x0, y0) + fx * shift(c, x0 + 1, y0)
            bot = (1 - fx) * shift(c, x0, y0 + 1) + fx * shift(c, x0 + 1, y0 + 1)
            return (1 - fy) * top + fy * bot

        l, cbp, crp = phases[..., p], bil(cb) - 0.5, bil(cr) - 0.5
        r = l + 2 * (1 - KR) * crp
        b = l + 2 * (1 - KB) * cbp
        g = (l - KR * r - KB * b) / KG
        out[py::2, px::2] = np.stack([r, g, b], axis=2)
    return np.clip(out, 0.0, 1.0), own, sensitive


def baseline(rgb_lr: np.ndarray, name: str) -> np.ndarray:
    """Existing project kernels: raisr.interpolation (bilinear/bicubic), evaluation baselines (lanczos2)."""
    rgb = np.asarray(rgb_lr, np.float64)
    if name in ("bilinear", "bicubic"):
        from raisr.interpolation import upscale
        return np.clip(upscale(rgb, 2, name), 0.0, 1.0)
    from tools.evaluation.baselines.fsr1 import lanczos2
    return np.asarray(lanczos2(rgb.astype(np.float32)), np.float64)
