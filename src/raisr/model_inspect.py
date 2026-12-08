"""Model inspection and filter-bank visualization."""
from __future__ import annotations

import numpy as np

from .image_io import save_image
from .model import RaisrModel
from .solver import SOLVER_NAMES, SOURCE_NAMES


def inspect_text(model: RaisrModel) -> str:
    m = model.metadata
    L = ["== metadata =="]
    for k, v in m.items():
        if k != "config":
            L.append(f"{k}: {v}")
    w = model.weights
    L += ["", "== weights ==", f"shape: {w.shape}  dtype(master): float64",
          f"filters: {w.reshape(-1, w.shape[-1] * w.shape[-2]).shape[0]}  "
          f"min={w.min():.5g} max={w.max():.5g} |w|_mean={np.abs(w).mean():.5g}"]
    st = model.stats
    if st:
        cnt = st["count"]
        L += ["", "== bucket occupancy ==",
              f"total samples: {int(cnt.sum())}  active buckets: {int((cnt > 0).sum())}  "
              f"empty buckets: {int((cnt == 0).sum())}  (of {cnt.size})",
              f"samples per active bucket: min={int(cnt[cnt > 0].min()) if (cnt > 0).any() else 0} "
              f"median={float(np.median(cnt[cnt > 0])) if (cnt > 0).any() else 0:.0f} max={int(cnt.max())}"]
        L += ["", "== fallback usage =="]
        for i, name in enumerate(SOURCE_NAMES):
            L.append(f"{name}: {int((st['fallback'] == i).sum())}")
        L += ["", "== solver usage =="]
        for i, name in enumerate(SOLVER_NAMES):
            L.append(f"{name}: {int((st['solver'] == i).sum())}")
        own = st["fallback"] == 0
        if own.any():
            cond = st["cond"][own]
            L += ["", "== own-bucket filter statistics ==",
                  f"coeff sum: min={st['coeff_sum'][own].min():.4f} max={st['coeff_sum'][own].max():.4f}",
                  f"L2 norm: median={np.median(st['l2'][own]):.4f} max={st['l2'][own].max():.4f}",
                  f"condition number: median={np.median(cond):.3g} max={np.max(cond):.3g}",
                  f"rank-deficient own buckets: {int((st['rank'][own] < model.filter_size ** 2).sum())}",
                  f"training residual (MSE): median={np.nanmedian(st['residual'][own]):.3g}"]
    return "\n".join(L)


def filter_bank_image(model: RaisrModel, pixel_type: int = 0, cell: int = 8) -> np.ndarray:
    """Grid image: rows = angle bins, columns = (strength, coherence) buckets for one pixel type.
    Each filter is shown with a shared symmetric scale (gray = 0). Visualization only."""
    w = model.weights[:, :, :, pixel_type]  # (A,S,C,fs,fs)
    A, S, C, fs, _ = w.shape
    scale = np.abs(w).max() or 1.0
    g = 1
    img = np.ones((A * (fs + g), S * C * (fs + g)))
    for a in range(A):
        for s in range(S):
            for c in range(C):
                y, x = a * (fs + g), (s * C + c) * (fs + g)
                img[y:y + fs, x:x + fs] = 0.5 + 0.5 * w[a, s, c] / scale
    return np.kron(np.clip(img, 0, 1), np.ones((cell, cell)))


def save_filter_bank(model: RaisrModel, path_prefix: str) -> list[str]:
    paths = []
    for t in range(model.weights.shape[3]):
        p = f"{path_prefix}_type{t}.png"
        save_image(p, filter_bank_image(model, t))
        paths.append(p)
    return paths
