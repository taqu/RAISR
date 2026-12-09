"""Sparse filter support: dense expansion and explicit-offset inference."""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Dense expansion
# ---------------------------------------------------------------------------

def expand_sparse_weights(
    weights: np.ndarray,
    offsets: Sequence[tuple[int, int]],
    radius: int = 2,
) -> np.ndarray:
    """Expand sparse (H, T, 4) weights to dense (H, (2*radius+1)^2, 4) with zeros at inactive taps.

    Parameters
    ----------
    weights:
        (H, T, 4) sparse weights array; axis 1 must match len(offsets).
    offsets:
        Sequence of (dx, dy) pairs in canonical row-major order matching weights[:,tap,:].
    radius:
        Half-side of the dense bounding box.  size = 2*radius+1.

    Returns
    -------
    dense : (H, size^2, 4) ndarray
    """
    offsets = list(offsets)
    T = len(offsets)
    if weights.shape[1] != T:
        raise ValueError(
            f"len(offsets)={T} does not match weights.shape[1]={weights.shape[1]}"
        )
    # Check for duplicates
    if len(set(offsets)) != T:
        raise ValueError("duplicate offsets found in offsets list")
    # Check bounds
    size = 2 * radius + 1
    for dx, dy in offsets:
        if abs(dx) > radius or abs(dy) > radius:
            raise ValueError(
                f"offset ({dx},{dy}) is out of bounds for radius={radius} "
                f"(bounding box {size}x{size})"
            )
    H = weights.shape[0]
    dense = np.zeros((H, size * size, 4), dtype=weights.dtype)
    for tap_idx, (dx, dy) in enumerate(offsets):
        dense_idx = (dy + radius) * size + (dx + radius)
        dense[:, dense_idx, :] = weights[:, tap_idx, :]
    return dense


# ---------------------------------------------------------------------------
# Scalar reference implementation
# ---------------------------------------------------------------------------

def filter_sparse_scalar(
    lr_luma: np.ndarray,
    hash_map: np.ndarray,
    weights: np.ndarray,
    offsets: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Pure Python scalar reference for explicit-offset sparse filtering.

    Parameters
    ----------
    lr_luma : (H, W) float64
    hash_map : (H, W) shared hash or (H, W, 4) per-phase hashes
    weights : (hash_count, T, 4) where T = len(offsets)
    offsets : sequence of (dx, dy) pairs

    Returns
    -------
    out : (H, W, 4) filtered phases
    """
    lr_luma = np.asarray(lr_luma, dtype=np.float64)
    offsets = list(offsets)
    H, W = lr_luma.shape
    T = len(offsets)
    shared = hash_map.ndim == 2
    out = np.zeros((H, W, 4), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            # Gather patch values using clamp-to-edge
            patch = np.empty(T, dtype=np.float64)
            for t, (dx, dy) in enumerate(offsets):
                sy = max(0, min(H - 1, y + dy))
                sx = max(0, min(W - 1, x + dx))
                patch[t] = lr_luma[sy, sx]
            for p in range(4):
                h = int(hash_map[y, x]) if shared else int(hash_map[y, x, p])
                out[y, x, p] = float(patch @ weights[h, :, p])
    return out


# ---------------------------------------------------------------------------
# Vectorized implementation
# ---------------------------------------------------------------------------

def filter_sparse(
    lr_luma: np.ndarray,
    hash_map: np.ndarray,
    weights: np.ndarray,
    offsets: Sequence[tuple[int, int]],
    tile_rows: int = 32,
    timer=None,
) -> np.ndarray:
    """Explicit-offset sparse filtering (no rectangular window assumption).

    Parameters
    ----------
    lr_luma : (H, W) float64
    hash_map : (H, W) shared hash or (H, W, 4) per-phase hashes
    weights : (hash_count, T, 4) where T = len(offsets)
    offsets : sequence of (dx, dy) pairs
    tile_rows : LR rows per filtering strip
    timer : optional NullTimer

    Returns
    -------
    out : (H, W, 4) filtered phases, clamp-to-edge boundary
    """
    from .diagnostics import NullTimer
    timer = timer or NullTimer()
    lr_luma = np.asarray(lr_luma, dtype=np.float64)
    offsets = list(offsets)
    H, W = lr_luma.shape
    T = len(offsets)
    shared = hash_map.ndim == 2
    if tile_rows < 1:
        raise ValueError("tile_rows must be >= 1")

    # Precompute clamped gather coordinates for each offset
    # We will tile over rows; for each tile y0..y1 we gather pixel coords
    out = np.empty((H, W, 4), dtype=np.float64)

    # Column indices (clamped): shape (W, T)
    xs = np.arange(W, dtype=np.intp)
    dx_arr = np.array([dx for dx, dy in offsets], dtype=np.intp)
    dy_arr = np.array([dy for dx, dy in offsets], dtype=np.intp)

    # col_coords: (W, T) — column gather coords (clamped)
    col_coords = np.clip(xs[:, None] + dx_arr[None, :], 0, W - 1)  # (W, T)

    for y0 in range(0, H, tile_rows):
        y1 = min(H, y0 + tile_rows)
        rows = y1 - y0

        with timer.stage("lr_patch_extraction"):
            # row_coords: (rows, T) — row gather coords (clamped)
            ys = np.arange(y0, y1, dtype=np.intp)
            row_coords = np.clip(ys[:, None] + dy_arr[None, :], 0, H - 1)  # (rows, T)

            # patches: (rows, W, T)
            # For each (y, x, tap): lr_luma[row_coords[y-y0, tap], col_coords[x, tap]]
            # Use advanced indexing: lr_luma[row_coords[:, None, :], col_coords[None, :, :]]
            patches = lr_luma[row_coords[:, None, :], col_coords[None, :, :]]  # (rows, W, T)

            # Reshape to (rows*W, T)
            patches_flat = patches.reshape(rows * W, T)

        if shared:
            h_flat = hash_map[y0:y1].reshape(-1)  # (rows*W,)
        else:
            h_flat = hash_map[y0:y1].reshape(-1, 4)  # (rows*W, 4)

        with timer.stage("coefficient_access"):
            order = np.argsort(h_flat if shared else h_flat[:, 0], kind="stable")

        res = np.empty((rows * W, 4), dtype=np.float64)

        with timer.stage("adaptive_filtering"):
            if shared:
                uniq, start = np.unique(h_flat[order], return_index=True)
                bounds = list(start) + [h_flat.size]
                for k, u in enumerate(uniq):
                    idx = order[bounds[k]:bounds[k + 1]]
                    res[idx] = patches_flat[idx] @ weights[u]  # (n, T) @ (T, 4)
            else:
                for p in range(4):
                    hp = h_flat[:, p]
                    ord_p = np.argsort(hp, kind="stable")
                    uniq_p, start_p = np.unique(hp[ord_p], return_index=True)
                    bounds_p = list(start_p) + [hp.size]
                    for k, u in enumerate(uniq_p):
                        idx = ord_p[bounds_p[k]:bounds_p[k + 1]]
                        res[idx, p] = patches_flat[idx] @ weights[u, :, p]

        out[y0:y1] = res.reshape(rows, W, 4)

    return out


# ---------------------------------------------------------------------------
# Training residual computation
# ---------------------------------------------------------------------------

def compute_training_residuals(acc, weights: np.ndarray) -> dict:
    """Compute per-hash SSE, MSE, and PSNR from an accumulator and solved weights.

    Parameters
    ----------
    acc : PolyAccumulator with Q (H,T,T), V (H,T,4), target_sq (H,4), counts (H,)
    weights : (H, T, 4) solved weights array

    Returns
    -------
    dict with keys: 'sse' (H,4), 'mse' (H,4), 'psnr' (H,4), 'counts' (H,)
    """
    W = np.asarray(weights, dtype=np.float64)
    Q = np.asarray(acc.Q, dtype=np.float64)   # (H, T, T)
    V = np.asarray(acc.V, dtype=np.float64)   # (H, T, 4)
    ts = np.asarray(acc.target_sq, dtype=np.float64)  # (H, 4)
    counts = np.asarray(acc.counts, dtype=np.float64)  # (H,)

    H = W.shape[0]
    # SSE[h, p] = W[h,:,p]^T Q[h] W[h,:,p] - 2 W[h,:,p]^T V[h,:,p] + target_sq[h,p]
    # Vectorised over h and p
    WQW = np.einsum("htp,hts,hsp->hp", W, Q, W)   # (H, 4)
    WV = np.einsum("htp,htp->hp", W, V)             # (H, 4)
    sse = WQW - 2.0 * WV + ts                        # (H, 4)

    # Numerical conditioning check
    neg_mask = sse < -1e-10
    if neg_mask.any():
        warnings.warn(
            f"compute_training_residuals: {neg_mask.sum()} SSE values are < -1e-10 "
            "(numerical conditioning issue); clamping to 0.",
            RuntimeWarning,
            stacklevel=2,
        )
    sse = np.maximum(sse, 0.0)

    n = np.maximum(counts[:, None], 1.0)
    mse = sse / n

    # PSNR: 10 * log10(1 / mse), inf when mse == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        psnr = np.where(mse == 0.0, np.inf, 10.0 * np.log10(1.0 / np.maximum(mse, 1e-100)))

    return dict(sse=sse, mse=mse, psnr=psnr, counts=acc.counts)
