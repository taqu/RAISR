"""Per-bucket least-squares solving with deterministic sparse-bucket fallback.

Q h = V is solved without forming an inverse. Modes:
  reference : unconstrained; Cholesky-free `numpy.linalg.solve` when Q is full
              rank, otherwise minimum-norm pseudoinverse via eigh (rank recorded).
  tikhonov  : (Q + alpha I) h = V; alpha is scaled by trace(Q)/n if alpha_relative.
  dc        : equality-constrained min ||Xh-y||^2 s.t. sum(h) = 1 (KKT system).
Fallback hierarchy for buckets with < min_samples samples (pooled NORMAL EQUATIONS):
  0 own bucket, 1 pool over coherence, 2 pool over strength+coherence,
  3 pool over all hashes (per pixel type), 4 identity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RaisrConfig, SolverConfig

SOURCE_NAMES = ["own", "pooled_angle_strength_type", "pooled_angle_type",
                "pooled_global_type", "identity"]
SOLVER_NAMES = ["solve", "pinv", "tikhonov", "dc", "identity"]


class SolverError(RuntimeError):
    pass


@dataclass
class SolveResult:
    h: np.ndarray
    solver: int
    rank: int
    cond: float


def _eig_info(Q: np.ndarray, rtol: float):
    w = np.linalg.eigvalsh(Q)
    wmax = float(w[-1])
    if wmax <= 0:
        return 0, float("inf")
    rank = int(np.sum(w > rtol * wmax))
    wmin = float(w[w > rtol * wmax].min()) if rank else float("nan")
    return rank, wmax / wmin if rank else float("inf")


def solve_normal_equations(Q: np.ndarray, V: np.ndarray, cfg: SolverConfig) -> SolveResult:
    n = Q.shape[0]
    rank, cond = _eig_info(Q, cfg.rank_rtol)
    if cfg.mode == "reference":
        if rank == n:
            h = np.linalg.solve(Q, V)
            return SolveResult(h, 0, rank, cond)
        w, U = np.linalg.eigh(Q)
        keep = w > cfg.rank_rtol * max(w[-1], 0.0)
        if not keep.any():
            return SolveResult(np.zeros(n), 1, 0, cond)
        Uk = U[:, keep]
        return SolveResult(Uk @ ((Uk.T @ V) / w[keep]), 1, rank, cond)
    alpha = cfg.alpha * (np.trace(Q) / n if cfg.alpha_relative else 1.0)
    Qa = Q + alpha * np.eye(n) if alpha > 0 else Q
    if cfg.mode == "tikhonov":
        if alpha <= 0 or np.trace(Q) <= 0:
            return SolveResult(np.zeros(n), 2, rank, cond)
        return SolveResult(np.linalg.solve(Qa, V), 2, rank, cond)
    # dc: KKT [[Qa, 1], [1^T, 0]] [h; mu] = [V; 1]
    K = np.zeros((n + 1, n + 1))
    K[:n, :n] = Qa
    K[:n, n] = 1.0
    K[n, :n] = 1.0
    rhs = np.append(V, 1.0)
    sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
    h = sol[:n]
    return SolveResult(h, 3, rank, cond)


def solve_filter_bank(Q: np.ndarray, V: np.ndarray, counts: np.ndarray, target_sq: np.ndarray,
                      cfg: RaisrConfig):
    """Solve all buckets.

    Returns (weights flat (F, taps) float64, stats dict of (F,) arrays).
    """
    fcfg, scfg = cfg.features, cfg.solver
    A, S, C, T = fcfg.angle_bins, fcfg.strength_bins, fcfg.coherence_bins, cfg.pixel_types
    F, taps = Q.shape[0], Q.shape[1]
    if F != A * S * C * T:
        raise SolverError("accumulator size does not match configuration")
    min_n = max(int(scfg.min_samples), 1)
    Q6 = Q.reshape(A, S, C, T, taps, taps)
    V5 = V.reshape(A, S, C, T, taps)
    n4 = counts.reshape(A, S, C, T)
    y4 = target_sq.reshape(A, S, C, T)

    cache: dict[tuple, tuple[SolveResult, float]] = {}

    def solved(level: int, key: tuple):
        ck = (level, key)
        if ck in cache:
            return cache[ck]
        a, s, c, t = key
        if level == 0:
            q, v, n, ysq = Q6[a, s, c, t], V5[a, s, c, t], n4[a, s, c, t], y4[a, s, c, t]
        elif level == 1:
            q, v, n, ysq = Q6[a, s, :, t].sum(0), V5[a, s, :, t].sum(0), n4[a, s, :, t].sum(), y4[a, s, :, t].sum()
        elif level == 2:
            q, v, n, ysq = (Q6[a, :, :, t].sum((0, 1)), V5[a, :, :, t].sum((0, 1)),
                            n4[a, :, :, t].sum(), y4[a, :, :, t].sum())
        else:
            q, v, n, ysq = (Q6[..., t, :, :].sum((0, 1, 2)), V5[..., t, :].sum((0, 1, 2)),
                            n4[..., t].sum(), y4[..., t].sum())
        if n < min_n:
            cache[ck] = (None, n)
            return cache[ck]
        res = solve_normal_equations(q, v, scfg)
        if not np.all(np.isfinite(res.h)):
            raise SolverError(f"non-finite coefficients for pooled bucket {ck}")
        mse = max(float(ysq - 2 * res.h @ v + res.h @ q @ res.h), 0.0) / n
        cache[ck] = ((res, mse), n)
        return cache[ck]

    center = taps // 2
    W = np.zeros((F, taps))
    stats = {k: np.zeros(F) for k in ("count", "coeff_sum", "coeff_min", "coeff_max", "l1", "l2",
                                      "cond", "rank", "residual")}
    stats["solver"] = np.zeros(F, dtype=np.int8)
    stats["fallback"] = np.zeros(F, dtype=np.int8)
    for fid in range(F):
        t = fid % T
        r = fid // T
        c = r % C
        r //= C
        s = r % S
        a = r // S
        key = (a, s, c, t)
        chosen = None
        for level in range(4):
            got, _ = solved(level, key)
            if got is not None:
                chosen, src = got, level
                break
        if chosen is None:
            h = np.zeros(taps)
            h[center] = 1.0
            solver, rank, cond, mse, src = 4, 0, 1.0, float("nan"), 4
        else:
            res, mse = chosen
            h, solver, rank, cond = res.h, res.solver, res.rank, res.cond
        if not np.all(np.isfinite(h)):
            raise SolverError(f"non-finite coefficients in filter {fid}")
        W[fid] = h
        stats["count"][fid] = n4[a, s, c, t]
        stats["coeff_sum"][fid] = h.sum()
        stats["coeff_min"][fid] = h.min()
        stats["coeff_max"][fid] = h.max()
        stats["l1"][fid] = np.abs(h).sum()
        stats["l2"][fid] = np.sqrt((h * h).sum())
        stats["cond"][fid] = cond
        stats["rank"][fid] = rank
        stats["residual"][fid] = mse
        stats["solver"][fid] = solver
        stats["fallback"][fid] = src
    return W, stats
