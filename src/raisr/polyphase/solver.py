"""Multi-output least squares: Q W = V with W (taps, R), R = 4 (shared hash) or 1 (per-phase hash).

Never forms an inverse. Modes: reference (unconstrained, min-norm pinv when rank deficient),
tikhonov ((Q + reg*scale*I) W = V, scale = max(trace(Q)/taps, 1e-12)), dc (per-column sum(W[:, r]) = 1
via a KKT system with matrix right-hand side). Sparse buckets fall back to POOLED normal equations:
0 exact hash, 1 pooled over coherence, 2 pooled over strength+coherence, 3 global, 4 bilinear phase filter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PolySolverSpec

SOURCE_NAMES = ["exact_hash", "pooled_angle_strength", "pooled_angle", "pooled_global", "bilinear_phase_filter"]
SOLVER_NAMES = ["solve", "pinv", "tikhonov", "dc", "bilinear_fallback", "bilinear_prior", "constrained"]
EPS = 1e-12


class PolySolverError(RuntimeError):
    pass


@dataclass
class MultiSolve:
    W: np.ndarray
    solver: int
    rank: int
    cond: float
    reg_abs: float


def _eig_info(Q: np.ndarray, rtol: float):
    w = np.linalg.eigvalsh(Q)
    wmax = float(w[-1])
    if wmax <= 0:
        return 0, float("inf")
    keep = w > rtol * wmax
    return int(keep.sum()), wmax / float(w[keep].min())


def phase_moment_targets(phases) -> np.ndarray:
    """Target (dx, dy) first moments per output phase for half-pixel 2x: -0.25 for phase bit 0, +0.25 for 1."""
    return np.array([[0.5 * (p & 1) - 0.25, 0.5 * (p >> 1) - 0.25] for p in phases]).T   # (2, R)


def tap_offsets(taps: int):
    """(dx, dy) LR offsets of the row-major taps of a square filter."""
    fs = int(round(taps ** 0.5))
    r = fs // 2
    ty, tx = np.divmod(np.arange(taps), fs)
    return (tx - r).astype(float), (ty - r).astype(float)


def solve_multi(Q: np.ndarray, V: np.ndarray, spec: PolySolverSpec, prior: np.ndarray | None = None,
                phases=(0, 1, 2, 3)) -> MultiSolve:
    """Solve Q W = V (+ regularisation / equality constraints) for R columns; never forms an inverse.

    prior (T, R): bilinear prior for spec.prior_strength. phases: output phase of each column (for the
    first-moment targets). Equality constraints (DC, first moments) use a KKT system with a matrix RHS."""
    if not (np.all(np.isfinite(Q)) and np.all(np.isfinite(V))):
        raise PolySolverError("non-finite normal equations")
    T = Q.shape[0]
    V = V.reshape(T, -1)
    rank, cond = _eig_info(Q, spec.rank_rtol)
    scale = max(np.trace(Q) / T, EPS)
    reg_abs = spec.regularization * scale if spec.regularization > 0 else 0.0
    pr_abs = spec.prior_strength * scale if (spec.prior_strength > 0 and prior is not None) else 0.0
    dc = spec.dc or spec.mode == "dc"
    fm = spec.first_moment
    A = Q + (reg_abs + pr_abs) * np.eye(T) if (reg_abs + pr_abs) > 0 else Q
    rhs = V + pr_abs * np.asarray(prior).reshape(T, -1) if pr_abs > 0 else V
    if not (dc or fm):
        if reg_abs == 0 and pr_abs == 0:                       # unconstrained reference (Phase 1 behaviour)
            if rank == T:
                return MultiSolve(np.linalg.solve(Q, V), 0, rank, cond, 0.0)
            w, U = np.linalg.eigh(Q)
            keep = w > spec.rank_rtol * max(w[-1], 0.0)
            if not keep.any():
                return MultiSolve(np.zeros_like(V), 1, 0, cond, 0.0)
            Uk = U[:, keep]
            return MultiSolve(Uk @ ((Uk.T @ V) / w[keep, None]), 1, rank, cond, 0.0)
        try:
            W = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            W = np.linalg.lstsq(A, rhs, rcond=None)[0]
        return MultiSolve(W, 5 if pr_abs > 0 else 2, rank, cond, reg_abs + pr_abs)
    rows = [np.ones(T)]
    d = [np.ones(rhs.shape[1])]
    if fm:
        dx, dy = tap_offsets(T)
        mt = phase_moment_targets(phases)
        rows += [dx, dy]
        d += [mt[0], mt[1]]
    Cm = np.vstack(rows)                                       # (k, T)
    k = Cm.shape[0]
    K = np.zeros((T + k, T + k))
    K[:T, :T] = A
    K[:T, T:] = Cm.T
    K[T:, :T] = Cm
    R = np.vstack([rhs, np.vstack(d)])
    W = np.linalg.lstsq(K, R, rcond=None)[0][:T]
    code = 3 if (not fm and reg_abs == 0 and pr_abs == 0) or (not fm and mode_is_plain_dc(spec)) else 6
    return MultiSolve(W, code, rank, cond, reg_abs + pr_abs)


def mode_is_plain_dc(spec: PolySolverSpec) -> bool:
    return spec.mode == "dc"        # Phase 1 'dc' mode (with its optional Tikhonov term) keeps solver code 3


def directly_solvable(n: int, rank: int, cond: float, T: int, spec: PolySolverSpec) -> bool:
    """Eligibility is NOT sample count alone (spec 16.3): rank and condition number are configurable criteria."""
    if n < max(int(spec.min_samples), 1):
        return False
    if spec.min_rank_fraction > 0 and rank < spec.min_rank_fraction * T:
        return False
    if spec.max_cond > 0 and (rank < T or cond > spec.max_cond):    # rank-deficient == infinite condition number
        return False
    return True


def solve_bank(Q: np.ndarray, V: np.ndarray, counts: np.ndarray, target_sq: np.ndarray,
               spec: PolySolverSpec, fallback: np.ndarray, A_: int, S_: int, C_: int):
    """Q (A,S,C,J,T,T), V (A,S,C,J,T,R), counts (A,S,C,J), target_sq (A,S,C,J,R); fallback (T,4)."""
    J, T, R = Q.shape[3], Q.shape[-1], V.shape[-1]
    cache: dict = {}

    def run(q, v, n, ysq, j):
        """Eligibility check + solve for one (possibly pooled) system; None if not directly solvable."""
        if n < max(int(spec.min_samples), 1):
            return None
        rank, cond = _eig_info(q, spec.rank_rtol)
        if not directly_solvable(n, rank, cond, T, spec):
            return None
        phases = (0, 1, 2, 3) if R == 4 else (j,)
        prior = fallback if R == 4 else fallback[:, j:j + 1]
        res = solve_multi(q, v, spec, prior, phases)
        if not np.all(np.isfinite(res.W)):
            raise PolySolverError("non-finite coefficients")
        return res, _residual(res.W, q, v, ysq, n)

    def pooled(level: int, a: int, s: int, j: int):
        key = (level, a if level < 3 else 0, s if level < 2 else 0, j)
        if key in cache:
            return cache[key]
        sl = {1: (a, s, slice(None), j), 2: (a, slice(None), slice(None), j),
              3: (slice(None), slice(None), slice(None), j)}[level]
        q = Q[sl].reshape(-1, T, T).sum(0)
        v = V[sl].reshape(-1, T, R).sum(0)
        n = int(counts[sl].sum())
        ysq = target_sq[sl].reshape(-1, R).sum(0)
        out = run(q, v, n, ysq, j)
        cache[key] = out
        return out

    W = np.zeros((A_, S_, C_, J, T, R))
    shape4 = (A_, S_, C_, J)
    st = dict(source=np.zeros(shape4, np.int8), solver=np.zeros(shape4, np.int8), rank=np.zeros(shape4),
              cond=np.zeros(shape4), reg=np.zeros(shape4), residual=np.full(shape4 + (R,), np.nan))
    for a in range(A_):
        for s in range(S_):
            for c in range(C_):
                for j in range(J):
                    n = int(counts[a, s, c, j])
                    got = run(Q[a, s, c, j], V[a, s, c, j], n, target_sq[a, s, c, j], j)
                    src = 0
                    if got is None:
                        for level in (1, 2, 3):
                            got = pooled(level, a, s, j)
                            if got is not None:
                                src = level
                                break
                    idx = (a, s, c, j)
                    if got is None:
                        W[idx] = fallback[:, j:j + 1] if R == 1 else fallback
                        st["solver"][idx], st["source"][idx] = 4, 4
                        st["rank"][idx], st["cond"][idx] = 0, 1.0
                    else:
                        res, resid = got
                        W[idx] = res.W
                        st["solver"][idx], st["source"][idx] = res.solver, src
                        st["rank"][idx], st["cond"][idx], st["reg"][idx] = res.rank, res.cond, res.reg_abs
                        st["residual"][idx] = resid
    if not np.all(np.isfinite(W)):
        raise PolySolverError("non-finite coefficients in solved bank")
    return W, st


def _residual(W, Q, V, ysq, n):
    """Per-column training MSE (unregularized): (y'y - 2 w'v + w'Qw)/n."""
    r = ysq - 2 * np.einsum("tr,tr->r", W, V) + np.einsum("tr,ts,sr->r", W, Q, W)
    return np.maximum(r, 0.0) / max(n, 1)


def bank_to_model_arrays(W, st, counts, shared: bool):
    """-> weights (hash, taps, 4) in the canonical runtime layout and stats dict of (hash, 4) arrays."""
    A, S, C = W.shape[:3]
    Hc, T = A * S * C, W.shape[-2]
    if shared:
        w = W[..., 0, :, :].reshape(Hc, T, 4)
        bc = lambda x: np.repeat(x.reshape(Hc, 1), 4, axis=1)
        resid = st["residual"][..., 0, :].reshape(Hc, 4)
        count = bc(counts[..., 0])
    else:
        w = W[..., 0].reshape(Hc, 4, T).transpose(0, 2, 1)
        bc = lambda x: x.reshape(Hc, 4)
        resid = st["residual"][..., 0].reshape(Hc, 4)
        count = counts.reshape(Hc, 4)
    stats = dict(count=count.astype(np.int64),
                 coeff_sum=w.sum(1), coeff_min=w.min(1), coeff_max=w.max(1),
                 l1=np.abs(w).sum(1), l2=np.sqrt((w ** 2).sum(1)),
                 rank=bc(st["rank"]), cond=bc(st["cond"]), residual=resid,
                 solver=bc(st["solver"]).astype(np.int8), reg=bc(st["reg"]),
                 fallback=bc(st["source"]).astype(np.int8))
    return np.ascontiguousarray(w), stats
