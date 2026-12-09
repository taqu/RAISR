"""Phase-difference objective and its mathematical properties (spec 25).

L(W) = ||XW - Y||^2 + beta ||(XW - Y) D||^2 = tr(R S R') with R = XW - Y (N x 4) and S = I + beta D D' (positive definite).
Stationarity of the UNCONSTRAINED problem: X'R S = 0 and S is invertible, hence X'R = 0, i.e. the minimiser equals the
ordinary multi-output least-squares solution for every beta. A coupled constraint set (or a prior) is required for the
term to change anything. `solve_weighted_outputs` solves the general problem with a Kronecker/KKT system so both facts
can be tested numerically (it is a research tool for small T, not a production solver).
"""
from __future__ import annotations

import numpy as np

# columns: P1-P0, P2-P0, P3-P1, P3-P2   (phase order P0..P3 = rows)
D_MATRIX = np.array([[-1, -1, 0, 0],
                     [1, 0, -1, 0],
                     [0, 1, 0, -1],
                     [0, 0, 1, 1]], dtype=float)


def output_weight_matrix(beta: float) -> np.ndarray:
    return np.eye(4) + beta * D_MATRIX @ D_MATRIX.T


def solve_weighted_outputs(Q: np.ndarray, V: np.ndarray, beta: float, dc: bool = False,
                           prior: np.ndarray | None = None, prior_strength: float = 0.0) -> np.ndarray:
    """argmin tr((XW-Y) S (XW-Y)') [+ a ||W - prior||_F^2] [s.t. sum(W[:, p]) = 1 for all p]. Q = X'X, V = X'Y."""
    T, R = V.shape
    S = output_weight_matrix(beta)
    A = np.kron(S, Q)                                   # vec is column-major: vec(Q W S) = (S' (x) Q) vec(W)
    rhs = (V @ S).reshape(-1, order="F")
    if prior_strength > 0 and prior is not None:
        A = A + prior_strength * np.eye(T * R)
        rhs = rhs + prior_strength * prior.reshape(-1, order="F")
    if dc:
        Cm = np.kron(np.eye(R), np.ones((1, T)))        # (R, T*R): column sums
        K = np.block([[A, Cm.T], [Cm, np.zeros((R, R))]])
        rhs = np.concatenate([rhs, np.ones(R)])
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0][:T * R]
    else:
        sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return sol.reshape(T, R, order="F")
