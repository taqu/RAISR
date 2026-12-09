import numpy as np
import pytest

from raisr.polyphase.config import PolySolverSpec
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from raisr.polyphase.phase_consistency import D_MATRIX, output_weight_matrix, solve_weighted_outputs
from raisr.polyphase.solver import (directly_solvable, phase_moment_targets, solve_bank, solve_multi, tap_offsets)

T = 25


def problem(rng, n=3000, deficient=False):
    X = rng.random((n, T))
    if deficient:
        X[:, 7] = X[:, 6]
    W = rng.standard_normal((T, 4))
    Y = X @ W + 0.01 * rng.standard_normal((n, 4))
    return X, Y, W, X.T @ X, X.T @ Y


def test_tikhonov_equals_closed_form_ridge(rng):
    X, Y, _, Q, V = problem(rng)
    reg = 1e-3
    got = solve_multi(Q, V, PolySolverSpec(mode="tikhonov", regularization=reg)).W
    alpha = reg * np.trace(Q) / T
    np.testing.assert_allclose(got, np.linalg.solve(Q + alpha * np.eye(T), V), atol=1e-10)
    assert np.linalg.norm(got) < np.linalg.norm(solve_multi(Q, V, PolySolverSpec()).W)


def test_bilinear_prior_limits(rng):
    X, Y, _, Q, V = problem(rng)
    prior = bilinear_phase_filters(5)
    weak = solve_multi(Q, V, PolySolverSpec(mode="prior", prior_strength=1e-12), prior).W
    np.testing.assert_allclose(weak, solve_multi(Q, V, PolySolverSpec()).W, atol=1e-5)
    strong = solve_multi(Q, V, PolySolverSpec(mode="prior", prior_strength=1e9), prior).W
    np.testing.assert_allclose(strong, prior, atol=1e-5)
    mid = solve_multi(Q, V, PolySolverSpec(mode="prior", prior_strength=1e-2), prior)
    a = 1e-2 * np.trace(Q) / T
    np.testing.assert_allclose(mid.W, np.linalg.solve(Q + a * np.eye(T), V + a * prior), atol=1e-9)   # (Q+aI)W = V+aW_prior
    assert mid.solver == 5 and mid.reg_abs == pytest.approx(a)


def test_prior_shrinks_towards_bilinear_and_reduces_coefficients_on_sparse_systems(rng):
    X = rng.random((40, T))                                    # 40 samples for 25 taps: poorly determined
    Y = X @ rng.standard_normal((T, 4))
    Q, V = X.T @ X, X.T @ Y
    prior = bilinear_phase_filters(5)
    ref = solve_multi(Q, V, PolySolverSpec()).W
    reg = solve_multi(Q, V, PolySolverSpec(mode="prior", prior_strength=1e-2), prior).W
    assert np.abs(reg - prior).max() < np.abs(ref - prior).max()


def test_dc_constraint_per_phase_with_every_solver(rng):
    _, _, _, Q, V = problem(rng)
    prior = bilinear_phase_filters(5)
    for spec in (PolySolverSpec(mode="dc"), PolySolverSpec(mode="tikhonov", regularization=1e-4, dc=True),
                 PolySolverSpec(mode="prior", prior_strength=1e-3, dc=True), PolySolverSpec(dc=True)):
        W = solve_multi(Q, V, spec, prior).W
        np.testing.assert_allclose(W.sum(0), 1.0, atol=1e-9)


def test_first_moment_constraints_hold_and_target_offsets(rng):
    _, _, _, Q, V = problem(rng)
    spec = PolySolverSpec(dc=True, first_moment=True)
    r = solve_multi(Q, V, spec)
    dx, dy = tap_offsets(T)
    tgt = phase_moment_targets((0, 1, 2, 3))
    np.testing.assert_allclose(r.W.sum(0), 1, atol=1e-9)
    np.testing.assert_allclose(dx @ r.W, tgt[0], atol=1e-9)
    np.testing.assert_allclose(dy @ r.W, tgt[1], atol=1e-9)
    assert tgt[0].tolist() == [-0.25, 0.25, -0.25, 0.25] and tgt[1].tolist() == [-0.25, -0.25, 0.25, 0.25]
    assert r.solver == 6
    one = solve_multi(Q, V[:, 2:3], spec, None, phases=(2,))                 # per-phase column keeps its own targets
    assert (dx @ one.W)[0] == pytest.approx(-0.25) and (dy @ one.W)[0] == pytest.approx(0.25)


def test_first_moment_reproduces_affine_fields_in_the_interior(rng):
    _, _, _, Q, V = problem(rng)
    W = solve_multi(Q, V, PolySolverSpec(dc=True, first_moment=True)).W
    n = 32
    y, x = np.mgrid[0:n, 0:n].astype(float)
    f = 0.2 + 0.013 * x - 0.007 * y                                      # affine LR field
    from raisr.polyphase.patches import padded_window_view
    win = padded_window_view(f, 5).reshape(n, n, -1)
    out = np.einsum("yxk,kp->yxp", win, W)
    for p in range(4):
        px, py = p & 1, p >> 1
        exp = 0.2 + 0.013 * (x + 0.5 * px - 0.25) - 0.007 * (y + 0.5 * py - 0.25)
        np.testing.assert_allclose(out[3:-3, 3:-3, p], exp[3:-3, 3:-3], atol=1e-10)     # interior only


def test_singular_system_gets_finite_minimum_norm_or_regularized_solution(rng):
    _, _, _, Q, V = problem(rng, deficient=True)
    ref = solve_multi(Q, V, PolySolverSpec())
    assert ref.rank == T - 1 and ref.solver == 1 and np.isfinite(ref.W).all()
    tk = solve_multi(Q, V, PolySolverSpec(mode="tikhonov", regularization=1e-6))
    assert np.isfinite(tk.W).all() and tk.solver == 2
    with pytest.raises(Exception):
        bad = Q.copy(); bad[0, 0] = np.inf
        solve_multi(bad, V, PolySolverSpec())


def test_eligibility_uses_rank_and_conditioning_not_only_sample_count():
    s = PolySolverSpec(min_samples=100, max_cond=1e6, min_rank_fraction=0.9)
    assert directly_solvable(500, 25, 1e3, 25, s)
    assert not directly_solvable(50, 25, 1e3, 25, s)                      # too few samples
    assert not directly_solvable(10_000, 25, 1e9, 25, s)                  # many samples but ill-conditioned
    assert not directly_solvable(10_000, 10, 1e3, 25, s)                  # many samples but low rank
    assert directly_solvable(10_000, 25, 1e12, 25, PolySolverSpec(min_samples=100))   # criteria off by default


def test_solve_bank_conditioning_gate_triggers_pooled_fallback(rng):
    A, S, C = 2, 1, 2
    bil = bilinear_phase_filters(5)
    Q, V = np.zeros((A * S * C, T, T)), np.zeros((A * S * C, T, 4))
    n, ysq = np.zeros(4, np.int64), np.zeros((4, 4))
    Wt = rng.standard_normal((T, 4))
    for h in range(4):
        X = rng.random((400, T))
        if h == 0:
            X[:, 1] = X[:, 0] + 1e-9 * rng.random(400)           # nearly collinear -> huge condition number
        Y = X @ Wt
        Q[h], V[h], n[h], ysq[h] = X.T @ X, X.T @ Y, 400, (Y ** 2).sum(0)
    args = (Q.reshape(A, S, C, 1, T, T), V.reshape(A, S, C, 1, T, 4), n.reshape(A, S, C, 1), ysq.reshape(A, S, C, 1, 4))
    _, st_open = solve_bank(*args, PolySolverSpec(min_samples=100), bil, A, S, C)
    _, st_gate = solve_bank(*args, PolySolverSpec(min_samples=100, max_cond=1e8), bil, A, S, C)
    assert st_open["source"].ravel()[0] == 0 and st_gate["source"].ravel()[0] == 1   # gated bucket pooled instead


def test_multi_output_equals_four_independent_solves(rng):
    X, Y, _, Q, V = problem(rng)
    joint = solve_multi(Q, V, PolySolverSpec(mode="tikhonov", regularization=1e-5)).W
    for p in range(4):
        col = solve_multi(Q, V[:, p:p + 1], PolySolverSpec(mode="tikhonov", regularization=1e-5)).W[:, 0]
        np.testing.assert_allclose(joint[:, p], col, atol=1e-10)


# ------------------------------------------------------------------ phase-difference objective (spec 25.2)
def test_D_matrix_columns_are_the_specified_differences():
    P = np.array([10.0, 20.0, 30.0, 45.0])                               # P0..P3
    d = P @ D_MATRIX
    assert d.tolist() == [P[1] - P[0], P[2] - P[0], P[3] - P[1], P[3] - P[2]]
    S = output_weight_matrix(2.0)
    assert np.all(np.linalg.eigvalsh(S) > 0)


def test_unconstrained_phase_difference_objective_equals_ordinary_least_squares(rng):
    X, Y, _, Q, V = problem(rng, n=600)
    base = solve_multi(Q, V, PolySolverSpec()).W
    for beta in (0.0, 0.5, 10.0, 1e3):
        W = solve_weighted_outputs(Q, V, beta)
        np.testing.assert_allclose(W, base, atol=1e-6)                  # beta changes nothing without coupled constraints
    # numerical check of the claim through the loss itself
    def loss(W, beta):
        R = X @ W - Y
        return (R ** 2).sum() + beta * ((R @ D_MATRIX) ** 2).sum()
    W0 = base
    for _ in range(5):
        Wp = W0 + 1e-3 * rng.standard_normal(W0.shape)
        assert loss(Wp, 3.0) >= loss(W0, 3.0)


def test_shared_constraint_matrix_keeps_ordinary_solution_but_priors_couple_outputs(rng):
    """Derivation: with constraints C'W = d (same C for every output column) the KKT conditions give
    W = W_ols + Q^-1 C mu', mu independent of S, so the phase-difference term still changes nothing (DC, first moments).
    A bilinear prior (a ||W - P||^2) breaks that invariance and DOES couple the outputs."""
    X, Y, _, Q, V = problem(rng, n=600)
    plain = solve_weighted_outputs(Q, V, 0.0, dc=True)
    coupled = solve_weighted_outputs(Q, V, 5.0, dc=True)
    np.testing.assert_allclose(coupled.sum(0), 1, atol=1e-8)
    np.testing.assert_allclose(coupled, plain, atol=1e-6)                 # unchanged by the difference objective
    prior = bilinear_phase_filters(5)
    a = 1e-2 * np.trace(Q) / T
    p0 = solve_weighted_outputs(Q, V, 0.0, prior=prior, prior_strength=a)
    p1 = solve_weighted_outputs(Q, V, 5.0, prior=prior, prior_strength=a)
    assert np.abs(p1 - p0).max() > 1e-8                                   # with a prior the term matters
