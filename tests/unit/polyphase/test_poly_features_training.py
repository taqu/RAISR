import math

import numpy as np
import pytest

from raisr.config import FeatureConfig
from raisr.hashing import hash_id
from raisr.polyphase.accumulator import PolyAccumulator, PolyCheckpointError
from raisr.polyphase.calibration import CalibrationError, quantile_thresholds
from raisr.polyphase.config import PolySolverSpec
from raisr.polyphase.diagnostics import FeatureCounter
from raisr.polyphase.features import hr_hash_maps, lr_hash_map
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from raisr.polyphase.solver import PolySolverError, bank_to_model_arrays, solve_bank, solve_multi
from reference import polyphase_scalar as PS

FC = FeatureConfig(gradient_window=3, gaussian_sigma=1.0, angle_bins=8,
                   strength_thresholds=(1e-3,), coherence_thresholds=(0.4,))


# ------------------------------------------------------------------ LR features
def test_lr_constant_and_flat():
    h, f = lr_hash_map(np.full((6, 7), 0.4), FC)
    assert not f["strength"].any() and not f["coherence"].any() and not f["angle"].any()
    assert (h == 0).all()


@pytest.mark.parametrize("deg", [0, 45, 90, 135])
def test_lr_gradient_direction_and_coherence(deg):
    y, x = np.mgrid[0:12, 0:12].astype(float)
    t = math.radians(deg)
    img = 0.02 * (x * math.cos(t) + y * math.sin(t))
    _, f = lr_hash_map(img, FC)
    a = f["angle"][6, 6]
    assert min(abs(a - t % math.pi), math.pi - abs(a - t % math.pi)) < 1e-9
    assert f["coherence"][6, 6] == pytest.approx(1.0, abs=1e-9)
    assert f["strength"][6, 6] == pytest.approx((0.02) ** 2, rel=1e-9)   # lambda1 = |grad|^2 (window sum 1)


def test_lr_tensor_eigen_and_scalar_agreement(rng):
    img = rng.random((9, 10))
    h, f = lr_hash_map(img, FC)
    J = np.stack([np.stack([f["A"], f["B"]], -1), np.stack([f["B"], f["C"]], -1)], -2)
    ev = np.linalg.eigvalsh(J)
    np.testing.assert_allclose(f["lambda1"], ev[..., 1], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(f["lambda2"], ev[..., 0], atol=1e-10, rtol=1e-8)
    sc = PS.lr_features_scalar(img, FC)
    np.testing.assert_array_equal(sc["hash"], h)                      # deterministic, exact
    np.testing.assert_allclose(sc["strength"], f["strength"], atol=1e-12)
    d = np.abs(sc["angle"] - f["angle"])
    assert (np.minimum(d, np.pi - d) < 1e-9).all()                      # angle periodicity


def test_lr_threshold_classification_exact():
    s = 0.03162277660168379                                           # sqrt(1e-3)
    h = {}
    for name, slope in (("below", s * (1 - 1e-6)), ("above", s * (1 + 1e-6))):
        img = np.tile(np.arange(12) * slope, (12, 1))
        h[name], f = lr_hash_map(img, FC)
    assert h["below"][6, 6] != h["above"][6, 6]
    fc = FeatureConfig(gradient_window=3, gaussian_sigma=1.0, angle_bins=8, strength_thresholds=(f["strength"][6, 6],),
                       coherence_thresholds=(0.4,))
    _, f2 = lr_hash_map(np.tile(np.arange(12) * (s * (1 + 1e-6)), (12, 1)), fc)
    assert f2["strength_bin"][6, 6] == 1                                # value == threshold -> upper bin


def test_feature_evaluation_counts(rng):
    lr = rng.random((7, 9))
    c3, c2 = FeatureCounter(), FeatureCounter()
    lr_hash_map(lr, FC, c3)
    hr_hash_maps(lr, FeatureConfig(gradient_window=5, gaussian_sigma=1.0, angle_bins=8, strength_thresholds=(1e-3,),
                                   coherence_thresholds=(0.4,)), "bilinear", c2)
    assert c3.evaluations == 63 and c2.evaluations == 4 * 63


def test_hr_hash_phase_extraction(rng):
    lr = rng.random((5, 6))
    fc = FeatureConfig(gradient_window=5, gaussian_sigma=1.0, angle_bins=8, strength_thresholds=(1e-3,),
                       coherence_thresholds=(0.4,))
    per, hr_hash, _, _ = hr_hash_maps(lr, fc)
    for p in range(4):
        np.testing.assert_array_equal(per[..., p], hr_hash[p >> 1::2, p & 1::2])
    sp, _, _ = PS.hr_hash_per_phase_scalar(lr, fc)
    np.testing.assert_array_equal(sp, per)


def test_quantile_calibration_rules(rng):
    v = rng.random(5000) + 0.1
    t = quantile_thresholds(v, 3, "strength")
    assert len(t) == 2 and t[0] < t[1] and all(np.isfinite(t))
    with pytest.raises(CalibrationError):
        quantile_thresholds(np.full(5000, 0.5), 3, "coherence")        # repeated values
    with pytest.raises(CalibrationError):
        quantile_thresholds(v[:5], 3, "strength")
    assert quantile_thresholds(v, 1, "x") == []


# ------------------------------------------------------------------ accumulation
def _samples(rng, n=300, taps=9, hashes=5):
    X = rng.random((n, taps))
    return X, rng.random((n, 4)), rng.integers(0, hashes, n)


def test_shared_accumulator_dims_and_scalar_equivalence(rng):
    X, Y, h = _samples(rng)
    a, b = PolyAccumulator(5, 9, "lr_pixel"), PolyAccumulator(5, 9, "lr_pixel")
    a.add_batch(X[:100], Y[:100], h[:100])
    a.add_batch(X[100:], Y[100:], h[100:])
    for i in range(len(X)):
        b.add_scalar(X[i], Y[i], h[i])
    assert a.Q.shape == (5, 9, 9) and a.V.shape == (5, 9, 4) and a.counts.shape == (5,)
    assert a.target_sq.shape == (5, 4)
    np.testing.assert_allclose(a.Q, b.Q, atol=1e-10)
    np.testing.assert_allclose(a.V, b.V, atol=1e-10)
    np.testing.assert_array_equal(a.counts, np.bincount(h, minlength=5))
    np.testing.assert_allclose(a.target_sq.sum(0), (Y ** 2).sum(0))
    np.testing.assert_allclose(a.target_sum.sum(0), Y.sum(0))
    assert a.accepted == len(X)


def test_per_phase_accumulator_and_multi_vs_independent(rng):
    X, Y, h = _samples(rng)
    sh = PolyAccumulator(5, 9, "lr_pixel")
    sh.add_batch(X, Y, h)
    pp = PolyAccumulator(5, 9, "hr_pixel")
    pp.add_batch(X, Y, np.repeat(h[:, None], 4, axis=1))               # same hash for every phase
    assert pp.Q.shape == (5, 4, 9, 9) and pp.V.shape == (5, 4, 9) and pp.counts.shape == (5, 4)
    for p in range(4):                                                  # multi-output == 4 independent systems
        np.testing.assert_allclose(pp.Q[:, p], sh.Q, atol=1e-10)
        np.testing.assert_allclose(pp.V[:, p], sh.V[:, :, p], atol=1e-10)
        np.testing.assert_array_equal(pp.counts[:, p], sh.counts)
    pb = PolyAccumulator(5, 9, "hr_pixel")
    hh = rng.integers(0, 5, (len(X), 4))
    pb.add_batch(X, Y, hh)
    pc = PolyAccumulator(5, 9, "hr_pixel")
    for i in range(len(X)):
        pc.add_scalar(X[i], Y[i], hh[i])
    np.testing.assert_allclose(pb.Q, pc.Q, atol=1e-10)
    np.testing.assert_allclose(pb.V, pc.V, atol=1e-10)
    with pytest.raises(ValueError):
        pb.add_batch(X, Y, h)                                           # per-phase needs (n, 4) hashes
    with pytest.raises(ValueError):
        sh.add_batch(X, Y, h + 10)


def test_canonical_accumulator_memory():
    a = PolyAccumulator(216, 25, "lr_pixel")
    assert a.Q.size == 135000 and a.V.size == 21600
    assert (a.Q.nbytes + a.V.nbytes) / 2 ** 20 == pytest.approx(1.19, abs=0.01)


def test_checkpoint_roundtrip_and_incompatibility(tmp_path, rng):
    X, Y, h = _samples(rng)
    a = PolyAccumulator(5, 9, "lr_pixel")
    a.add_batch(X, Y, h)
    a.completed, a.images = ["a", "b"], 2
    compat = dict(filter_size=3, thresholds=[[1e-3], [0.4]], feature_domain="lr", hash_granularity="lr_pixel",
                  coordinate_convention="half_pixel", filter_domain="lr")
    p = tmp_path / "ck.npz"
    a.save(p, compat, "fp", 3)
    assert not (tmp_path / "ck.npz.tmp").exists()
    r = PolyAccumulator.load(p, compat, "fp")
    np.testing.assert_array_equal(r.Q, a.Q)
    assert r.completed == ["a", "b"] and r.counts.sum() == a.counts.sum() and r.granularity == "lr_pixel"
    for key, val in (("filter_size", 5), ("thresholds", [[2e-3], [0.4]]), ("feature_domain", "hr"),
                     ("hash_granularity", "hr_pixel"), ("coordinate_convention", "corner"), ("filter_domain", "hr")):
        with pytest.raises(PolyCheckpointError, match=key):
            PolyAccumulator.load(p, dict(compat, **{key: val}), "fp")
    with pytest.raises(PolyCheckpointError):
        PolyAccumulator.load(p, compat, "other-dataset")
    with pytest.raises(PolyCheckpointError):
        PolyAccumulator.load(tmp_path / "nope.npz", compat, "fp")


# ------------------------------------------------------------------ solver
def _bank_args(Q, V, n, ysq, shared, A=1, S=1, C=2):
    return Q, V, n, ysq


def test_multi_output_recovers_known_matrix(rng):
    T = 9
    W = rng.standard_normal((T, 4))
    X = rng.random((2000, T))
    Q, V = X.T @ X, X.T @ (X @ W)
    r = solve_multi(Q, V, PolySolverSpec())
    assert r.W.shape == (T, 4) and r.rank == T and r.solver == 0
    np.testing.assert_allclose(r.W, W, atol=1e-8)


def test_regularized_rank_deficient_dc(rng):
    T = 9
    X = rng.random((500, T))
    X[:, 5] = X[:, 4]
    W = rng.standard_normal((T, 4))
    Q, V = X.T @ X, X.T @ (X @ W)
    r0 = solve_multi(Q, V, PolySolverSpec())
    assert r0.rank == T - 1 and r0.solver == 1 and np.all(np.isfinite(r0.W))
    np.testing.assert_allclose(X @ r0.W, X @ W, atol=1e-6)
    r1 = solve_multi(Q, V, PolySolverSpec(mode="tikhonov", regularization=1e-2))
    assert np.linalg.norm(r1.W) < np.linalg.norm(r0.W) and r1.reg_abs > 0
    for spec in (PolySolverSpec(mode="dc"), PolySolverSpec(mode="dc", regularization=1e-6)):
        r = solve_multi(Q, V, spec)
        np.testing.assert_allclose(r.W.sum(0), 1.0, atol=1e-10)         # per-phase DC constraint
    Xf = rng.random((500, T))
    rf = solve_multi(Xf.T @ Xf, Xf.T @ (Xf @ W), PolySolverSpec(mode="dc"))
    np.testing.assert_allclose(rf.W.sum(0), 1.0, atol=1e-10)


def test_nonfinite_rejected():
    Q = np.eye(3)
    Q[0, 0] = np.nan
    with pytest.raises(PolySolverError):
        solve_multi(Q, np.zeros((3, 4)), PolySolverSpec())


def _shared_problem(rng, filled, n_each=200, taps=9, A=2, S=1, C=2):
    bil = bilinear_phase_filters(3)
    Hc = A * S * C
    Q, V = np.zeros((Hc, taps, taps)), np.zeros((Hc, taps, 4))
    n, ysq = np.zeros(Hc, np.int64), np.zeros((Hc, 4))
    Wtrue = rng.standard_normal((taps, 4))
    for h in filled:
        X = rng.random((n_each if h != 0 else 3, taps))
        Y = X @ Wtrue
        Q[h], V[h], n[h], ysq[h] = X.T @ X, X.T @ Y, len(X), (Y ** 2).sum(0)
    return Q, V, n, ysq, bil, Wtrue


def test_sparse_pooling_hierarchy_and_bilinear_fallback(rng):
    A, S, C = 2, 1, 2
    Q, V, n, ysq, bil, Wtrue = _shared_problem(rng, filled=[0, 1, 2])   # hash = (a*S+s)*C+c ; hash 3 empty
    spec = PolySolverSpec(min_samples=50)
    W, st = solve_bank(Q.reshape(A, S, C, 1, 9, 9), V.reshape(A, S, C, 1, 9, 4), n.reshape(A, S, C, 1),
                       ysq.reshape(A, S, C, 1, 4), spec, bil, A, S, C)
    w, stats = bank_to_model_arrays(W, st, n.reshape(A, S, C, 1), True)
    assert w.shape == (4, 9, 4)
    assert stats["fallback"][0, 0] == 1            # 3 samples -> pooled over coherence (hash 0 + hash 1)
    assert stats["fallback"][1, 0] == 0 and stats["fallback"][2, 0] == 0
    assert stats["fallback"][3, 0] == 1            # empty bucket pools with angle 1 / hash 2 (coherence pool)
    np.testing.assert_allclose(w[0], Wtrue, atol=1e-6)
    # nothing available at all -> phase-specific bilinear interpolation (NOT a center-tap identity)
    Z = np.zeros_like(Q)
    W0, st0 = solve_bank(Z.reshape(A, S, C, 1, 9, 9), np.zeros((A, S, C, 1, 9, 4)), np.zeros((A, S, C, 1), np.int64),
                         np.zeros((A, S, C, 1, 4)), spec, bil, A, S, C)
    w0, s0 = bank_to_model_arrays(W0, st0, np.zeros((A, S, C, 1), np.int64), True)
    assert (s0["fallback"] == 4).all() and (s0["solver"] == 4).all()
    for h in range(4):
        np.testing.assert_array_equal(w0[h], bil)
    assert np.isfinite(w0).all()


def test_pool_levels_two_and_three_shared(rng):
    A, S, C = 2, 2, 2
    taps = 9
    bil = bilinear_phase_filters(3)
    Hc = A * S * C
    Q, V = np.zeros((Hc, taps, taps)), np.zeros((Hc, taps, 4))
    n, ysq = np.zeros(Hc, np.int64), np.zeros((Hc, 4))
    Wt = rng.standard_normal((taps, 4))
    X = rng.random((300, taps))
    Y = X @ Wt
    fid = (1 * S + 1) * C + 1                                          # only (a=1, s=1, c=1) has data
    Q[fid], V[fid], n[fid], ysq[fid] = X.T @ X, X.T @ Y, 300, (Y ** 2).sum(0)
    W, st = solve_bank(Q.reshape(A, S, C, 1, 9, 9), V.reshape(A, S, C, 1, 9, 4), n.reshape(A, S, C, 1),
                       ysq.reshape(A, S, C, 1, 4), PolySolverSpec(min_samples=50), bil, A, S, C)
    w, stats = bank_to_model_arrays(W, st, n.reshape(A, S, C, 1), True)
    assert stats["fallback"][fid, 0] == 0
    assert stats["fallback"][(1 * S + 1) * C + 0, 0] == 1               # same angle+strength
    assert stats["fallback"][(1 * S + 0) * C + 0, 0] == 2               # same angle
    assert stats["fallback"][0, 0] == 3                                 # global
    np.testing.assert_allclose(w[0], Wt, atol=1e-6)


def test_per_phase_bank_independent_fallback(rng):
    A, S, C = 1, 1, 2
    bil = bilinear_phase_filters(3)
    Q, V = np.zeros((A, S, C, 4, 9, 9)), np.zeros((A, S, C, 4, 9, 1))
    n, ysq = np.zeros((A, S, C, 4), np.int64), np.zeros((A, S, C, 4, 1))
    Wt = rng.standard_normal(9)
    X = rng.random((200, 9))
    y = X @ Wt
    for c in (0, 1):
        Q[0, 0, c, 2], V[0, 0, c, 2, :, 0], n[0, 0, c, 2], ysq[0, 0, c, 2] = X.T @ X, X.T @ y, 200, y @ y
    W, st = solve_bank(Q, V, n, ysq, PolySolverSpec(min_samples=50), bil, A, S, C)
    w, stats = bank_to_model_arrays(W, st, n, False)
    assert w.shape == (2, 9, 4)
    np.testing.assert_allclose(w[:, :, 2], np.tile(Wt, (2, 1)), atol=1e-6)
    for p in (0, 1, 3):                                                  # phases with no data -> own bilinear column
        np.testing.assert_array_equal(w[0, :, p], bil[:, p])
        assert (stats["fallback"][:, p] == 4).all()
    assert (stats["fallback"][:, 2] == 0).all()
