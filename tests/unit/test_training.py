import numpy as np
import pytest

from raisr.accumulator import CheckpointError, NormalEquationAccumulator
from raisr.config import SolverConfig, config_from_dict
from raisr.patches import iter_batches, select_pixels
from raisr.solver import solve_filter_bank, solve_normal_equations


def _data(rng, n=500, taps=9, filters=6):
    X = rng.random((n, taps))
    y = rng.random(n)
    f = rng.integers(0, filters, n)
    return X, y, f


def test_batched_equals_scalar_accumulation(rng):
    X, y, f = _data(rng)
    a, b = NormalEquationAccumulator(6, 9), NormalEquationAccumulator(6, 9)
    a.add_batch(X[:200], y[:200], f[:200])
    a.add_batch(X[200:], y[200:], f[200:])
    for i in range(len(y)):
        b.add_scalar(X[i], y[i], int(f[i]))
    np.testing.assert_allclose(a.Q, b.Q, atol=1e-10)
    np.testing.assert_allclose(a.V, b.V, atol=1e-10)
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(a.counts, np.bincount(f, minlength=6))
    assert a.Q.shape == (6, 9, 9) and a.V.shape == (6, 9)
    for q in a.Q:
        np.testing.assert_allclose(q, q.T, atol=1e-12)
    np.testing.assert_allclose(a.target_sq.sum(), (y ** 2).sum())


def test_default_accumulator_shape_and_size():
    acc = NormalEquationAccumulator(864, 121)
    assert acc.Q.shape == (864, 121, 121) and acc.Q.dtype == np.float64
    assert (acc.Q.nbytes + acc.V.nbytes) / 2**20 == pytest.approx(97.3, abs=0.2)


def test_checkpoint_roundtrip_and_rejections(tmp_path, rng, smoke_cfg):
    X, y, f = _data(rng)
    acc = NormalEquationAccumulator(6, 9)
    acc.add_batch(X, y, f)
    acc.completed = ["a", "b"]
    acc.images = 2
    cfgd = smoke_cfg.to_dict()
    p = tmp_path / "ck.npz"
    acc.save(p, cfgd, "fp1", 7)
    assert not (tmp_path / "ck.npz.tmp").exists()
    r = NormalEquationAccumulator.load(p, cfgd, "fp1")
    np.testing.assert_array_equal(r.Q, acc.Q)
    assert r.completed == ["a", "b"] and r.accepted == acc.accepted
    with pytest.raises(CheckpointError):
        NormalEquationAccumulator.load(p, cfgd, "other-manifest")
    bad = dict(cfgd, filter_size=7)
    with pytest.raises(CheckpointError):
        NormalEquationAccumulator.load(p, bad, "fp1")
    with pytest.raises(CheckpointError):
        NormalEquationAccumulator.load(tmp_path / "missing.npz", cfgd, "fp1")


def test_patch_extraction_bounded_and_correct(rng):
    img = rng.random((20, 22))
    ys, xs, nvalid = select_pixels(20, 22, 5, 0, rng)
    assert nvalid == 10 * 12 and ys.size == nvalid
    fids = np.zeros_like(img, dtype=np.int64)
    for X, y, f in iter_batches(img, img, fids, ys, xs, 11, batch_size=17):
        assert X.shape[0] <= 17
    X, y, f = next(iter_batches(img, img, fids, ys, xs, 11, 5))
    np.testing.assert_array_equal(X[0].reshape(11, 11), img[0:11, 0:11])
    assert y[0] == img[5, 5]
    ys2, xs2, _ = select_pixels(20, 22, 5, 30, rng)
    assert ys2.size == 30
    with pytest.raises(ValueError):
        list(iter_batches(img, img, fids, np.array([2]), np.array([2]), 11, 5))


def _problem(rng, taps=9, n=4000):
    h = rng.standard_normal(taps)
    X = rng.random((n, taps))
    return X, X @ h, h


def test_recovers_known_filter(rng):
    X, y, h = _problem(rng)
    res = solve_normal_equations(X.T @ X, X.T @ y, SolverConfig())
    np.testing.assert_allclose(res.h, h, atol=1e-8)
    assert res.rank == 9


def test_regularization_shrinks(rng):
    X, y, h = _problem(rng)
    Q, V = X.T @ X, X.T @ y
    r0 = solve_normal_equations(Q, V, SolverConfig())
    r1 = solve_normal_equations(Q, V, SolverConfig(mode="tikhonov", alpha=0.5))
    assert np.linalg.norm(r1.h) < np.linalg.norm(r0.h)
    with pytest.raises(Exception):
        SolverConfig(mode="tikhonov", alpha=0.0).validate()


def test_singular_matrix_min_norm(rng):
    X, _, _ = _problem(rng)
    X[:, 4] = X[:, 3]  # duplicate column -> rank 8
    y = X @ np.arange(9.0)
    res = solve_normal_equations(X.T @ X, X.T @ y, SolverConfig())
    assert res.rank == 8 and res.solver == 1 and np.all(np.isfinite(res.h))
    np.testing.assert_allclose(X @ res.h, y, atol=1e-6)


def test_dc_constraint(rng):
    X, y, h = _problem(rng)
    res = solve_normal_equations(X.T @ X, X.T @ y, SolverConfig(mode="dc"))
    assert abs(res.h.sum() - 1) <= 1e-10
    X[:, 4] = X[:, 3]  # singular also satisfies the constraint
    res = solve_normal_equations(X.T @ X, X.T @ y, SolverConfig(mode="dc"))
    assert abs(res.h.sum() - 1) <= 1e-10


def _bank_cfg(min_samples=20):
    return config_from_dict(dict(filter_size=3, features=dict(gradient_window=3, angle_bins=2,
                                 strength_thresholds=[0.1], coherence_thresholds=[0.5]),
                                 solver=dict(min_samples=min_samples)))


def test_sparse_fallback_hierarchy_and_identity(rng):
    cfg = _bank_cfg()
    F, taps = cfg.filter_count, 9  # 2*2*2*4 = 32
    acc = NormalEquationAccumulator(F, taps)
    h_true = rng.standard_normal(taps)
    # populate every bucket except pixel type 3 (-> identity) ; bucket 0 gets only 3 samples
    for fid in range(F):
        if fid % 4 == 3:
            continue
        n = 3 if fid == 0 else 200
        X = rng.random((n, taps))
        acc.add_batch(X, X @ h_true, np.full(n, fid))
    W, st = solve_filter_bank(acc.Q, acc.V, acc.counts, acc.target_sq, cfg)
    assert st["fallback"][0] == 1            # pooled over coherence
    np.testing.assert_allclose(W[0], h_true, atol=1e-6)
    assert st["fallback"][1] == 0
    assert (st["fallback"][3::4] == 4).all()  # pixel type 3: identity
    ident = np.zeros(taps)
    ident[4] = 1
    np.testing.assert_array_equal(W[3], ident)
    assert np.all(np.isfinite(W))


def test_pool_levels_two_and_three(rng):
    cfg = _bank_cfg()
    F, taps = cfg.filter_count, 9
    acc = NormalEquationAccumulator(F, taps)
    h = rng.standard_normal(taps)
    # only angle 1 / strength 1 / coherence 1 / type 0 has data (many samples)
    fid = ((1 * 2 + 1) * 2 + 1) * 4
    X = rng.random((300, taps))
    acc.add_batch(X, X @ h, np.full(300, fid))
    W, st = solve_filter_bank(acc.Q, acc.V, acc.counts, acc.target_sq, cfg)
    assert st["fallback"][fid] == 0
    # same angle & type, other strength -> level 2 (pooled angle,type)
    other = ((1 * 2 + 0) * 2 + 0) * 4
    assert st["fallback"][other] == 2
    # different angle, type 0 -> level 3 (global per type)
    assert st["fallback"][0] == 3
    np.testing.assert_allclose(W[0], h, atol=1e-6)
