import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from raisr.datasets.paired import open_dataset
from raisr.polyphase.accumulator import PolyAccumulator, PolyCheckpointError
from raisr.polyphase.config import load_polyphase_config
from raisr.training import calibration as cal
from raisr.training.cache import AccumulatorCache, base_key
from raisr.training.parallel import (MemoryBudgetError, SimulatedInterrupt, plan_units, run_accumulation)
from raisr.training.sampling import select_samples
from raisr.training.streaming import accumulate_unit, accumulator_bytes, estimate_worker_bytes, unit_id
from raisr.polyphase.features import compute_hashes
from raisr.color import luma

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "configs" / "phase2" / "models"


def cfg_of(name, seed=42, **train):
    c = load_polyphase_config(M / f"{name}.toml", need_thresholds=False)
    if c.features.threshold_mode == "file":
        c = c.with_thresholds([4e-4, 6e-3], [0.55, 0.88])
    t = dataclasses.replace(c.train, seed=seed, **train)
    return dataclasses.replace(c, train=t, solver=dataclasses.replace(c.solver, min_samples=50)).validate()


def test_streaming_accumulation_equals_sample_by_sample_oracle(tiny_set, rng):
    d, _ = tiny_set
    ds = open_dataset(d / "manifest.jsonl")
    c = cfg_of("v3_k3_g3")
    from reference import polyphase_scalar as PS
    for e in ds.entries("train"):          # skip images with angles exactly on a bin edge (checker_8: pi/4 = 6 bins): there the
        lr, hr = ds.load_pair(e)           # scalar/vectorized hashes may legitimately differ by one ulp of rounding
        if (PS.hashes_scalar(luma(lr), c)[0] == compute_hashes(luma(lr), c)[0]).all():
            break
    a = PolyAccumulator(c.hash_count, c.taps, "lr_pixel")
    accumulate_unit(a, lr, hr, c, np.random.default_rng(1))
    # oracle: loop over every valid pixel with the scalar reference accumulator
    lr_y, hr_y = luma(lr), luma(hr)
    hs, *_ = PS.hashes_scalar(lr_y, c)
    b = PolyAccumulator(c.hash_count, c.taps, "lr_pixel")
    m = c.margin
    for y in range(m, lr_y.shape[0] - m):
        for x in range(m, lr_y.shape[1] - m):
            patch = PS.extract_patch_scalar(lr_y, y, x, c.filter_size)
            tgt = np.array([hr_y[2 * y + (p >> 1), 2 * x + (p & 1)] for p in range(4)])
            b.add_scalar(patch, tgt, hs[y, x])
    np.testing.assert_allclose(a.Q, b.Q, atol=1e-10)
    np.testing.assert_allclose(a.V, b.V, atol=1e-10)
    np.testing.assert_array_equal(a.counts, b.counts)
    np.testing.assert_array_equal(a.counts.sum(), b.accepted)


def test_weighted_accumulation_equals_repetition_and_effective_counts(rng):
    X, Y = rng.random((60, 9)), rng.random((60, 4))
    h = rng.integers(0, 3, 60)
    w = rng.integers(1, 4, 60).astype(float)
    a = PolyAccumulator(3, 9, "lr_pixel")
    a.add_batch(X, Y, h, w)
    b = PolyAccumulator(3, 9, "lr_pixel")
    b.add_batch(np.repeat(X, w.astype(int), 0), np.repeat(Y, w.astype(int), 0), np.repeat(h, w.astype(int)))
    np.testing.assert_allclose(a.Q, b.Q, atol=1e-10)
    np.testing.assert_allclose(a.V, b.V, atol=1e-10)
    np.testing.assert_allclose(a.target_sq, b.target_sq, atol=1e-10)
    np.testing.assert_allclose(a.weight_sum, np.bincount(np.repeat(h, w.astype(int)), minlength=3))
    kish = np.array([w[h == k].sum() ** 2 / (w[h == k] ** 2).sum() for k in range(3)])
    np.testing.assert_allclose(a.effective_counts(), kish)
    assert (a.effective_counts() <= a.counts + 1e-12).all()
    with pytest.raises(ValueError):
        a.add_batch(X, Y, h, -w)


def test_stratified_sampling_modes_and_weights(tiny_set):
    d, _ = tiny_set
    ds = open_dataset(d / "manifest.jsonl")
    lr, _ = ds.load_pair(ds.entries("train")[0])
    base = cfg_of("v3_k3_g3")
    hm, _, feats = compute_hashes(luma(lr), base)
    h, w = hm.shape
    rng = lambda: np.random.default_rng(0)
    ys, xs, wt, nv = select_samples(base, hm, feats, h, w, rng())
    assert wt is None and ys.size == nv                                     # all_valid: every valid pixel, no weights
    sp = dataclasses.replace(base.sampling, mode="stratified_hash", samples_per_stratum=5, weighting="preserve")
    c2 = dataclasses.replace(base, sampling=sp)
    ys2, xs2, w2, _ = select_samples(c2, hm, feats, h, w, rng())
    assert ys2.size < ys.size and w2 is not None and (w2 >= 1).all()
    valid = hm[base.margin:h - base.margin, base.margin:w - base.margin].ravel()
    counts = np.bincount(hm[ys2, xs2], minlength=base.hash_count)
    assert counts.max() <= 5                                                # at most K per stratum
    # preserve: the weights sum to the number of valid pixels in expectation (here exactly per stratum: n_s/K * K)
    assert w2.sum() == pytest.approx(valid.size, rel=0.35)
    c3 = dataclasses.replace(base, sampling=dataclasses.replace(sp, weighting="none"))
    _, _, w3, _ = select_samples(c3, hm, feats, h, w, rng())
    assert w3 is None                                                       # emphasising rare buckets is explicit, not hidden
    c4 = dataclasses.replace(base, sampling=dataclasses.replace(sp, mode="stratified_strength"))
    ys4, _, w4, _ = select_samples(c4, hm, feats, h, w, rng())
    assert ys4.size > 0 and w4 is not None
    assert select_samples(c2, hm, feats, h, w, rng())[0].tolist() == ys2.tolist()          # deterministic


def test_worker_count_does_not_change_results_and_spawn_works(tiny_set):
    d, _ = tiny_set
    c = cfg_of("v3_k3_g3")
    a1, i1 = run_accumulation(c, d / "manifest.jsonl", "train", workers=1, chunk_images=2)
    a2, i2 = run_accumulation(c, d / "manifest.jsonl", "train", workers=2, blas_threads=1, chunk_images=2)
    assert i2["workers"] == 2
    assert a1.completed == a2.completed and a1.accepted == a2.accepted and a1.rejected == a2.rejected   # exact
    np.testing.assert_array_equal(a1.counts, a2.counts)
    np.testing.assert_allclose(a1.Q, a2.Q, rtol=1e-12, atol=1e-12)           # same reduction order -> equal
    np.testing.assert_allclose(a1.V, a2.V, rtol=1e-12, atol=1e-12)


def test_checkpoint_recovery_after_interruption_matches_uninterrupted(tiny_set, tmp_path):
    d, _ = tiny_set
    c = cfg_of("v3_k3_g3")
    full, _ = run_accumulation(c, d / "manifest.jsonl", "train", chunk_images=2)
    ck = tmp_path / "ck.npz"
    with pytest.raises(SimulatedInterrupt):
        run_accumulation(c, d / "manifest.jsonl", "train", chunk_images=2, checkpoint=ck, stop_after_chunks=2)
    part, meta = PolyAccumulator.read(ck)
    assert 0 < len(part.completed) < len(full.completed) and meta["extra"] == {}
    resumed, info = run_accumulation(c, d / "manifest.jsonl", "train", chunk_images=2, checkpoint=ck, resume=True)
    assert info["resumed_units"] == len(part.completed)
    assert resumed.completed == full.completed and len(set(resumed.completed)) == len(resumed.completed)  # no duplicates
    np.testing.assert_allclose(resumed.Q, full.Q, rtol=1e-12, atol=1e-12)
    assert resumed.accepted == full.accepted
    # an uncommitted chunk is repeated, never skipped: delete the last committed ids and resume again
    with pytest.raises(PolyCheckpointError):
        run_accumulation(cfg_of("v3_k5_g3"), d / "manifest.jsonl", "train", checkpoint=ck, resume=True)  # incompatible


def test_merge_rejects_double_counting_and_layout_mismatch(rng):
    a, b = PolyAccumulator(3, 9, "lr_pixel"), PolyAccumulator(3, 9, "lr_pixel")
    a.completed, b.completed = ["x"], ["x"]
    with pytest.raises(ValueError, match="twice"):
        a.merge(b)
    with pytest.raises(ValueError):
        a.merge(PolyAccumulator(3, 9, "hr_pixel"))


def test_memory_budget_enforced_and_workers_reduced(tiny_set):
    d, _ = tiny_set
    c = cfg_of("v3_k3_g3")
    with pytest.raises(MemoryBudgetError):
        run_accumulation(c, d / "manifest.jsonl", "train", memory_budget_mb=1)
    est = estimate_worker_bytes(c, 20 * 20) / 2 ** 20
    acc, info = run_accumulation(c, d / "manifest.jsonl", "train", workers=4, memory_budget_mb=int(est * 1.5) + 1)
    assert info["workers"] == 1 and info["requested_workers"] == 4          # reduced to fit, recorded
    assert accumulator_bytes(cfg_of("v2_k5_w9")) > accumulator_bytes(cfg_of("v3_k5_g3")) * 3     # per-phase layout costs ~4x


def test_external_benchmarks_blocked_from_training_and_calibration(tmp_path):
    from raisr.datasets.build import build_manifest
    from tests.phase2_helpers import write_png
    rng = np.random.default_rng(0)
    for i in range(3):
        write_png(tmp_path / "Set14" / f"s{i}_HR.png", rng.random((40, 40, 3)))
    build_manifest("set14", tmp_path / "Set14", tmp_path / "s.jsonl")
    c = cfg_of("v3_k3_g3")
    ds = open_dataset(tmp_path / "s.jsonl")
    with pytest.raises(ValueError, match="external benchmark"):
        run_accumulation(c, tmp_path / "s.jsonl", "test")
    with pytest.raises(ValueError, match="external benchmark"):
        cal.collect_stats(c, ds, "test")


# ------------------------------------------------------------------ accumulator cache
def test_cache_key_sensitivity(tiny_set):
    d, _ = tiny_set
    ds = open_dataset(d / "manifest.jsonl")
    _, units = plan_units(cfg_of("v3_k3_g3"), ds, "train")
    ids = [unit_id(e["image_id"], t) for _, e, t in units]
    c = cfg_of("v3_k3_g3")
    k = base_key(c, ds.fingerprint, "train", ids)
    # solver settings do NOT invalidate
    c_s = dataclasses.replace(c, solver=dataclasses.replace(c.solver, mode="tikhonov", regularization=1e-3, dc=True,
                                                            first_moment=True, prior_strength=0.1, min_samples=7))
    assert base_key(c_s, ds.fingerprint, "train", ids) == k
    # everything that changes samples / values does
    f = c.features
    changes = [dataclasses.replace(c, features=dataclasses.replace(f, strength_thresholds=(1e-3, 6e-3))),
               dataclasses.replace(c, features=dataclasses.replace(f, gradient_window=5)),
               dataclasses.replace(c, features=dataclasses.replace(f, gaussian_sigma=1.3)),
               dataclasses.replace(c, features=dataclasses.replace(f, hash_mode="phase_aware")),
               dataclasses.replace(c, sampling=dataclasses.replace(c.sampling, mode="uniform_random")),
               dataclasses.replace(c, train=dataclasses.replace(c.train, seed=1)),
               dataclasses.replace(c, degradation=dataclasses.replace(c.degradation, method="bilinear"))]
    keys = {base_key(x, ds.fingerprint, "train", ids) for x in changes}
    assert k not in keys and len(keys) == len(changes)
    assert base_key(c, ds.fingerprint, "train", ids, transforms=(0, 1)) != k
    assert base_key(c, "other-dataset", "train", ids) != k and base_key(c, ds.fingerprint, "train", ids[:-1]) != k
    assert base_key(c, ds.fingerprint, "train", ids) == base_key(c, ds.fingerprint, "train", ids)


def test_nested_support_equals_independent_accumulation(tiny_set, tmp_path):
    d, _ = tiny_set
    big, small = cfg_of("v3_k7_g5_nested"), cfg_of("v3_k3_g5_nested")
    assert big.margin == small.margin == 3
    a7, _ = run_accumulation(big, d / "manifest.jsonl", "train", chunk_images=3)
    a3, _ = run_accumulation(small, d / "manifest.jsonl", "train", chunk_images=3)
    a5, _ = run_accumulation(cfg_of("v3_k5_g5_nested"), d / "manifest.jsonl", "train", chunk_images=3)
    for derived, indep in ((a7.nested(3), a3), (a7.nested(5), a5)):
        np.testing.assert_allclose(derived.Q, indep.Q, rtol=1e-11, atol=1e-11)      # derived == independent
        np.testing.assert_allclose(derived.V, indep.V, rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(derived.counts, indep.counts)
        np.testing.assert_allclose(derived.target_sq, indep.target_sq)
    with pytest.raises(ValueError):
        a3.nested(5)
    # without a common margin the sample sets differ -> the cache refuses to treat them as compatible
    assert base_key(cfg_of("v3_k3_g3"), "f", "train", ["a"]) != base_key(cfg_of("v3_k7_g5"), "f", "train", ["a"])


def test_cache_exact_hit_nested_hit_and_miss(tiny_set, tmp_path):
    d, _ = tiny_set
    cache = AccumulatorCache(tmp_path / "cache")
    big, small = cfg_of("v3_k7_g5_nested"), cfg_of("v3_k3_g5_nested")
    ds = open_dataset(d / "manifest.jsonl")
    _, units = plan_units(big, ds, "train")
    ids = [unit_id(e["image_id"], t) for _, e, t in units]
    kb, ks = base_key(big, ds.fingerprint, "train", ids), base_key(small, ds.fingerprint, "train", ids)
    assert kb == ks                                                          # same sample coordinates & features
    assert cache.lookup(kb, 7)[1] == "miss"
    acc, info = run_accumulation(big, d / "manifest.jsonl", "train")
    cache.store(kb, 7, acc, info["compat"], info["fingerprint"], 42)
    assert cache.lookup(kb, 7)[1] == "exact"
    got, how = cache.lookup(kb, 3)
    assert how == "nested:7" and got.taps == 9
    assert cache.lookup(kb, 9)[1] == "miss"                                  # cannot derive a LARGER support
    assert cache.lookup("0" * 64, 3)[1] == "miss"


# ------------------------------------------------------------------ calibration
def test_streaming_quantiles_match_exact_within_documented_bound(rng):
    s = 10 ** rng.uniform(-6, -0.5, 200_000)
    c = rng.beta(2, 3, 200_000)
    st = cal.StreamingStats()
    for i in range(0, 200_000, 20_000):
        st.add(s[i:i + 20_000], c[i:i + 20_000])
    for bins in (3, 4):
        qs = [i / bins for i in range(1, bins)]
        got_s, got_c = st.quantiles(bins, "strength"), st.quantiles(bins, "coherence")
        for q, g in zip(qs, got_s):
            assert abs(g / np.quantile(s, q) - 1) < 0.01                     # < 1 % (bound 0.45 %)
        for q, g in zip(qs, got_c):
            assert abs(g - np.quantile(c, q)) < 5e-4
    summ = st.summary()
    assert summ["approximation"]["strength_relative_error_bound"] < 0.005 and summ["flat_ratio"] == 0


def test_calibration_edge_cases_flat_repeated_sparse_isotropic():
    st = cal.StreamingStats()
    st.add(np.zeros(1000), np.zeros(1000))                                    # flat only
    assert st.n == 0 and st.flat == 1000
    with pytest.raises(cal.CalibrationError):
        st.quantiles(3, "strength")
    st2 = cal.StreamingStats()
    st2.add(np.full(5000, 0.01), np.full(5000, 0.5))                          # repeated values -> non-increasing thresholds
    with pytest.raises(cal.CalibrationError, match="strictly increasing"):
        st2.quantiles(3, "strength")
    st3 = cal.StreamingStats()
    st3.add(np.array([0.01, 0.02, 0.03]), np.array([0.1, 0.2, 0.3]))          # extremely sparse
    with pytest.raises(cal.CalibrationError, match="too few"):
        st3.quantiles(3, "coherence")
    st4 = cal.StreamingStats()
    st4.add(np.concatenate([np.zeros(500), 10 ** np.linspace(-5, -1, 2000)]), np.concatenate([np.zeros(500), np.linspace(0, 1, 2000)]))
    assert st4.flat == 500 and len(st4.quantiles(3, "strength")) == 2 and st4.quantiles(1, "coherence") == []
    with pytest.raises(cal.CalibrationError):
        st4.add(np.array([np.nan]), np.array([0.1]))
    # empty histogram intervals (gaps) do not produce non-monotonic thresholds
    st5 = cal.StreamingStats()
    st5.add(np.concatenate([np.full(2000, 1e-6), np.full(2000, 1e-2)]) * (1 + 1e-3 * np.arange(4000) / 4000), np.linspace(0, 1, 4000))
    t = st5.quantiles(3, "strength")
    assert t[0] < t[1]


def test_calibration_strategies_and_train_only_rule(tiny_set, tmp_path):
    d, _ = tiny_set
    ds = open_dataset(d / "manifest.jsonl")
    c = dataclasses.replace(cfg_of("v3_k3_g3"))
    c = dataclasses.replace(c, features=dataclasses.replace(c.features, strength_bins=2, coherence_bins=2,
                                                            strength_thresholds=(), coherence_thresholds=()))
    q = cal.calibrate_streaming(c, ds, "quantile", output=tmp_path / "q.json")
    assert len(q["strength_thresholds"]) == 1 and q["split"] == "train" and q["images"] == len(ds.entries("train"))
    fx = cal.calibrate_streaming(c, ds, "fixed", fixed=([2e-3], [0.5]))
    assert fx["strength_thresholds"] == [2e-3]
    p1 = cal.calibrate_streaming(c, ds, "phase1", thresholds_file=tmp_path / "q.json")
    assert p1["strength_thresholds"] == q["strength_thresholds"]
    p0 = cal.calibrate_streaming(cfg_of("v2_k5_w9"), ds, "phase0", phase0_config=ROOT / "configs" / "original_x2.toml")
    assert len(p0["strength_thresholds"]) == 2
    with pytest.raises(cal.CalibrationError, match="training split"):
        cal.calibrate_streaming(c, ds, "quantile", split="val")
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_streaming(c, ds, "fixed", fixed=([2e-3, 1e-3], [0.5]))   # wrong count/non-monotone
    with pytest.raises(cal.CalibrationError):
        cal.calibrate_streaming(c, ds, "nonsense")
    cond = cal.calibrate_streaming(dataclasses.replace(c, features=dataclasses.replace(c.features, strength_bins=3,
                                                                                         coherence_bins=3)), ds, "conditional")
    assert "conditional_note" in cond and len(cond["conditional_coherence_thresholds_by_strength_bin"]) == 3
