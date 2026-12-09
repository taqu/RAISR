import dataclasses
from pathlib import Path

import numpy as np
import pytest

from raisr.config import ConfigError
from raisr.polyphase import inference as I
from raisr.polyphase.config import load_polyphase_config
from raisr.polyphase.diagnostics import FeatureCounter
from raisr.polyphase.features import (compute_hashes, hr_hash_maps, hr_shared_hash_map, lr_hash_map,
                                      phase_tensor_samples)
from raisr.polyphase.model import (PolyphaseModel, build_metadata, load_polyphase_model, save_polyphase_model)
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from reference import polyphase_scalar as PS
from raisr.model import ModelFormatError

ROOT = Path(__file__).resolve().parents[3]
M = ROOT / "configs" / "phase2" / "models"


def cfg_of(name, **thr):
    c = load_polyphase_config(M / f"{name}.toml", need_thresholds=False)
    if c.features.threshold_mode == "file":
        c = c.with_thresholds([5e-4, 8e-3], [0.6, 0.9])
    return c


def small(cfg):
    """shrink bins so tiny test images populate several buckets quickly (does not alter the feature definitions)"""
    return cfg


@pytest.fixture
def lr(rng):
    y, x = np.mgrid[0:14, 0:15].astype(float)
    return np.clip(0.4 + 0.3 * np.sin(0.7 * x + 0.3 * y) + 0.1 * rng.random((14, 15)), 0, 1)


def test_config_rules_and_variants():
    assert cfg_of("v2_k5_w9").variant == "V2" and cfg_of("v3_k5_g3").variant == "V3"
    for n, gran in (("v4a_k5_w9", "lr_pixel"), ("v4b_k5_w9", "lr_pixel"), ("v5_k5_g3", "hr_pixel")):
        c = cfg_of(n)
        assert c.variant in ("V4", "V5") and c.hash_granularity == gran
    f = cfg_of("v4a_k5_w9").features
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg_of("v4a_k5_w9"), features=dataclasses.replace(f, domain="lr")).validate()
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg_of("v3_k5_g3"), features=dataclasses.replace(cfg_of("v3_k5_g3").features,
                                                                             hash_mode="anchor")).validate()
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg_of("v3_k5_g3"), features=dataclasses.replace(cfg_of("v3_k5_g3").features,
                                                                             hash_mode="bogus")).validate()


def test_v4_anchor_is_the_phase0_hr_hash(lr):
    c = cfg_of("v4a_k5_w9")
    h, init, feats = compute_hashes(lr, c)
    _, hr_hash, _, _ = hr_hash_maps(lr, c.feature_config())
    assert h.shape == lr.shape
    np.testing.assert_array_equal(h, hr_hash[0::2, 0::2])             # P0 = (2x, 2y)


def test_v4_pooled_uses_the_averaged_tensor_not_averaged_hashes_or_angles(lr):
    c = cfg_of("v4b_k5_w9")
    h, _, feats = compute_hashes(lr, c)
    _, _, _, f = hr_hash_maps(lr, c.feature_config())
    for k in ("A", "B", "C"):
        pooled = sum(f[k][py::2, px::2] for py in (0, 1) for px in (0, 1)) / 4
        np.testing.assert_allclose(feats[k], pooled, atol=1e-15)
    # pooled hash differs from the anchor hash somewhere (otherwise the experiment would be vacuous)
    ha, _, _ = compute_hashes(lr, cfg_of("v4a_k5_w9"))
    assert (h != ha).any()


def test_v4_angle_periodicity_is_handled_by_tensor_pooling():
    """Two orthogonal-gradient tensors with angle 0 and pi - eps must pool to a stable orientation, not to pi/2."""
    from raisr.structure_tensor import eigen_analysis
    from raisr.config import FeatureConfig
    fc = FeatureConfig(gradient_window=3, angle_bins=24, strength_thresholds=(1e-3,), coherence_thresholds=(0.4,))
    A = np.array([1.0, 1.0]); B = np.array([+0.05, -0.05]); C = np.array([0.2, 0.2])     # angles ~ +0.06 and pi - 0.06
    ang = eigen_analysis(A, B, C, fc)[2]
    assert ang[0] < 0.1 and ang[1] > np.pi - 0.1
    pooled = eigen_analysis(A.mean(keepdims=True), B.mean(keepdims=True), C.mean(keepdims=True), fc)[2]
    assert min(pooled[0], np.pi - pooled[0]) < 1e-9                    # stays on the 0 / pi axis
    assert abs((ang[0] + ang[1]) / 2 - np.pi / 2) < 1e-9               # direct angle averaging would have given pi/2


def test_v5_phase_tensor_sampling_is_bilinear_at_quarter_pixel_offsets(rng):
    T = rng.random((6, 7))
    for p in range(4):
        got = phase_tensor_samples(T, p)
        px, py = p & 1, p >> 1
        for y in range(6):
            for x in range(7):
                yy, xx = y + (0.25 if py else -0.25), x + (0.25 if px else -0.25)
                assert got[y, x] == pytest.approx(PS._bilerp(T, yy, xx), abs=1e-14)
    np.testing.assert_allclose(phase_tensor_samples(np.full((5, 5), 2.0), 3), 2.0)    # constants are preserved
    ramp = np.tile(np.arange(8.0), (6, 1))
    np.testing.assert_allclose(phase_tensor_samples(ramp, 1)[:, 1:-1], ramp[:, 1:-1] + 0.25)   # exact on linear fields


def test_v5_hash_is_derived_after_interpolation_per_phase(lr):
    c = cfg_of("v5_k5_g3")
    h, init, feats = compute_hashes(lr, c)
    assert h.shape == lr.shape + (4,) and init is None
    assert (h.std(axis=2) > 0).any()                                    # phases can differ
    h3, _, _ = compute_hashes(lr, cfg_of("v3_k5_g3"))
    # sampled tensors at phases averaged over the 4 offsets reproduce the centre only to first order -> hashes differ somewhere
    assert (h != h3[..., None]).any()


@pytest.mark.parametrize("name", ["v4a_k5_w9", "v4b_k5_w9", "v5_k5_g3", "v5_k5_g5"])
def test_vectorized_matches_scalar_hashes_and_inference(name, lr, rng):
    c = cfg_of(name)
    h, _, _ = compute_hashes(lr, c)
    hs, _, _, n = PS.hashes_scalar(lr, c)
    np.testing.assert_array_equal(h, hs)
    w = bilinear_phase_filters(c.filter_size)[None] + 0.03 * rng.standard_normal((c.hash_count, c.taps, 4))
    m = PolyphaseModel(w, build_metadata(c, "direct_training", "t", 0))
    a = I.upscale_luma(lr, m, I.PolyphaseOptions(backend="vectorized", tile_rows=3))
    b = I.upscale_luma(lr, m, I.PolyphaseOptions(backend="scalar"))
    np.testing.assert_allclose(a.raw_luma, b.raw_luma, atol=1e-10, rtol=1e-8)
    assert a.info["variant"] == m.variant


def test_feature_cost_accounting_distinguishes_variants(lr):
    cnt = {}
    for name in ("v3_k5_g3", "v4b_k5_w9", "v5_k5_g3", "v2_k5_w9"):
        c = FeatureCounter()
        compute_hashes(lr, cfg_of(name), c)
        cnt[name] = (c.evaluations, c.eigen_evaluations)
    n = lr.size
    assert cnt["v3_k5_g3"] == (n, n)                       # one tensor, one eigen/hash per LR pixel
    assert cnt["v5_k5_g3"] == (n, 4 * n)                   # one LR tensor field, four eigen/hash per LR pixel
    assert cnt["v4b_k5_w9"][0] == 4 * n and cnt["v2_k5_w9"][0] == 4 * n     # V4-B is NOT V3-cost


def test_halo_and_margin_derivation():
    assert cfg_of("v3_k5_g3").margin == 2 and cfg_of("v3_k5_g5").margin == 3 and cfg_of("v3_k5_g7").margin == 4
    assert cfg_of("v3_k7_g3").margin == 3 and cfg_of("v3_k7_g5").margin == 3 and cfg_of("v3_k7_g7").margin == 4
    assert cfg_of("v5_k5_g3").margin == 3 != cfg_of("v3_k5_g3").margin            # V5 needs one more LR pixel
    for k in (3, 5, 7):                                  # g5: max(radius, 3) = 3 for every filter size -> common sample coordinates
        assert cfg_of(f"v3_k{k}_g5_nested").margin == 3
    assert cfg_of("v3_k3_g5").margin == cfg_of("v3_k5_g5").margin == cfg_of("v3_k7_g5").margin == 3
    with pytest.raises(ConfigError):
        dataclasses.replace(cfg_of("v3_k5_g5"), sampling=dataclasses.replace(cfg_of("v3_k5_g5").sampling, margin=2)).margin


def test_model_roundtrip_and_validation_for_new_variants(tmp_path, rng):
    for name, var in (("v4a_k5_w9", "V4"), ("v4b_k5_w9", "V4"), ("v5_k5_g3", "V5")):
        c = cfg_of(name)
        m = PolyphaseModel(rng.random((c.hash_count, c.taps, 4)), build_metadata(c, "direct_training", "t", 0))
        save_polyphase_model(m, tmp_path / f"{name}.npz")
        r = load_polyphase_model(tmp_path / f"{name}.npz")
        assert r.variant == var and r.metadata["hash_mode"] == c.features.hash_mode
        assert r.metadata["required_lr_halo"] == c.derived_margin and r.config.fingerprint() == c.fingerprint()
    bad = PolyphaseModel(m.weights, dict(m.metadata, hash_mode="anchor"))        # V5 weights claiming a V4 hash mode
    with pytest.raises(ModelFormatError):
        bad.validate()
    # Phase 1 models (no hash_mode / sampling in metadata) still load and keep their variant
    old = dict(m.metadata)
    old.pop("hash_mode")
    c3 = cfg_of("v3_k5_g3")
    m3 = PolyphaseModel(rng.random((c3.hash_count, c3.taps, 4)), build_metadata(c3, "direct_training", "t", 0))
    m3.metadata.pop("hash_mode")
    m3.validate()
    assert m3.variant == "V3"
