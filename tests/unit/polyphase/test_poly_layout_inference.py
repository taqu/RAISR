import dataclasses

import numpy as np
import pytest

from raisr.color import rgb_to_ycbcr
from raisr.config import config_from_dict
from raisr.interpolation import upscale
from raisr.model import ModelFormatError, RaisrModel, build_metadata as p0_meta, load_model as load_p0, save_model as save_p0
from raisr.polyphase import inference as I
from raisr.polyphase.color import phase_bilinear, reconstruct_rgb
from raisr.polyphase.coordinates import deinterleave_phases, interleave_phases
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from raisr.polyphase.model import (PolyphaseModel, load_any_model, load_polyphase_model, save_polyphase_model)
from raisr.polyphase.diagnostics import FeatureCounter
from reference import polyphase_scalar as PS


# ------------------------------------------------------------------ layout
def test_flat_index_and_views(v3_cfg, make_model):
    m = make_model(v3_cfg)
    T, Hc = m.taps, m.hash_count
    assert m.weights.shape == (Hc, T, 4) == (32, 9, 4)
    for h, t, p in ((0, 0, 0), (3, 4, 2), (Hc - 1, T - 1, 3), (7, 8, 1)):
        assert m.flat_weights[m.flat_index(h, t, p)] == m.weights[h, t, p]
        assert m.flat_index(h, t, p) == (h * T + t) * 4 + p
    hpt = m.as_hash_phase_tap()
    assert hpt.shape == (Hc, 4, T) and hpt[5, 2, 7] == m.weights[5, 7, 2]
    w6 = m.as_6d()
    f = v3_cfg.features
    assert w6.shape == (f.angle_bins, f.strength_bins, f.coherence_bins, 4, 3, 3)
    a, s, c, p, ty, tx = 3, 1, 0, 2, 2, 1
    h = (a * f.strength_bins + s) * f.coherence_bins + c
    assert w6[a, s, c, p, ty, tx] == m.weights[h, ty * 3 + tx, p]


def test_serialization_roundtrip_and_fp32(tmp_path, v3_cfg, make_model):
    m = make_model(v3_cfg)
    m.stats = {"count": np.arange(32 * 4).reshape(32, 4), "fallback": np.zeros((32, 4), np.int8)}
    save_polyphase_model(m, tmp_path / "m.npz")
    r = load_polyphase_model(tmp_path / "m.npz")
    np.testing.assert_array_equal(r.weights, m.weights)
    assert r.metadata == m.metadata and r.variant == "V3"
    np.testing.assert_array_equal(r.stats["count"], m.stats["count"])
    save_polyphase_model(m, tmp_path / "m32.npz", precision="fp32")
    with np.load(tmp_path / "m32.npz") as z:
        assert z["weights"].dtype == np.float32
    r32 = load_polyphase_model(tmp_path / "m32.npz")
    np.testing.assert_allclose(r32.weights, m.weights, rtol=1e-6)
    assert r32.metadata["coefficient_precision"] == "float32" and m.metadata["coefficient_precision"] == "float64"
    assert m.storage_bytes("float64") == 2 * m.storage_bytes("float32")


def test_canonical_storage_sizes():
    for size, fp64 in ((3, 60.75), (5, 168.75), (7, 330.75)):
        assert 216 * size * size * 4 * 8 / 1024 == pytest.approx(fp64)
    assert 864 * 121 * 8 / 1024 == pytest.approx(816.75)


# ------------------------------------------------------------------ dispatch / compatibility
def test_dispatch_by_metadata(tmp_path, v2_cfg, v3_cfg, make_model, rng):
    p0cfg = config_from_dict(dict(filter_size=3, features=dict(gradient_window=3, angle_bins=4,
                                                              strength_thresholds=[1e-3], coherence_thresholds=[0.4])))
    p0 = RaisrModel(rng.standard_normal((4, 2, 2, 4, 3, 3)), p0_meta(p0cfg, "fp", 0))
    save_p0(p0, tmp_path / "p0.npz")
    m2, m3 = make_model(v2_cfg), make_model(v3_cfg)
    save_polyphase_model(m2, tmp_path / "v2.npz")
    save_polyphase_model(m3, tmp_path / "v3.npz")
    v1 = make_model(v2_cfg, method="exact_conversion")
    save_polyphase_model(v1, tmp_path / "v1.npz")
    assert isinstance(load_any_model(tmp_path / "p0.npz"), RaisrModel)           # Phase 0 models still load
    assert load_p0(tmp_path / "p0.npz").weights.shape == p0.weights.shape
    assert load_any_model(tmp_path / "v1.npz").variant == "V1"
    assert load_any_model(tmp_path / "v2.npz").hash_granularity == "hr_pixel"
    assert load_any_model(tmp_path / "v3.npz").hash_granularity == "lr_pixel"
    with pytest.raises(ModelFormatError):
        load_p0(tmp_path / "v3.npz")                                              # Phase 0 loader rejects v2
    with pytest.raises(ModelFormatError):
        load_any_model(tmp_path / "missing.npz")


def test_invalid_metadata_and_layouts_rejected(v3_cfg, make_model, tmp_path):
    m = make_model(v3_cfg)
    def bad(**kw):
        return PolyphaseModel(m.weights, dict(m.metadata, **kw))
    for kw in (dict(model_format_version=7), dict(algorithm="other"), dict(filter_domain="hr"),
               dict(coefficient_layout="hash_phase_tap"), dict(phase_count=9), dict(hash_granularity="hr_pixel"),
               dict(filter_generation_method="exact_conversion"), dict(filter_size=4),
               dict(strength_thresholds=[1.0, 2.0]), dict(feature_domain="hr")):
        with pytest.raises(ModelFormatError):
            bad(**kw).validate()
    with pytest.raises(ModelFormatError):
        PolyphaseModel(m.weights.transpose(0, 2, 1).copy(), m.metadata).validate()   # wrong layout/shape
    w = m.weights.copy()
    w[0, 0, 0] = np.nan
    with pytest.raises(ModelFormatError):
        PolyphaseModel(w, m.metadata).validate()
    with pytest.raises(ModelFormatError):
        save_polyphase_model(PolyphaseModel(w, m.metadata), tmp_path / "x.npz")


# ------------------------------------------------------------------ inference
@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (6, 5), (9, 8)])
@pytest.mark.parametrize("blend", ["none", "structure", "hamming"])
@pytest.mark.parametrize("variant", ["v2", "v3"])
def test_scalar_equals_vectorized(variant, blend, shape, v2_cfg, v3_cfg, make_model, rng):
    m = make_model(v3_cfg if variant == "v3" else v2_cfg)
    y = rng.random(shape)
    a = I.upscale_luma(y, m, I.PolyphaseOptions(backend="vectorized", blend=blend, tile_rows=2))
    b = I.upscale_luma(y, m, I.PolyphaseOptions(backend="scalar", blend=blend))
    np.testing.assert_array_equal(a.hash_map, b.hash_map)
    np.testing.assert_allclose(a.raw_luma, b.raw_luma, atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(a.final_luma, b.final_luma, atol=1e-10, rtol=1e-8)
    assert a.raw_luma.shape == (2 * shape[0], 2 * shape[1])


@pytest.mark.parametrize("variant", ["v2", "v3"])
def test_rgb_scalar_equals_vectorized_fp32(variant, v2_cfg, v3_cfg, make_model, rng):
    m = make_model(v3_cfg if variant == "v3" else v2_cfg)
    rgb = rng.random((5, 7, 3))
    a, _ = I.upscale_rgb(rgb, m, I.PolyphaseOptions(backend="vectorized"))
    b, _ = I.upscale_rgb(rgb, m, I.PolyphaseOptions(backend="scalar"))
    assert a.dtype == np.float32 and a.shape == (10, 14, 3)
    np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)
    assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1


@pytest.mark.parametrize("tile", [1, 2, 5, 100])
def test_tile_size_independence(tile, v2_cfg, v3_cfg, make_model, rng):
    y = rng.random((11, 7))
    for cfg in (v2_cfg, v3_cfg):
        m = make_model(cfg)
        ref = I.upscale_luma(y, m, I.PolyphaseOptions(tile_rows=1000)).raw_luma
        # BLAS may reorder FP64 sums with the group shape: equal to ~1 ulp, far inside the 1e-10 tolerance
        np.testing.assert_allclose(I.upscale_luma(y, m, I.PolyphaseOptions(tile_rows=tile)).raw_luma, ref,
                                   atol=1e-12, rtol=1e-12)


def test_phase_placement_with_delta_weights(v3_cfg, rng):
    """Weights that copy the center sample into exactly one phase -> that phase only is non-zero."""
    cfg = v3_cfg
    T, center = cfg.taps, cfg.taps // 2
    y = rng.random((5, 6)) + 0.5
    for p in range(4):
        w = np.zeros((cfg.hash_count, T, 4))
        w[:, center, p] = 1.0
        from raisr.polyphase.model import build_metadata
        m = PolyphaseModel(w, build_metadata(cfg, "direct_training", "x", 0))
        out = I.upscale_luma(y, m, I.PolyphaseOptions()).raw_luma
        py, px = p >> 1, p & 1
        np.testing.assert_array_equal(out[py::2, px::2], y)
        mask = np.ones(out.shape, bool)
        mask[py::2, px::2] = False
        assert (out[mask] == 0).all()


def test_bilinear_model_equals_phase0_bilinear_upscaling(v2_cfg, v3_cfg, rng):
    from raisr.polyphase.model import build_metadata
    for cfg in (v2_cfg, v3_cfg):
        w = np.tile(bilinear_phase_filters(cfg.filter_size)[None], (cfg.hash_count, 1, 1))
        m = PolyphaseModel(w, build_metadata(cfg, "direct_training", "x", 0))
        for shape in ((1, 1), (3, 7), (8, 8)):
            y = rng.random(shape)
            np.testing.assert_allclose(I.upscale_luma(y, m).raw_luma, upscale(y, 2, "bilinear"), atol=1e-13)


def test_per_phase_hash_selection_v2_vs_shared_v3(v2_cfg, make_model, rng):
    """V2 must read weights[hash_for_phase][tap][phase] with a DIFFERENT hash per output phase."""
    m = make_model(v2_cfg)
    y = rng.random((6, 6))
    res = I.upscale_luma(y, m)
    assert res.hash_map.shape == (6, 6, 4)
    assert len({tuple(h) for h in res.hash_map.reshape(-1, 4)}) > 1 and (res.hash_map.std(axis=2) > 0).any()
    from reference import polyphase_scalar as PS
    ph = PS.polyphase_phases_scalar(y, res.hash_map, m.weights, m.filter_size)
    np.testing.assert_allclose(interleave_phases(ph), res.raw_luma, atol=1e-10)
    # the shared-hash code path gives something different on the same weights
    shared = I.filter_polyphase(y, res.hash_map[..., 0], m.weights, m.filter_size)
    assert not np.allclose(interleave_phases(shared), res.raw_luma)


def test_v3_one_feature_evaluation_per_lr_pixel_and_no_hr_luma(v2_cfg, v3_cfg, make_model, rng, monkeypatch):
    y = rng.random((7, 9))
    m3, m2 = make_model(v3_cfg), make_model(v2_cfg)
    c3, c2 = FeatureCounter(), FeatureCounter()
    res3 = I.upscale_luma(y, m3, I.PolyphaseOptions(), c3)
    I.upscale_luma(y, m2, I.PolyphaseOptions(), c2)
    assert c3.evaluations == 63 and c3.calls == 1 and c2.evaluations == 4 * 63
    assert res3.info["feature_evaluations"] == 63 and res3.info["hr_initial_luma_materialized"] is False
    # any HR resampling in the V3 raw path would hit these; make them fail loudly
    import raisr.interpolation as ri
    import raisr.polyphase.inference as pi
    import raisr.polyphase.features as pf
    def boom(*a, **k):
        raise AssertionError("initial HR luma was generated")
    for mod in (ri, pi, pf):
        for name in ("upscale", "resize"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, boom)
    rgb, res = I.upscale_rgb(rng.random((5, 5, 3)), m3, I.PolyphaseOptions())
    assert rgb.shape == (10, 10, 3) and res.info["hr_initial_luma_materialized"] is False
    # census blending needs a bilinear HR reference -> intermediate is documented, not hidden
    monkeypatch.undo()
    res_b = I.upscale_luma(y, m3, I.PolyphaseOptions(blend="hamming"))
    assert res_b.info["hr_initial_luma_materialized"] is True and res_b.info["hr_luma_materialized_for_blend"]


def test_phase_bilinear_chroma_equals_phase0_bilinear(rng):
    for shape in ((1, 1), (4, 6), (5, 3)):
        c = rng.random(shape)
        ph = phase_bilinear(c)
        np.testing.assert_allclose(interleave_phases(ph), upscale(c, 2, "bilinear"), atol=1e-14)
        np.testing.assert_allclose(ph, PS.phase_bilinear_scalar(c), atol=1e-14)


def test_color_reconstruction_matches_phase0_pipeline(rng):
    from raisr.color import ycbcr_to_rgb
    rgb = rng.random((6, 5, 3))
    ycc = rgb_to_ycbcr(rgb)
    luma_hr = upscale(ycc[..., 0], 2, "bilinear")
    out = reconstruct_rgb(luma_hr, ycc[..., 1], ycc[..., 2], tile_rows=2)
    chroma = upscale(ycc[..., 1:], 2, "bilinear")
    ref = np.clip(ycbcr_to_rgb(np.concatenate([luma_hr[..., None], chroma], -1)), 0, 1)
    np.testing.assert_allclose(out, ref, atol=1e-6)


def test_options_validation(v3_cfg, make_model, rng):
    m = make_model(v3_cfg)
    for bad in (dict(backend="gpu"), dict(blend="x"), dict(tile_rows=0), dict(back_projection_iterations=-1)):
        with pytest.raises(ValueError):
            I.upscale_luma(rng.random((4, 4)), m, I.PolyphaseOptions(**bad))


def test_back_projection_available(v3_cfg, make_model, rng):
    m = make_model(v3_cfg)
    y = rng.random((6, 6))
    a = I.upscale_luma(y, m).final_luma
    b = I.upscale_luma(y, m, I.PolyphaseOptions(back_projection_iterations=2, degradation=v3_cfg.degradation))
    assert not np.allclose(a, b.final_luma) and b.info["back_projection_hr_buffers"]
    np.testing.assert_array_equal(b.raw_luma, a)                          # raw output remains accessible
