import json

import numpy as np
import pytest

from raisr import census as cen
from raisr.config import ConfigError, config_from_dict, load_config
from raisr.filters import apply_filters, identity_weights
from raisr.model import (ModelFormatError, RaisrModel, build_metadata, load_model, save_model)
from reference import scalar as S


def test_identity_filter(rng):
    img = rng.random((13, 17))
    fid = rng.integers(0, 5, img.shape)
    out = apply_filters(img, fid, identity_weights(5, 5), 5)
    assert np.abs(out - img).max() <= 1e-7 and np.array_equal(out, img)


def test_known_convolution_and_boundary():
    img = np.arange(16, dtype=float).reshape(4, 4)
    w = np.zeros((1, 9))
    w[0, 5] = 1.0  # tap (row 1, col 2) -> pixel to the right (dx=+1)
    out = apply_filters(img, np.zeros((4, 4), int), w, 3)
    np.testing.assert_array_equal(out[:, :3], img[:, 1:])
    np.testing.assert_array_equal(out[:, 3], img[:, 3])  # clamp-to-edge


def test_filter_indexing_selects_weights(rng):
    img = rng.random((6, 6))
    W = identity_weights(3, 3) * np.array([[1.0], [2.0], [3.0]])
    fid = np.fromfunction(lambda y, x: (y + x) % 3, (6, 6), dtype=int)
    np.testing.assert_allclose(apply_filters(img, fid, W, 3), img * (fid + 1))


@pytest.mark.parametrize("tile", [1, 3, 7, 100])
def test_tile_independence_and_scalar_agreement(rng, tile):
    img = rng.random((9, 11))
    W = rng.standard_normal((6, 25))
    fid = rng.integers(0, 6, img.shape)
    ref = S.apply_filters_scalar(img, fid, W, 5)
    np.testing.assert_allclose(apply_filters(img, fid, W, 5, tile), ref, atol=1e-10, rtol=1e-8)


def test_input_not_modified(rng):
    img = rng.random((8, 8))
    before = img.copy()
    apply_filters(img, np.zeros((8, 8), int), rng.standard_normal((1, 9)), 3)
    np.testing.assert_array_equal(img, before)


# ---- census -----------------------------------------------------------------
def test_census_bit_order_and_threshold():
    img = np.zeros((3, 3))
    img[0, 0] = 1  # b0 neighbor brighter
    assert cen.census_transform(img)[1, 1] == 0b00000001
    img = np.zeros((3, 3))
    img[2, 2] = 1  # b7
    assert cen.census_transform(img)[1, 1] == 0b10000000
    img = np.zeros((3, 3))
    img[1, 2] = 1  # b4
    assert cen.census_transform(img)[1, 1] == 0b00010000
    img[1, 2] = 0.05
    assert cen.census_transform(img, 0.1)[1, 1] == 0
    assert cen.census_transform(img, 0.0)[1, 1] == 0b00010000


def test_census_known_descriptor_and_scalar(rng):
    img = np.array([[5, 1, 9], [2, 4, 4], [7, 4.5, 3]], dtype=float)
    # neighbors > 4 : b0 (5) yes, b1 (1) no, b2 (9) yes, b3 (2) no, b4 (4) no, b5 (7) yes, b6 (4.5) yes, b7 (3) no
    assert cen.census_transform(img)[1, 1] == 0b01100101
    a = rng.random((8, 9))
    np.testing.assert_array_equal(cen.census_transform(a, 0.01), S.census_scalar(a, 0.01))


def test_hamming_and_lcc():
    assert cen.hamming_distance(np.uint8(0b1010), np.uint8(0b0110)) == 2
    for d in range(256):
        assert cen.LCC_TABLE[d] == S.lcc_scalar(d)
    assert cen.LCC_TABLE[0] == 0 and cen.LCC_TABLE[255] == 0   # flat ring
    assert cen.LCC_TABLE[0b00001111] == 3 or cen.LCC_TABLE[0b00001111] == 4
    assert cen.LCC_TABLE[0b01010101] == 1                      # alternating = noise-like


def test_blend_weights_range_and_direction(rng):
    flat = np.full((6, 6), 0.5)
    w = cen.structure_weight(flat, 0.0, 3)
    assert (w == 0).all()  # flat -> initial image preferred
    edge = np.tile((np.arange(8) >= 4).astype(float), (8, 1))
    we = cen.structure_weight(edge, 0.0, 3)
    assert we[4, 3] > 0 and we.max() <= 1
    init = rng.random((8, 8))
    same = cen.hamming_weight(init, init, 0.0, 4)
    assert (same == 1).all()                       # unchanged structure -> filtered output
    inverted = cen.hamming_weight(init, 1 - init, 0.0, 4)
    assert inverted.mean() < same.mean() and inverted.min() >= 0
    np.testing.assert_allclose(cen.blend(init, 1 - init, np.zeros_like(init)), init)
    np.testing.assert_allclose(cen.blend(init, 1 - init, np.ones_like(init)), 1 - init)
    np.testing.assert_allclose(cen.hamming_weight(init, 1 - init, 0.0, 4),
                               S.hamming_weight_scalar(init, 1 - init, 0.0, 4))


# ---- model ---------------------------------------------------------------------
def _model(cfg, rng):
    f = cfg.features
    shape = (f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types, cfg.filter_size, cfg.filter_size)
    return RaisrModel(rng.standard_normal(shape), build_metadata(cfg, "fp", 123),
                      dict(count=np.arange(int(np.prod(shape[:4])))))


def test_model_roundtrip_order_metadata(tmp_path, smoke_cfg, rng):
    m = _model(smoke_cfg, rng)
    p = tmp_path / "m.npz"
    save_model(m, p)
    r = load_model(p)
    np.testing.assert_array_equal(r.weights, m.weights)
    assert r.metadata == m.metadata and r.metadata["filter_domain"] == "hr"
    np.testing.assert_array_equal(r.stats["count"], m.stats["count"])
    # flat view ordering: filter_id = hash*T + type, tap = y*fs + x
    a, s, c, t, ty, tx = 3, 1, 0, 2, 4, 1
    fid = ((a * 2 + s) * 2 + c) * 4 + t
    assert r.flat_weights[fid, ty * 5 + tx] == r.weights[a, s, c, t, ty, tx]
    save_model(m, tmp_path / "m32.npz", precision="fp32")
    r32 = load_model(tmp_path / "m32.npz")
    np.testing.assert_allclose(r32.weights, m.weights, rtol=1e-6)
    assert r32.metadata["weights_dtype"] == "float32"


def test_model_rejections(tmp_path, smoke_cfg, canon_cfg, rng):
    m = _model(smoke_cfg, rng)
    bad = RaisrModel(m.weights, dict(m.metadata, format_version=99))
    with pytest.raises(ModelFormatError):
        save_model(bad, tmp_path / "x.npz")
    bad = RaisrModel(m.weights[..., :4, :4], m.metadata)
    with pytest.raises(ModelFormatError):
        bad.validate()
    bad = RaisrModel(np.where(np.arange(m.weights.size).reshape(m.weights.shape) == 5, np.nan, m.weights), m.metadata)
    with pytest.raises(ModelFormatError):
        bad.validate()
    with pytest.raises(ModelFormatError):
        m.ensure_compatible(canon_cfg)
    m.ensure_compatible(smoke_cfg)
    with pytest.raises(ModelFormatError):
        load_model(tmp_path / "nope.npz")
    (tmp_path / "junk.npz").write_bytes(b"not an npz")
    with pytest.raises(ModelFormatError):
        load_model(tmp_path / "junk.npz")
    lr = dict(m.metadata, filter_domain="lr")
    with pytest.raises(ModelFormatError):
        RaisrModel(m.weights, lr).validate()


def test_config_errors(tmp_path):
    with pytest.raises(ConfigError):
        config_from_dict({"bogus": 1})
    with pytest.raises(ConfigError):
        config_from_dict({"scale": 3})
    with pytest.raises(ConfigError):
        config_from_dict({"features": {"angle_bins": "x"}})
    with pytest.raises(ConfigError):
        load_config(tmp_path / "missing.toml")
    (tmp_path / "bad.toml").write_text("scale = ")
    with pytest.raises(ConfigError):
        load_config(tmp_path / "bad.toml")
