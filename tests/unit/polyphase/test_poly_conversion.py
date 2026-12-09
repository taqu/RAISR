import numpy as np
import pytest

from raisr.config import config_from_dict
from raisr.model import ModelFormatError, RaisrModel, build_metadata as p0_meta
from raisr.polyphase.conversion import convert_model
from raisr.polyphase.coordinates import interleave_phases
from raisr.polyphase.filter_conversion import (bilinear_phase_filters, convert_filter_bank,
                                               convert_hr_filter_to_lr)
from raisr.polyphase.inference import PolyphaseOptions, filter_polyphase, upscale_luma
from raisr.polyphase.interpolation_basis import InsufficientSupportError, UnsupportedInterpolationError
from raisr.polyphase.support import derive_lr_support
from raisr.filters import apply_filters
from raisr.inference import InferenceOptions, upscale_luma as upscale_luma_p0
from raisr.interpolation import upscale
from reference import scalar as S


def oracle_hr(lr, fid, wflat, fs):
    """Independent FP64 oracle: explicit bilinear (scalar) then explicit HR filtering (scalar)."""
    return S.apply_filters_scalar(S.upscale_bilinear(lr, 2), fid, wflat, fs)


def type_map(h, w):
    return (np.arange(h)[:, None] % 2) * 2 + (np.arange(w)[None, :] % 2)


def fixed_hash_case(rng, K, lr, hashes):
    """K (hash,4,hs,hs): compare V1 polyphase vs oracle with an externally supplied HR hash map."""
    hs = K.shape[-1]
    h, w = lr.shape
    fid = hashes * 4 + type_map(2 * h, 2 * w)
    oracle = oracle_hr(lr, fid, K.reshape(-1, hs * hs), hs)
    sup = derive_lr_support(hs)
    W = convert_filter_bank(K, sup.radius)
    from raisr.polyphase.coordinates import deinterleave_phases
    got = interleave_phases(filter_polyphase(lr, deinterleave_phases(hashes), W, sup.size, 3))
    return got, oracle


def test_identity_filter_becomes_bilinear_phase_filter():
    K = np.zeros((1, 4, 11, 11))
    K[..., 5, 5] = 1.0
    W = convert_filter_bank(K, 3)[0]                 # (49, 4)
    bil = bilinear_phase_filters(7)
    np.testing.assert_allclose(W, bil, atol=1e-15)
    np.testing.assert_allclose(W.sum(0), 1.0)


@pytest.mark.parametrize("hs", [3, 5, 11])
def test_impulse_at_every_hr_tap(hs, rng):
    sup = derive_lr_support(hs)
    lr = rng.random((8, 9))
    for ty in range(hs):
        for tx in range(hs):
            K = np.zeros((1, 4, hs, hs))
            K[..., ty, tx] = 1.0
            got, oracle = fixed_hash_case(rng, K, lr, np.zeros((16, 18), int))
            np.testing.assert_allclose(got, oracle, atol=1e-10, rtol=1e-8)


@pytest.mark.parametrize("kind", ["normalized", "unnormalized", "negative"])
@pytest.mark.parametrize("size", [(1, 1), (1, 6), (5, 7), (8, 8), (9, 13)])
def test_random_filters_vs_oracle(kind, size, rng):
    hc = 6
    K = rng.standard_normal((hc, 4, 11, 11))
    if kind == "normalized":
        K = np.abs(K)
        K /= K.sum(axis=(2, 3), keepdims=True)
    elif kind == "unnormalized":
        K = rng.random((hc, 4, 11, 11)) * 3
    lr = rng.random(size)
    hashes = rng.integers(0, hc, (2 * size[0], 2 * size[1]))
    got, oracle = fixed_hash_case(rng, K, lr, hashes)
    np.testing.assert_allclose(got, oracle, atol=1e-10, rtol=1e-8)   # includes all 4 phases and the borders


def test_sum_preservation_and_loop_equals_vectorized(rng):
    K = rng.standard_normal((3, 4, 11, 11))
    W = convert_filter_bank(K, 3)
    np.testing.assert_allclose(W.sum(1), K.sum(axis=(2, 3)), atol=1e-12)
    for h in range(3):
        for p in range(4):
            loop = convert_hr_filter_to_lr(K[h, p], p & 1, p >> 1, 3)
            np.testing.assert_allclose(W[h, :, p], loop.reshape(-1), atol=1e-13)


def test_insufficient_support_rejected(rng):
    with pytest.raises(InsufficientSupportError):
        convert_hr_filter_to_lr(rng.random((11, 11)), 0, 0, 2)
    with pytest.raises(InsufficientSupportError):
        convert_filter_bank(rng.random((1, 4, 11, 11)), 2)
    with pytest.raises(InsufficientSupportError):
        bilinear_phase_filters(1)


def p0_model(rng, fs=5, bins=(4, 2, 2), noise=0.3, interpolation="bilinear"):
    cfg = config_from_dict(dict(filter_size=fs, interpolation=interpolation,
                                features=dict(gradient_window=5, gaussian_sigma=1.0, angle_bins=bins[0],
                                              strength_thresholds=[1e-3][:bins[1] - 1],
                                              coherence_thresholds=[0.4][:bins[2] - 1])))
    f = cfg.features
    w = noise * rng.standard_normal((f.angle_bins, f.strength_bins, f.coherence_bins, 4, fs, fs))
    w[..., fs // 2, fs // 2] += 1
    return RaisrModel(w, p0_meta(cfg, "fp", 0))


@pytest.mark.parametrize("fs", [3, 5, 11])
def test_converted_model_equals_phase0_runtime(fs, rng):
    m = p0_model(rng, fs)
    conv, rep = convert_model(m)
    assert rep["derived_lr_filter_size"] == derive_lr_support(fs).size
    for shape in ((1, 1), (7, 5), (12, 13)):
        lr = rng.random(shape)
        a = upscale_luma_p0(lr, m, InferenceOptions()).raw
        b = upscale_luma(lr, conv, PolyphaseOptions()).raw_luma
        np.testing.assert_allclose(b, a, atol=1e-10, rtol=1e-8)
    assert conv.variant == "V1" and conv.hash_granularity == "hr_pixel" and conv.metadata["conversion_method"] == "exact-polyphase"
    assert conv.metadata["source_filter_size"] == fs and len(conv.metadata["source_model_fingerprint"]) == 64
    for p in range(4):    # hash and phase indices preserved
        np.testing.assert_allclose(conv.weights[:, :, p].sum(1), m.weights.reshape(-1, 4, fs, fs)[:, p].sum((1, 2)))


def test_conversion_is_rejected_for_unsupported_sources(rng):
    m = p0_model(rng, 5, interpolation="bicubic")
    with pytest.raises(UnsupportedInterpolationError):
        convert_model(m)
    m2 = p0_model(rng, 5)
    m2.metadata["coordinate_convention"] = "corner aligned"
    with pytest.raises(UnsupportedInterpolationError):
        convert_model(m2)
    m3 = p0_model(rng, 5)
    m3.metadata["filter_domain"] = "lr"
    with pytest.raises(ModelFormatError):
        convert_model(m3)
    from raisr.polyphase.config import ConversionConfig
    with pytest.raises(ValueError):
        convert_model(p0_model(rng, 3), ConversionConfig(method="approx"))


def test_bilinear_fallback_filters_reproduce_phase0_interpolation(rng):
    for fs in (3, 5, 7):
        W = bilinear_phase_filters(fs)
        lr = rng.random((6, 9))
        from raisr.polyphase.patches import padded_window_view
        win = padded_window_view(lr, fs).reshape(6, 9, -1)
        phases = np.einsum("yxk,kp->yxp", win, W)
        np.testing.assert_allclose(interleave_phases(phases), upscale(lr, 2, "bilinear"), atol=1e-14)
    np.testing.assert_allclose(bilinear_phase_filters(3)[:, 0].reshape(3, 3)[:2, :2],
                               [[0.0625, 0.1875], [0.1875, 0.5625]])
