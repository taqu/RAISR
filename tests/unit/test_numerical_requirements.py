import dataclasses

import numpy as np

from raisr.back_projection import back_project
from raisr.config import DegradationConfig, SolverConfig
from raisr.degradation import downsample
from raisr.inference import InferenceOptions, upscale_luma, upscale_rgb
from raisr.interpolation import upscale
from raisr.model import RaisrModel, build_metadata
from raisr.trainer import model_from_accumulator
from raisr.accumulator import NormalEquationAccumulator


def _identity_model(cfg):
    f = cfg.features
    w = np.zeros((f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types, cfg.filter_size, cfg.filter_size))
    w[..., cfg.radius, cfg.radius] = 1
    return RaisrModel(w, build_metadata(cfg, "id", 0))


def test_identity_bank_reproduces_initial_image(smoke_cfg, rng):
    m = _identity_model(smoke_cfg)
    lr = rng.random((9, 11, 3))
    for blend in ("none", "structure", "hamming"):
        rgb, res = upscale_rgb(lr, m, InferenceOptions(blend=blend))
        np.testing.assert_allclose(res.raw, res.init, atol=1e-7)
        np.testing.assert_allclose(res.final, res.init, atol=1e-7)
        assert np.isfinite(rgb).all()


def test_constant_image_preserved_with_dc_filters(smoke_cfg, rng):
    cfg = dataclasses.replace(smoke_cfg, solver=SolverConfig(mode="dc", min_samples=5))
    acc = NormalEquationAccumulator(cfg.filter_count, cfg.filter_size ** 2)
    for _ in range(40):
        X = rng.random((300, 25))
        acc.add_batch(X, X @ rng.standard_normal(25) * 0.1 + X.mean(1) * 0.9, rng.integers(0, cfg.filter_count, 300))
    model = model_from_accumulator(acc, cfg, "fp")
    sums = model.flat_weights.sum(axis=1)
    assert np.abs(sums - 1).max() <= 1e-10
    out, res = upscale_rgb(np.full((8, 8, 3), 0.37), model, InferenceOptions())
    np.testing.assert_allclose(res.raw, 0.37, atol=1e-10)
    np.testing.assert_allclose(out, 0.37, atol=1e-6)


def test_back_projection_reduces_lr_residual(rng):
    deg = DegradationConfig(method="area")
    hr_true = rng.random((16, 16))
    lr = downsample(hr_true, 2, deg)
    est0 = upscale(lr, 2, "bilinear") + 0.05 * rng.standard_normal((16, 16))
    r0 = np.abs(downsample(est0, 2, deg) - lr).mean()
    # bilinear upsampling is not the exact adjoint of area downsampling, so the residual
    # shrinks monotonically but not to zero in one step
    r = [np.abs(downsample(back_project(est0, lr, 2, k, 1.0, deg), 2, deg) - lr).mean() for k in (1, 3, 6)]
    assert r[0] < r0 and r[1] < r[0] and r[2] < r[1] and r[2] < 0.5 * r0
    np.testing.assert_array_equal(back_project(est0, lr, 2, 0, 1.0, deg), est0)


def test_back_projection_option_in_pipeline(smoke_cfg, rng):
    m = _identity_model(smoke_cfg)
    lr = rng.random((8, 8))
    a = upscale_luma(lr, m, InferenceOptions()).final
    b = upscale_luma(lr, m, InferenceOptions(back_projection_iterations=2, degradation=smoke_cfg.degradation)).final
    assert not np.allclose(a, b)
