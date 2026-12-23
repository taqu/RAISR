"""The vectorised FP64 RAISR reference against the loop oracle in reference/."""
import types

import numpy as np

from reference import polyphase_scalar as PS
from tools.phase10_6_1 import cpu_ref


def test_vectorised_matches_scalar_oracle():
    rng = np.random.default_rng(3)
    img = rng.random((9, 11, 3))
    y = cpu_ref.luma(img)
    s_thr, c_thr = [0.001, 0.009], [0.68]
    cfg = types.SimpleNamespace(angle_bins=8, strength_bins=3, coherence_bins=2, strength_thresholds=s_thr,
                                coherence_thresholds=c_thr, gradient_window=3, gaussian_sigma=1.0,
                                flat_epsilon=1e-12, tensor_snap_rel=1e-12)
    m = cpu_ref.Model(5, [(x, yy) for yy in range(-2, 3) for x in range(-2, 3)], rng.standard_normal((48, 25, 4)) * 0.05,
                      (8, 3, 2), s_thr, c_thr, 3, 1.0, 1e-12, 1e-12)
    oracle = PS.lr_features_scalar(y, cfg)
    hashes, _ = cpu_ref.features(y, m)
    np.testing.assert_array_equal(hashes, oracle["hash"])
    phases = PS.polyphase_phases_scalar(y, hashes, m.weights, 5)
    out, _, _ = cpu_ref.raisr(img, m)
    cb = 0.5 + (img[..., 2] - y) / (2 * (1 - cpu_ref.KB))
    cr = 0.5 + (img[..., 0] - y) / (2 * (1 - cpu_ref.KR))
    bcb, bcr = PS.phase_bilinear_scalar(cb), PS.phase_bilinear_scalar(cr)
    for p in range(4):
        l, u, v = phases[..., p], bcb[..., p] - 0.5, bcr[..., p] - 0.5
        r, b = l + 2 * (1 - cpu_ref.KR) * v, l + 2 * (1 - cpu_ref.KB) * u
        g = (l - cpu_ref.KR * r - cpu_ref.KB * b) / cpu_ref.KG
        np.testing.assert_allclose(out[p >> 1::2, p & 1::2], np.clip(np.stack([r, g, b], 2), 0, 1), atol=1e-12)
