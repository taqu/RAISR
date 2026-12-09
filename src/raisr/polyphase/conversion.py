"""V1: exact conversion of a Phase 0 HR-domain model into an LR-domain polyphase model (no training)."""
from __future__ import annotations

import dataclasses

import numpy as np

from ..config import BackProjectionConfig, BlendConfig, DegradationConfig, TrainConfig
from ..model import ModelFormatError, RaisrModel
from .config import (ConversionConfig, FilterSpec, PolyFeatureSpec, PolySolverSpec, PolyphaseConfig,
                     UpscaleSpec)
from .filter_conversion import convert_filter_bank
from .interpolation_basis import UnsupportedInterpolationError, check_interpolation
from .model import PolyphaseModel, build_metadata, fingerprint_arrays
from .support import derive_lr_support


def convert_model(src: RaisrModel, conv: ConversionConfig | None = None):
    """Returns (PolyphaseModel V1, report dict). Rejects anything that is not exactly convertible."""
    conv = conv or ConversionConfig()
    if conv.method != "exact-polyphase":
        raise ValueError(f"unknown conversion method {conv.method!r}")
    m = src.metadata
    if m.get("filter_domain") != "hr":
        raise ModelFormatError("only filter_domain='hr' models can be converted")
    if m.get("scale") != 2 or m.get("boundary") != "clamp":
        raise UnsupportedInterpolationError("conversion requires scale=2 and clamp-to-edge boundaries")
    if "(hr + 0.5)/scale - 0.5" not in m.get("coordinate_convention", ""):
        raise UnsupportedInterpolationError("source coordinate convention is not the validated half-pixel one")
    check_interpolation(m["interpolation"])
    cfg0 = src.config
    support = derive_lr_support(cfg0.filter_size, 2, m["interpolation"])
    if not support.is_square:
        raise ValueError("non-square LR support is not supported")
    r = support.radius
    f0 = cfg0.features
    hc = f0.hash_count
    K = src.weights.reshape(hc, 4, cfg0.filter_size, cfg0.filter_size)     # (hash, phase, ky, kx)
    W = convert_filter_bank(K, r, 2)                                     # (hash, tap, phase)
    src_sum = K.sum(axis=(2, 3))
    new_sum = W.sum(axis=1)
    err = np.abs(new_sum - src_sum)
    scale = np.maximum(1.0, np.abs(K).sum(axis=(2, 3)))
    if np.any(err > conv.sum_tolerance * scale):
        raise ArithmeticError(f"coefficient sum not preserved (max err {err.max():.3e})")
    if not np.all(np.isfinite(W)):
        raise ArithmeticError("non-finite converted coefficients")

    s0 = cfg0.solver
    cfg = PolyphaseConfig(
        interpolation=m["interpolation"], chroma_interpolation=cfg0.chroma_interpolation,
        upscale=UpscaleSpec(2), filter=FilterSpec("lr", support.size),
        features=PolyFeatureSpec("hr", f0.gradient_operator, f0.gradient_window, f0.gaussian_sigma,
                                 f0.angle_bins, f0.strength_bins, f0.coherence_bins,
                                 tuple(f0.strength_thresholds), tuple(f0.coherence_thresholds), "fixed",
                                 f0.flat_epsilon, f0.tensor_snap_rel),
        degradation=cfg0.degradation, train=cfg0.train,
        solver=PolySolverSpec(s0.mode, s0.alpha if s0.mode == "tikhonov" else 0.0, s0.min_samples, s0.rank_rtol),
        blend=cfg0.blend, back_projection=cfg0.back_projection).validate()

    src_fp = fingerprint_arrays(src.weights, src.metadata)
    stats = {}
    for k in ("count", "rank", "cond", "residual", "solver", "fallback"):
        if k in src.stats:
            stats[k] = np.asarray(src.stats[k]).reshape(hc, 4)
    stats.update(coeff_sum=W.sum(1), coeff_min=W.min(1), coeff_max=W.max(1), l1=np.abs(W).sum(1),
                 l2=np.sqrt((W ** 2).sum(1)), reg=np.zeros((hc, 4)))
    report = dict(
        source_filter_size=cfg0.filter_size, derived_lr_filter_size=support.size,
        support_per_phase_x=[list(v) for v in support.per_phase_x],
        support_per_phase_y=[list(v) for v in support.per_phase_y],
        max_coefficient_sum_error=float(err.max()), mean_coefficient_sum_error=float(err.mean()),
        filters=int(hc * 4), source_fingerprint=src_fp,
        outer_ring_l1_ratio_mean=None)
    meta = build_metadata(
        cfg, "exact_conversion", m.get("dataset_fingerprint", ""), m.get("training_samples", 0),
        extra=dict(source_model_fingerprint=src_fp, source_filter_size=cfg0.filter_size,
                   source_interpolation=m["interpolation"], conversion_method=conv.method,
                   derived_filter_support=dict(size=support.size, radius=r,
                                               per_phase_x=report["support_per_phase_x"],
                                               per_phase_y=report["support_per_phase_y"]),
                   source_fallback_codes="0 own,1 pooled coherence,2 pooled strength+coherence,"
                                         "3 global per type,4 identity (HR) == bilinear (LR)",
                   conversion_max_sum_error=report["max_coefficient_sum_error"]))
    return PolyphaseModel(W, meta, stats), report
