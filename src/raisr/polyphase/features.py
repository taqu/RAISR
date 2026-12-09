"""LR-domain (V3) and HR-domain (V1/V2) feature + hash extraction.

LR features reuse the validated Phase 0 math (gradients, Gaussian structure tensor, closed-form
eigen-analysis, canonical hash) but are evaluated on the LR luma image with their own window and
thresholds. `FeatureCounter` records how many positions were evaluated (V3: N, V0/V1/V2: 4N).
"""
from __future__ import annotations

import numpy as np

from ..config import FeatureConfig
from ..gradients import gradients
from ..hashing import hash_id, quantize_features
from ..interpolation import upscale
from ..structure_tensor import eigen_analysis, structure_tensor
from .coordinates import deinterleave_phases
from .diagnostics import FeatureCounter, NullTimer


def feature_maps(img: np.ndarray, fcfg: FeatureConfig, counter: FeatureCounter | None = None,
                 timer=None) -> dict:
    timer = timer or NullTimer()
    img = np.asarray(img, dtype=np.float64)
    with timer.stage("gradients"):
        gx, gy = gradients(img)
    with timer.stage("structure_tensor"):
        A, B, C = structure_tensor(gx, gy, fcfg)
    with timer.stage("hash_quantization"):
        l1, l2, angle, strength, coherence = eigen_analysis(A, B, C, fcfg)
        a, s, c = quantize_features(angle, strength, coherence, fcfg)
        h = hash_id(a, s, c, fcfg)
    if counter is not None:
        counter.add(img.size)
    return dict(gx=gx, gy=gy, A=A, B=B, C=C, lambda1=l1, lambda2=l2, angle=angle, strength=strength,
                coherence=coherence, angle_bin=a, strength_bin=s, coherence_bin=c, hash=h)


def lr_hash_map(lr_luma: np.ndarray, fcfg: FeatureConfig, counter=None, timer=None):
    """V3: one hash per LR pixel -> (hash (H,W), features)."""
    f = feature_maps(lr_luma, fcfg, counter, timer)
    return f["hash"], f


def hr_hash_maps(lr_luma: np.ndarray, fcfg: FeatureConfig, interpolation: str = "bilinear",
                 counter=None, timer=None):
    """V1/V2: Phase 0 HR features on the bilinear-upscaled luma. Returns
    (hash_per_phase (H,W,4), hash_hr (2H,2W), init_hr, features)."""
    timer = timer or NullTimer()
    with timer.stage("interpolation"):
        init = upscale(lr_luma, 2, interpolation)
    f = feature_maps(init, fcfg, counter, timer)
    return deinterleave_phases(f["hash"]), f["hash"], init, f


# ------------------------------------------------------------------ Phase 2 variants (V4, V5) and dispatcher
def _hash_from_tensor(A, B, C, fcfg):
    l1, l2, angle, strength, coherence = eigen_analysis(A, B, C, fcfg)
    a, s, c = quantize_features(angle, strength, coherence, fcfg)
    return hash_id(a, s, c, fcfg), dict(lambda1=l1, lambda2=l2, angle=angle, strength=strength, coherence=coherence,
                                        angle_bin=a, strength_bin=s, coherence_bin=c)


def hr_shared_hash_map(lr_luma, fcfg, mode: str, interpolation: str = "bilinear", counter=None, timer=None):
    """V4: HR-domain structure tensors, ONE hash per LR pixel shared by its four output phases.

    anchor (V4-A): the tensor at HR phase 0 (2x, 2y) -> its hash. pooled (V4-B): J = (J0+J1+J2+J3)/4 over the
    2x2 HR block, features derived AFTER pooling (never averaging angles or hash indices).
    Still needs 4 HR tensor evaluations per LR pixel (not equivalent in cost to V3).
    """
    timer = timer or NullTimer()
    with timer.stage("interpolation"):
        init = upscale(lr_luma, 2, interpolation)
    f = feature_maps(init, fcfg, counter, timer)
    if mode == "anchor":
        return f["hash"][0::2, 0::2], init, f
    if mode != "pooled":
        raise ValueError(f"unknown V4 mode {mode!r}")
    pooled = [sum(f[k][py::2, px::2] for py in (0, 1) for px in (0, 1)) / 4.0 for k in ("A", "B", "C")]
    h, feats = _hash_from_tensor(*pooled, fcfg)
    feats.update(A=pooled[0], B=pooled[1], C=pooled[2])
    return h, init, feats


def _shift_clamped(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """a[clamp(y+dy), clamp(x+dx)] (clamp-to-edge)."""
    h, w = a.shape
    yi = np.clip(np.arange(h) + dy, 0, h - 1)
    xi = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[yi][:, xi]


def phase_tensor_samples(T: np.ndarray, phase: int) -> np.ndarray:
    """Bilinear sample of an LR tensor-component field at the half-pixel offset of `phase`
    (-0.25 for px/py = 0, +0.25 for 1): 0.75 * T[p] + 0.25 * T[p -/+ 1] along each axis."""
    px, py = phase & 1, phase >> 1
    sx, sy = (1 if px else -1), (1 if py else -1)
    near_x = 0.75 * T + 0.25 * _shift_clamped(T, 0, sx)
    far_x = 0.75 * _shift_clamped(T, sy, 0) + 0.25 * _shift_clamped(T, sy, sx)
    return 0.75 * near_x + 0.25 * far_x


def lr_phase_aware_hash_map(lr_luma, fcfg, counter=None, timer=None):
    """V5: one LR tensor field; per output phase the tensor components A, B, C are bilinearly sampled at the phase's
    half-pixel offset, THEN angle/strength/coherence/hash are derived (never interpolating hashes or angles)."""
    timer = timer or NullTimer()
    f = feature_maps(lr_luma, fcfg, counter, timer)
    hashes = np.zeros(lr_luma.shape + (4,), dtype=f["hash"].dtype)
    with timer.stage("hash_quantization"):
        for p in range(4):
            hashes[..., p], _ = _hash_from_tensor(*(phase_tensor_samples(f[k], p) for k in ("A", "B", "C")), fcfg)
    if counter is not None:
        counter.eigen_evaluations += 3 * lr_luma.size       # feature_maps counted one; V5 does four
    return hashes, f


def compute_hashes(lr_y, cfg, counter=None, timer=None):
    """Single dispatcher for all variants. Returns (hash_map, init_hr_or_None, feats):
    hash_map (H, W) shared or (H, W, 4) per-phase."""
    fcfg, f = cfg.feature_config(), cfg.features
    if f.hash_mode == "auto":
        if f.domain == "lr":
            h, feats = lr_hash_map(lr_y, fcfg, counter, timer)
            return h, None, feats
        h, _, init, feats = hr_hash_maps(lr_y, fcfg, cfg.interpolation, counter, timer)
        return h, init, feats
    if f.hash_mode == "phase_aware":
        h, feats = lr_phase_aware_hash_map(lr_y, fcfg, counter, timer)
        return h, None, feats
    return hr_shared_hash_map(lr_y, fcfg, f.hash_mode, cfg.interpolation, counter, timer)
