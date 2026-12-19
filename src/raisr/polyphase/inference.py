"""Polyphase inference (V1 / V2 per-phase HR hashes, V3 shared LR hash). Scalar + vectorized."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .. import census as cen
from ..back_projection import back_project
from ..color import rgb_to_ycbcr
from ..config import BlendConfig, DegradationConfig
from ..interpolation import upscale
from .color import reconstruct_rgb
from .coordinates import interleave_phases
from .diagnostics import FeatureCounter, NullTimer
from .features import compute_hashes, hr_hash_maps, lr_hash_map
from .model import PolyphaseModel

BLEND_MODES = ("none", "structure", "hamming")


@dataclass
class PolyphaseOptions:
    backend: str = "vectorized"
    blend: str = "none"
    back_projection_iterations: int = 0
    back_projection_beta: float = 1.0
    tile_rows: int = 32                  # LR rows per filtering strip
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    blend_params: BlendConfig | None = None
    save_intermediates: bool = False

    def validate(self):
        if self.backend not in ("scalar", "vectorized"):
            raise ValueError("backend must be 'scalar' or 'vectorized'")
        if self.blend not in BLEND_MODES:
            raise ValueError(f"blend must be one of {BLEND_MODES}")
        if self.back_projection_iterations < 0 or self.tile_rows < 1:
            raise ValueError("invalid inference options")


@dataclass
class PolyphaseResult:
    raw_luma: np.ndarray
    final_luma: np.ndarray
    weight: np.ndarray | None
    hash_map: np.ndarray
    counter: FeatureCounter
    info: dict
    intermediates: dict = field(default_factory=dict)


def _grouped_matmul(patches: np.ndarray, h: np.ndarray, W: np.ndarray, timer) -> np.ndarray:
    """out[i] = patches[i] @ W[h[i]]  (W: (hash, taps, R)); one BLAS call per distinct hash."""
    with timer.stage("coefficient_access"):
        order = np.argsort(h, kind="stable")
        hs = h[order]
        uniq, start = np.unique(hs, return_index=True)
        bounds = list(start) + [hs.size]
    out = np.empty((patches.shape[0], W.shape[2]))
    with timer.stage("adaptive_filtering"):
        for k, u in enumerate(uniq):
            idx = order[bounds[k]:bounds[k + 1]]
            out[idx] = patches[idx] @ W[u]
    return out


def filter_polyphase(lr_luma: np.ndarray, hash_map: np.ndarray, weights: np.ndarray, filter_size: int,
                     tile_rows: int = 32, timer=None) -> np.ndarray:
    """(H,W) LR luma -> (H,W,4) output phases. hash_map (H,W): shared hash; (H,W,4): per-phase hashes.
    Processes `tile_rows` LR rows at a time (patch buffer = tile_rows*W*taps floats)."""
    timer = timer or NullTimer()
    lr_luma = np.asarray(lr_luma, dtype=np.float64)
    if tile_rows < 1:
        raise ValueError("tile_rows must be >= 1")
    h, w = lr_luma.shape
    r, taps = filter_size // 2, filter_size ** 2
    if weights.shape[1] != taps:
        raise ValueError("weights tap count does not match filter_size")
    win = sliding_window_view(np.pad(lr_luma, r, mode="edge"), (filter_size, filter_size))
    out = np.empty((h, w, 4))
    shared = hash_map.ndim == 2
    for y0 in range(0, h, tile_rows):
        y1 = min(h, y0 + tile_rows)
        with timer.stage("lr_patch_extraction"):
            patches = win[y0:y1].reshape((y1 - y0) * w, taps)
        if shared:
            res = _grouped_matmul(patches, hash_map[y0:y1].reshape(-1), weights, timer)
        else:
            res = np.empty(((y1 - y0) * w, 4))
            hm = hash_map[y0:y1].reshape(-1, 4)
            for p in range(4):
                res[:, p:p + 1] = _grouped_matmul(patches, hm[:, p], weights[:, :, p:p + 1], timer)
        out[y0:y1] = res.reshape(y1 - y0, w, 4)
    return out


def filter_polyphase_sparse(lr_luma: np.ndarray, hash_map: np.ndarray, weights: np.ndarray,
                            offsets, tile_rows: int = 32, timer=None) -> np.ndarray:
    """Wrapper around sparse.filter_sparse for sparse-offset kernels.

    Parameters
    ----------
    lr_luma : (H, W) float64
    hash_map : (H, W) or (H, W, 4)
    weights : (hash_count, T, 4)
    offsets : sequence of (dx, dy)
    """
    from .sparse import filter_sparse
    return filter_sparse(lr_luma, hash_map, weights, offsets, tile_rows=tile_rows, timer=timer)


def upscale_luma(lr_y: np.ndarray, model: PolyphaseModel, opts: PolyphaseOptions | None = None,
                 counter: FeatureCounter | None = None, timer=None) -> PolyphaseResult:
    opts = opts or PolyphaseOptions()
    opts.validate()
    timer = timer or NullTimer()
    counter = counter if counter is not None else FeatureCounter()
    cfg = model.config
    fcfg = cfg.feature_config()
    lr_y = np.asarray(lr_y, dtype=np.float64)
    bp = opts.blend_params or BlendConfig(**model.metadata["blend"])
    shared = model.hash_granularity == "lr_pixel"
    init = None
    info = dict(variant=model.variant, hash_granularity=model.hash_granularity, backend=opts.backend,
                hr_luma_materialized_for_features=model.metadata.get('feature_domain') == 'hr')
    feats = {}
    if opts.backend == "scalar":
        from reference import polyphase_scalar as PS
        hash_map, init, feats, n_eval = PS.hashes_scalar(lr_y, cfg)
        counter.add(n_eval)
        phases = PS.polyphase_phases_scalar(lr_y, hash_map, model.weights, model.filter_size)
        raw = PS.interleave_scalar(phases)
    else:
        hash_map, init, feats = compute_hashes(lr_y, cfg, counter, timer)
        sparse_offsets = model.metadata.get("sparse_offsets")
        if sparse_offsets is None and "tap_offsets_x" in model.metadata and "tap_offsets_y" in model.metadata:
            sparse_offsets = list(zip(model.metadata["tap_offsets_x"], model.metadata["tap_offsets_y"]))
        if sparse_offsets is not None:
            sparse_offsets = [tuple(o) for o in sparse_offsets]
            phases = filter_polyphase_sparse(lr_y, hash_map, model.weights, sparse_offsets,
                                             opts.tile_rows, timer)
        else:
            phases = filter_polyphase(lr_y, hash_map, model.weights, model.filter_size,
                                      opts.tile_rows, timer)
        with timer.stage("output_interleave"):
            raw = interleave_phases(phases)
    weight, final = None, raw
    if opts.blend != "none":
        if init is None:   # Census needs a bilinear HR luma reference: documented HR intermediate
            with timer.stage("interpolation"):
                init = upscale(lr_y, 2, cfg.interpolation)
            info["hr_luma_materialized_for_blend"] = True
        with timer.stage("census_blending"):
            if opts.backend == "scalar":
                from reference import scalar as S
                weight = (S.structure_weight_scalar(init, bp.census_threshold, bp.lcc_saturation)
                          if opts.blend == "structure"
                          else S.hamming_weight_scalar(init, raw, bp.census_threshold, bp.hamming_max))
            else:
                weight = (cen.structure_weight(init, bp.census_threshold, bp.lcc_saturation)
                          if opts.blend == "structure"
                          else cen.hamming_weight(init, raw, bp.census_threshold, bp.hamming_max))
            final = cen.blend(init, raw, weight)
    if opts.back_projection_iterations:
        with timer.stage("back_projection"):
            final = back_project(final, lr_y, 2, opts.back_projection_iterations,
                                 opts.back_projection_beta, opts.degradation)
        info["back_projection_hr_buffers"] = True
    info["hr_initial_luma_materialized"] = init is not None
    info["feature_evaluations"] = counter.evaluations
    res = PolyphaseResult(raw, final, weight, hash_map, counter, info)
    if opts.save_intermediates:
        res.intermediates = {k: v for k, v in feats.items() if isinstance(v, np.ndarray)}
        res.intermediates.update(hash=hash_map, output_phases=phases)
        if init is not None:
            res.intermediates["initial_luma"] = init
        if weight is not None:
            res.intermediates["census_weight"] = weight
    return res


def upscale_luma_with_weights(lr_y: np.ndarray, model: PolyphaseModel, weights: np.ndarray,
                              opts: PolyphaseOptions | None = None,
                              counter: FeatureCounter | None = None, timer=None) -> PolyphaseResult:
    """Like upscale_luma but uses the given weights array instead of model.weights.

    Useful for evaluating S0–S4 and sparse kernels without modifying the model object.
    The model is used only for its config and metadata (hash parameters, filter_size, etc.).

    Parameters
    ----------
    weights : (hash_count, T, 4) — overrides model.weights; T can differ from model.taps
              if sparse_offsets is provided in model.metadata.
    """
    opts = opts or PolyphaseOptions()
    opts.validate()
    timer = timer or NullTimer()
    counter = counter if counter is not None else FeatureCounter()
    cfg = model.config
    lr_y = np.asarray(lr_y, dtype=np.float64)
    bp = opts.blend_params or BlendConfig(**model.metadata["blend"])
    info = dict(variant=model.variant, hash_granularity=model.hash_granularity, backend=opts.backend,
                hr_luma_materialized_for_features=model.metadata.get('feature_domain') == 'hr',
                weights_overridden=True)
    feats = {}
    init = None
    if opts.backend == "scalar":
        raise NotImplementedError("scalar backend not supported in upscale_luma_with_weights")
    hash_map, init, feats = compute_hashes(lr_y, cfg, counter, timer)
    sparse_offsets = model.metadata.get("sparse_offsets")
    if sparse_offsets is not None:
        sparse_offsets = [tuple(o) for o in sparse_offsets]
        phases = filter_polyphase_sparse(lr_y, hash_map, weights, sparse_offsets, opts.tile_rows, timer)
    else:
        # Infer filter_size from weights shape (T = fs^2)
        T = weights.shape[1]
        fs = int(round(T ** 0.5))
        if fs * fs != T:
            raise ValueError(f"weights.shape[1]={T} is not a perfect square; "
                             "provide sparse_offsets in model.metadata for non-square kernels")
        phases = filter_polyphase(lr_y, hash_map, weights, fs, opts.tile_rows, timer)
    with timer.stage("output_interleave"):
        raw = interleave_phases(phases)
    weight, final = None, raw
    if opts.blend != "none":
        if init is None:
            with timer.stage("interpolation"):
                init = upscale(lr_y, 2, cfg.interpolation)
            info["hr_luma_materialized_for_blend"] = True
        with timer.stage("census_blending"):
            weight = (cen.structure_weight(init, bp.census_threshold, bp.lcc_saturation)
                      if opts.blend == "structure"
                      else cen.hamming_weight(init, raw, bp.census_threshold, bp.hamming_max))
            final = cen.blend(init, raw, weight)
    if opts.back_projection_iterations:
        with timer.stage("back_projection"):
            final = back_project(final, lr_y, 2, opts.back_projection_iterations,
                                 opts.back_projection_beta, opts.degradation)
        info["back_projection_hr_buffers"] = True
    info["hr_initial_luma_materialized"] = init is not None
    info["feature_evaluations"] = counter.evaluations
    res = PolyphaseResult(raw, final, weight, hash_map, counter, info)
    return res


def upscale_rgb(lr_rgb: np.ndarray, model: PolyphaseModel, opts: PolyphaseOptions | None = None,
                counter: FeatureCounter | None = None, timer=None):
    """float RGB [0,1] (H,W,3) -> (float32 HR RGB (2H,2W,3), PolyphaseResult)."""
    opts = opts or PolyphaseOptions()
    timer = timer or NullTimer()
    with timer.stage("color_conversion"):
        ycc = rgb_to_ycbcr(lr_rgb)
    res = upscale_luma(ycc[..., 0], model, opts, counter, timer)
    with timer.stage("chroma_reconstruction"):
        if opts.backend == "scalar":
            rgb = _reconstruct_scalar(res.final_luma, ycc[..., 1], ycc[..., 2])
        else:
            rgb = reconstruct_rgb(res.final_luma, ycc[..., 1], ycc[..., 2], opts.tile_rows)
    return rgb, res


def _reconstruct_scalar(luma_hr, cb, cr):
    from reference import polyphase_scalar as PS
    from ..color import ycbcr_to_rgb
    pcb, pcr = PS.phase_bilinear_scalar(cb), PS.phase_bilinear_scalar(cr)
    h, w = cb.shape
    out = np.zeros((2 * h, 2 * w, 3), dtype=np.float32)
    for y in range(h):
        for x in range(w):
            for p in range(4):
                ycc = np.array([luma_hr[2 * y + (p >> 1), 2 * x + (p & 1)], pcb[y, x, p], pcr[y, x, p]])
                out[2 * y + (p >> 1), 2 * x + (p & 1)] = np.clip(ycbcr_to_rgb(ycc), 0, 1)
    return out
