"""Reference inference pipeline (scalar oracle and vectorized backends)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import census as cen
from .back_projection import back_project
from .color import rgb_to_ycbcr, ycbcr_to_rgb
from .config import BlendConfig, DegradationConfig, RaisrConfig
from .filters import apply_filters
from .interpolation import upscale
from .model import RaisrModel
from .trainer import compute_filter_ids

BLEND_MODES = ("none", "structure", "hamming")
BACKENDS = ("scalar", "vectorized")


@dataclass
class InferenceOptions:
    backend: str = "vectorized"
    blend: str = "none"
    back_projection_iterations: int = 0
    back_projection_beta: float = 1.0
    tile_rows: int = 32
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    blend_params: BlendConfig | None = None   # None -> use model metadata
    save_intermediates: bool = False

    def validate(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if self.blend not in BLEND_MODES:
            raise ValueError(f"blend must be one of {BLEND_MODES}")
        if self.back_projection_iterations < 0 or self.tile_rows < 1:
            raise ValueError("invalid inference options")


@dataclass
class LumaResult:
    init: np.ndarray
    raw: np.ndarray
    weight: np.ndarray | None
    final: np.ndarray
    filter_ids: np.ndarray
    intermediates: dict = field(default_factory=dict)


def _blend_params(model: RaisrModel, opts: InferenceOptions) -> BlendConfig:
    if opts.blend_params is not None:
        return opts.blend_params
    return BlendConfig(**model.metadata["blend"])


def upscale_luma(lr_y: np.ndarray, model: RaisrModel, opts: InferenceOptions) -> LumaResult:
    opts.validate()
    cfg = model.config
    bp = _blend_params(model, opts)
    if opts.backend == "scalar":
        from reference import scalar as S
        init = S.upscale_bilinear(lr_y, cfg.scale) if cfg.interpolation == "bilinear" \
            else upscale(lr_y, cfg.scale, cfg.interpolation)
        feats = S.features_scalar(init, cfg.features)
        fids = S.filter_ids_scalar(feats, cfg)
        raw = S.apply_filters_scalar(init, fids, model.flat_weights, cfg.filter_size)
        weight = None
        if opts.blend == "structure":
            weight = S.structure_weight_scalar(init, bp.census_threshold, bp.lcc_saturation)
        elif opts.blend == "hamming":
            weight = S.hamming_weight_scalar(init, raw, bp.census_threshold, bp.hamming_max)
    else:
        init = upscale(lr_y, cfg.scale, cfg.interpolation)
        fids, feats, parts = compute_filter_ids(init, cfg)
        raw = apply_filters(init, fids, model.flat_weights, cfg.filter_size, opts.tile_rows)
        weight = None
        if opts.blend == "structure":
            weight = cen.structure_weight(init, bp.census_threshold, bp.lcc_saturation)
        elif opts.blend == "hamming":
            weight = cen.hamming_weight(init, raw, bp.census_threshold, bp.hamming_max)
    final = raw if weight is None else cen.blend(init, raw, weight)
    if opts.back_projection_iterations:
        final = back_project(final, lr_y, cfg.scale, opts.back_projection_iterations,
                             opts.back_projection_beta, opts.degradation)
    res = LumaResult(init, raw, weight, final, fids)
    if opts.save_intermediates:
        res.intermediates = _intermediates(res, feats, cfg)
    return res


def _intermediates(res: LumaResult, feats: dict, cfg: RaisrConfig) -> dict:
    from .hashing import quantize_features, hash_id
    from .pixel_type import pixel_type_map
    a, s, c = quantize_features(feats["angle"], feats["strength"], feats["coherence"], cfg.features)
    h, w = res.init.shape
    d = dict(initial_luma=res.init, gradient_x=feats["gx"], gradient_y=feats["gy"],
             gradient_magnitude_x=np.abs(feats["gx"]), gradient_magnitude_y=np.abs(feats["gy"]),
             angle=feats["angle"], strength=feats["strength"], coherence=feats["coherence"],
             angle_bin=a, strength_bin=s, coherence_bin=c,
             pixel_type=pixel_type_map(h, w, cfg.scale), hash_id=hash_id(a, s, c, cfg.features),
             filter_id=res.filter_ids, raw_filtered_luma=res.raw, final_luma=res.final)
    if res.weight is not None:
        d["census_weight"] = res.weight
    return d


def upscale_rgb(lr_rgb: np.ndarray, model: RaisrModel, opts: InferenceOptions | None = None):
    """float RGB [0,1] (H,W,3) -> (float32 RGB (2H,2W,3), LumaResult)."""
    opts = opts or InferenceOptions()
    cfg = model.config
    ycc = rgb_to_ycbcr(lr_rgb)
    res = upscale_luma(ycc[..., 0], model, opts)
    chroma = upscale(ycc[..., 1:], cfg.scale, cfg.chroma_interpolation)
    out = np.concatenate([res.final[..., None], chroma], axis=-1)
    rgb = np.clip(ycbcr_to_rgb(out), 0.0, 1.0).astype(np.float32)
    return rgb, res
