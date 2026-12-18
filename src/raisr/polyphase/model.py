"""Polyphase model (format version 2) + dispatching loader. See docs/polyphase_model_format.md."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..model import ModelFormatError, RaisrModel, load_model as load_phase0_model
from .config import PolyphaseConfig, polyphase_config_from_dict
from ..config import ConfigError

POLY_FORMAT_VERSION = 2
POLY_ALGORITHM = "raisr_polyphase"
COEFFICIENT_LAYOUT = "hash_tap_phase"
STAT_KEYS = ("count", "coeff_sum", "coeff_min", "coeff_max", "l1", "l2", "rank", "cond", "residual",
             "solver", "reg", "fallback")
GENERATION_METHODS = ("exact_conversion", "direct_training")
VARIANT_RULES = {("exact_conversion", "hr_pixel"): "V1", ("direct_training", "hr_pixel"): "V2",
                 ("direct_training", "lr_pixel"): "V3"}
HASH_MODE_VARIANT = {"anchor": "V4", "pooled": "V4", "phase_aware": "V5"}   # Phase 2 experimental variants


@dataclass
class PolyphaseModel:
    weights: np.ndarray                 # (hash, tap, phase) float64 master coefficients
    metadata: dict
    stats: dict[str, np.ndarray] = field(default_factory=dict)   # each (hash, 4)

    # ---- properties --------------------------------------------------------------
    @property
    def filter_size(self) -> int:
        return int(self.metadata["filter_size"])

    @property
    def hash_count(self) -> int:
        return self.weights.shape[0]

    @property
    def taps(self) -> int:
        return self.weights.shape[1]

    @property
    def hash_granularity(self) -> str:
        return self.metadata["hash_granularity"]

    @property
    def variant(self) -> str:
        hm = self.metadata.get("hash_mode", "auto")
        if hm in HASH_MODE_VARIANT:
            return HASH_MODE_VARIANT[hm]
        return VARIANT_RULES[(self.metadata["filter_generation_method"], self.hash_granularity)]

    @property
    def config(self) -> PolyphaseConfig:
        return polyphase_config_from_dict(self.metadata["config"])

    def feature_config(self):
        return self.config.feature_config()

    # ---- coefficient views (all preserve ordering exactly) ----------------------------
    @property
    def flat_weights(self) -> np.ndarray:
        """index = (hash*taps + tap)*4 + phase"""
        return self.weights.reshape(-1)

    def flat_index(self, hash_id: int, tap: int, phase: int) -> int:
        return (hash_id * self.taps + tap) * 4 + phase

    def as_hash_phase_tap(self) -> np.ndarray:
        return np.ascontiguousarray(self.weights.transpose(0, 2, 1))

    def as_6d(self) -> np.ndarray:
        """[angle, strength, coherence, phase, tap_y, tap_x]"""
        m = self.metadata
        fs = self.filter_size
        return self.as_hash_phase_tap().reshape(m["angle_bins"], m["strength_bins"], m["coherence_bins"],
                                                4, fs, fs)

    def validate(self) -> None:
        m = self.metadata
        if m.get("model_format_version") != POLY_FORMAT_VERSION:
            raise ModelFormatError(f"unsupported polyphase model format version {m.get('model_format_version')!r}")
        if m.get("algorithm") != POLY_ALGORITHM:
            raise ModelFormatError(f"unknown algorithm {m.get('algorithm')!r}")
        if m.get("filter_domain") != "lr":
            raise ModelFormatError("polyphase models must have filter_domain='lr'")
        if m.get("coefficient_layout") != COEFFICIENT_LAYOUT:
            raise ModelFormatError(f"unsupported coefficient_layout {m.get('coefficient_layout')!r}")
        if m.get("phase_count") != 4 or m.get("upscale_factor") != 2 or m.get("phase_layout") != "row_major_2x2":
            raise ModelFormatError("unsupported phase configuration")
        key = (m.get("filter_generation_method"), m.get("hash_granularity"))
        if key not in VARIANT_RULES:
            raise ModelFormatError(f"inconsistent generation method / hash granularity: {key}")
        hm = m.get("hash_mode", "auto")
        want = {"auto": (m.get("feature_domain") == "lr"), "anchor": True, "pooled": True,
                "phase_aware": False}.get(hm)
        if want is None or (hm in ("anchor", "pooled") and m.get("feature_domain") != "hr") or \
                (hm == "phase_aware" and m.get("feature_domain") != "lr"):
            raise ModelFormatError(f"invalid hash_mode {hm!r} for feature_domain {m.get('feature_domain')!r}")
        if want != (m["hash_granularity"] == "lr_pixel"):
            raise ModelFormatError("feature_domain/hash_mode inconsistent with hash_granularity")
        try:
            cfg_hash = m["angle_bins"] * m["strength_bins"] * m["coherence_bins"]
            fs = m["filter_size"]
        except KeyError as e:
            raise ModelFormatError(f"missing metadata field {e}") from None
        tap_count = m.get("filter_tap_count", fs * fs)
        if fs % 2 == 0 or tap_count <= 0 or tap_count > fs * fs or m.get("filter_radius") != fs // 2:
            raise ModelFormatError("filter size metadata inconsistent")
        if self.weights.shape != (cfg_hash, tap_count, 4):
            raise ModelFormatError(f"weights shape {self.weights.shape} != {(cfg_hash, tap_count, 4)}")
        if len(m["strength_thresholds"]) != m["strength_bins"] - 1 or \
                len(m["coherence_thresholds"]) != m["coherence_bins"] - 1:
            raise ModelFormatError("threshold arrays inconsistent with bin counts")
        try:
            polyphase_config_from_dict(m["config"])
        except (ConfigError, KeyError, TypeError) as e:
            raise ModelFormatError(f"invalid embedded configuration: {e}") from None
        if not np.all(np.isfinite(self.weights)):
            raise ModelFormatError("model contains NaN or infinite coefficients")

    def storage_bytes(self, precision: str = "float64") -> int:
        return self.weights.size * np.dtype(precision).itemsize


def fingerprint_arrays(weights: np.ndarray, metadata: dict) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(weights, dtype=np.float64).tobytes())
    h.update(json.dumps({k: v for k, v in metadata.items() if k != "config"}, sort_keys=True,
                        default=str).encode())
    return h.hexdigest()


def build_metadata(cfg: PolyphaseConfig, method: str, dataset_fingerprint: str, samples: int,
                   extra: dict | None = None, tap_count: int | None = None) -> dict:
    f = cfg.features
    actual_taps = tap_count if tap_count is not None else cfg.taps
    m = dict(
        model_format_version=POLY_FORMAT_VERSION, algorithm=POLY_ALGORITHM,
        filter_domain="lr", feature_domain=f.domain, hash_granularity=cfg.hash_granularity,
        filter_generation_method=method, variant=None, hash_mode=f.hash_mode,
        upscale_factor=cfg.scale, filter_size=cfg.filter_size, filter_radius=cfg.radius,
        filter_tap_count=actual_taps, phase_count=4, phase_layout="row_major_2x2",
        phase_mapping="phase = phase_y*2 + phase_x; HR(2x+px, 2y+py)",
        coefficient_layout=COEFFICIENT_LAYOUT,
        coefficient_index="((hash*tap_count + tap)*4 + phase); tap = tap_y*filter_size + tap_x; "
                          "hash = (angle*S + strength)*C + coherence",
        coefficient_precision="float64",
        gradient_operator=f.gradient_operator, gradient_window=f.gradient_window, gradient_sigma=f.gaussian_sigma,
        strength_definition="lambda1 of the Gaussian-weighted (sum=1) structure tensor of luma in [0,1]",
        coherence_definition="(sqrt(l1)-sqrt(l2))/(sqrt(l1)+sqrt(l2)); 0 for flat",
        angle_definition="0.5*atan2(2B, A-C) in [0, pi) (dominant gradient direction)",
        angle_bins=f.angle_bins, strength_bins=f.strength_bins, coherence_bins=f.coherence_bins,
        strength_thresholds=list(f.strength_thresholds), coherence_thresholds=list(f.coherence_thresholds),
        threshold_mode=f.threshold_mode, flat_epsilon=f.flat_epsilon, tensor_snap_rel=f.tensor_snap_rel,
        interpolation=cfg.interpolation, chroma_interpolation=cfg.chroma_interpolation,
        coordinate_convention="half_pixel: lr = (hr + 0.5)/2 - 0.5, origin upper-left, [y,x]",
        boundary_handling="clamp_to_edge", color_space=cfg.color_space,
        intensity_normalization="float [0,1], gamma-encoded RGB",
        solver_configuration=dict(mode=cfg.solver.mode, regularization=cfg.solver.regularization,
                                  min_samples=cfg.solver.min_samples, rank_rtol=cfg.solver.rank_rtol,
                                  dc=cfg.solver.dc, first_moment=cfg.solver.first_moment,
                                  prior_strength=cfg.solver.prior_strength, max_cond=cfg.solver.max_cond,
                                  min_rank_fraction=cfg.solver.min_rank_fraction),
        sampling=dict(mode=cfg.sampling.mode, weighting=cfg.sampling.weighting, margin=cfg.margin),
        required_lr_halo=cfg.derived_margin,
        gaussian_window=f.gradient_window, tap_order="row_major tap_y*filter_size + tap_x",
        color_conversion="BT.601 full-range YCbCr; chroma: phase-specific bilinear",
        hr_hash_thresholds_note="thresholds are frozen model constants",
        blend=dict(census_threshold=cfg.blend.census_threshold, lcc_saturation=cfg.blend.lcc_saturation,
                   hamming_max=cfg.blend.hamming_max),
        training_dataset_fingerprint=dataset_fingerprint, training_sample_count=int(samples),
        config=cfg.to_dict())
    m["variant"] = (HASH_MODE_VARIANT.get(f.hash_mode) or VARIANT_RULES.get((method, cfg.hash_granularity)))
    if extra:
        m.update(extra)
    return m


def save_polyphase_model(model: PolyphaseModel, path, precision: str = "fp64") -> None:
    if precision not in ("fp64", "fp32"):
        raise ValueError("precision must be 'fp64' or 'fp32'")
    model.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(model.metadata)
    meta["coefficient_precision"] = "float64" if precision == "fp64" else "float32"
    w = model.weights.astype(np.float64 if precision == "fp64" else np.float32)
    arrays = {f"stat_{k}": np.asarray(v) for k, v in model.stats.items()}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, weights=w, metadata=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def load_polyphase_model(path) -> PolyphaseModel:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            weights = z["weights"].astype(np.float64)
            stats = {k[5:]: z[k] for k in z.files if k.startswith("stat_")}
    except FileNotFoundError:
        raise ModelFormatError(f"model file not found: {path}") from None
    except (OSError, KeyError, ValueError) as e:
        raise ModelFormatError(f"cannot read model {path}: {e}") from None
    m = PolyphaseModel(weights, meta, stats)
    m.validate()
    return m


def load_any_model(path) -> RaisrModel | PolyphaseModel:
    """Dispatch on EXPLICIT metadata (never on array shapes): v1 -> Phase 0, v2 -> polyphase."""
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
    except FileNotFoundError:
        raise ModelFormatError(f"model file not found: {path}") from None
    except (OSError, KeyError, ValueError) as e:
        raise ModelFormatError(f"cannot read model {path}: {e}") from None
    version = meta.get("model_format_version", meta.get("format_version"))
    if version == 1 and meta.get("algorithm") != POLY_ALGORITHM:
        return load_phase0_model(path)
    if version == POLY_FORMAT_VERSION:
        return load_polyphase_model(path)
    raise ModelFormatError(f"unsupported model format version {version!r}")
