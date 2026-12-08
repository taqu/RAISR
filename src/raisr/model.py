"""Model container + NPZ (no pickle) serialization. See docs/model_format.md."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import ConfigError, FeatureConfig, RaisrConfig, config_from_dict

MODEL_FORMAT_VERSION = 1
ALGORITHM_ID = "raisr-original-cpu-reference"
STAT_KEYS = ("count", "coeff_sum", "coeff_min", "coeff_max", "l1", "l2", "cond", "rank",
             "residual", "solver", "fallback")


class ModelFormatError(ValueError):
    pass


@dataclass
class RaisrModel:
    weights: np.ndarray            # (A, S, C, T, fs, fs) float64 master coefficients
    metadata: dict
    stats: dict[str, np.ndarray] = field(default_factory=dict)  # each (F,)

    @property
    def flat_weights(self) -> np.ndarray:
        """(filter_id, tap_id) view of the canonical table."""
        w = self.weights
        return w.reshape(-1, w.shape[-1] * w.shape[-2])

    @property
    def config(self) -> RaisrConfig:
        return config_from_dict(self.metadata["config"])

    @property
    def filter_size(self) -> int:
        return self.weights.shape[-1]

    def validate(self) -> None:
        m = self.metadata
        if m.get("format_version") != MODEL_FORMAT_VERSION:
            raise ModelFormatError(f"unsupported model format version {m.get('format_version')!r}")
        if m.get("algorithm") != ALGORITHM_ID:
            raise ModelFormatError(f"unknown algorithm {m.get('algorithm')!r}")
        if m.get("filter_domain") != "hr":
            raise ModelFormatError("Phase 0 inference only supports filter_domain='hr'")
        try:
            cfg = config_from_dict(m["config"])
        except (ConfigError, KeyError, TypeError) as e:
            raise ModelFormatError(f"invalid embedded configuration: {e}") from None
        f = cfg.features
        expect = (f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types,
                  cfg.filter_size, cfg.filter_size)
        if self.weights.shape != expect:
            raise ModelFormatError(f"weights shape {self.weights.shape} != expected {expect}")
        if m.get("scale") != cfg.scale or m.get("filter_size") != cfg.filter_size:
            raise ModelFormatError("metadata inconsistent with embedded configuration")
        if not np.all(np.isfinite(self.weights)):
            raise ModelFormatError("model contains NaN or infinite coefficients")

    def ensure_compatible(self, cfg: RaisrConfig) -> None:
        """Reject a config whose feature/filter layout differs from this model."""
        mine = self.config
        for name in ("scale", "filter_size", "filter_domain", "interpolation", "color_space"):
            if getattr(mine, name) != getattr(cfg, name):
                raise ModelFormatError(f"config.{name}={getattr(cfg, name)!r} incompatible "
                                       f"with model ({getattr(mine, name)!r})")
        if mine.features != cfg.features:
            raise ModelFormatError("feature configuration incompatible with model")


def build_metadata(cfg: RaisrConfig, dataset_fingerprint: str, samples: int,
                   extra: dict | None = None) -> dict:
    f = cfg.features
    m = dict(
        format_version=MODEL_FORMAT_VERSION,
        algorithm=ALGORITHM_ID,
        filter_domain=cfg.filter_domain,
        scale=cfg.scale,
        filter_size=cfg.filter_size,
        gradient_operator=f.gradient_operator,
        gradient_window=f.gradient_window,
        gaussian_sigma=f.gaussian_sigma,
        angle_bins=f.angle_bins,
        strength_thresholds=list(f.strength_thresholds),
        coherence_thresholds=list(f.coherence_thresholds),
        pixel_type_layout="pixel_type = (y % scale) * scale + (x % scale), absolute HR coords",
        weight_layout="weights[angle, strength, coherence, pixel_type, tap_y, tap_x]; "
                      "hash=(a*S+s)*C+c; filter_id=hash*T+pixel_type; taps row-major, center (r,r)",
        color_space=cfg.color_space,
        intensity_normalization="float [0,1], gamma-encoded RGB, no linearization",
        interpolation=cfg.interpolation,
        chroma_interpolation=cfg.chroma_interpolation,
        coordinate_convention="origin upper-left, [y,x]; lr = (hr + 0.5)/scale - 0.5",
        boundary=cfg.boundary,
        solver=dict(mode=cfg.solver.mode, alpha=cfg.solver.alpha,
                    alpha_relative=cfg.solver.alpha_relative,
                    min_samples=cfg.solver.min_samples, rank_rtol=cfg.solver.rank_rtol),
        blend=dict(census_threshold=cfg.blend.census_threshold,
                   lcc_saturation=cfg.blend.lcc_saturation, hamming_max=cfg.blend.hamming_max),
        dataset_fingerprint=dataset_fingerprint,
        training_samples=int(samples),
        weights_dtype="float64",
        config=cfg.to_dict(),
    )
    if extra:
        m.update(extra)
    return m


def save_model(model: RaisrModel, path: str | Path, precision: str = "fp64") -> None:
    """Atomic NPZ write. precision='fp32' exports runtime float32 coefficients."""
    if precision not in ("fp64", "fp32"):
        raise ValueError("precision must be 'fp64' or 'fp32'")
    model.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(model.metadata)
    meta["weights_dtype"] = "float64" if precision == "fp64" else "float32"
    w = model.weights.astype(np.float64 if precision == "fp64" else np.float32)
    arrays = {f"stat_{k}": np.asarray(v) for k, v in model.stats.items()}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, weights=w, metadata=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)


def load_model(path: str | Path) -> RaisrModel:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            weights = z["weights"].astype(np.float64)
            stats = {k[5:]: z[k] for k in z.files if k.startswith("stat_")}
    except FileNotFoundError:
        raise ModelFormatError(f"model file not found: {path}") from None
    except (OSError, KeyError, ValueError) as e:
        raise ModelFormatError(f"cannot read model {path}: {e}") from None
    model = RaisrModel(weights=weights, metadata=meta, stats=stats)
    model.validate()
    return model
