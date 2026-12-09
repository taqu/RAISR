"""Polyphase (Phase 1) configuration. Reuses the Phase 0 strict TOML builder."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import (BackProjectionConfig, BlendConfig, ConfigError, DegradationConfig,
                      FeatureConfig, TrainConfig, _build)

ALGORITHM = "raisr_polyphase"


@dataclass(frozen=True)
class UpscaleSpec:
    factor: int = 2


@dataclass(frozen=True)
class FilterSpec:
    domain: str = "lr"
    size: int = 5


@dataclass(frozen=True)
class PolyFeatureSpec:
    domain: str = "lr"                  # "lr" -> V3 (shared hash), "hr" -> V2 (per-phase hash)
    gradient_operator: str = "central_difference"
    gradient_window: int = 3
    gaussian_sigma: float = 1.0
    angle_bins: int = 24
    strength_bins: int = 3
    coherence_bins: int = 3
    strength_thresholds: tuple[float, ...] = ()
    coherence_thresholds: tuple[float, ...] = ()
    threshold_mode: str = "fixed"       # "fixed": taken from this file; "file": --thresholds JSON required
    flat_epsilon: float = 1.0e-12
    tensor_snap_rel: float = 1.0e-12
    hash_mode: str = "auto"             # auto (lr: V3 shared / hr: V2 per-phase) | anchor, pooled (V4, hr) | phase_aware (V5, lr)


@dataclass(frozen=True)
class PolySolverSpec:
    mode: str = "reference"             # reference | tikhonov | dc
    regularization: float = 0.0         # relative: reg * max(trace(Q)/taps, eps) * I
    min_samples: int = 1000
    rank_rtol: float = 1.0e-12
    # ---- Phase 2 (all default to the Phase 1 behaviour) ----
    dc: bool = False                    # sum(W[:, phase]) = 1 (independent of `mode`; mode 'dc' implies it)
    first_moment: bool = False          # + sum(w*dx) = phase offset x, sum(w*dy) = phase offset y
    prior_strength: float = 0.0         # bilinear-prior regularisation: (Q + a I) W = V + a W_prior, a = strength*scale
    max_cond: float = 0.0               # >0: a bucket whose condition number exceeds this is NOT directly solved
    min_rank_fraction: float = 0.0      # >0: bucket with rank < fraction*taps is NOT directly solved


@dataclass(frozen=True)
class SamplingSpec:
    """Training-sample selection (spec 11.1). weighting: 'none' (every selected sample weight 1) or 'preserve'
    (stratified modes use importance weights 1/p so the ORIGINAL sample distribution is preserved)."""
    mode: str = "all_valid"             # all_valid | uniform_random | stratified_hash | stratified_strength
    samples_per_stratum: int = 0        # per image, stratified modes (0 -> max_pixels_per_image // strata)
    weighting: str = "none"
    margin: int = 0                     # >0: common valid margin (LR px) overriding the derived one (nested-support runs)


@dataclass(frozen=True)
class PolyphaseConfig:
    algorithm: str = ALGORITHM
    interpolation: str = "bilinear"
    chroma_interpolation: str = "bilinear"
    color_space: str = "ycbcr_bt601_full"
    boundary: str = "clamp"
    coordinate_convention: str = "half_pixel"
    upscale: UpscaleSpec = field(default_factory=UpscaleSpec)
    filter: FilterSpec = field(default_factory=FilterSpec)
    features: PolyFeatureSpec = field(default_factory=PolyFeatureSpec)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    solver: PolySolverSpec = field(default_factory=PolySolverSpec)
    sampling: SamplingSpec = field(default_factory=SamplingSpec)
    blend: BlendConfig = field(default_factory=BlendConfig)
    back_projection: BackProjectionConfig = field(default_factory=BackProjectionConfig)

    # ---- derived ------------------------------------------------------------
    @property
    def scale(self) -> int:
        return self.upscale.factor

    @property
    def phase_count(self) -> int:
        return self.scale ** 2

    @property
    def filter_size(self) -> int:
        return self.filter.size

    @property
    def radius(self) -> int:
        return self.filter.size // 2

    @property
    def taps(self) -> int:
        return self.filter.size ** 2

    @property
    def hash_count(self) -> int:
        f = self.features
        return f.angle_bins * f.strength_bins * f.coherence_bins

    @property
    def variant(self) -> str:
        return {"auto": {"lr": "V3", "hr": "V2"}[self.features.domain], "anchor": "V4", "pooled": "V4",
                "phase_aware": "V5"}[self.features.hash_mode]

    @property
    def hash_granularity(self) -> str:
        """lr_pixel: ONE hash per LR pixel shared by the 4 phases (V3, V4); hr_pixel: one hash per phase (V1, V2, V5)."""
        m = self.features.hash_mode
        if m in ("anchor", "pooled"):
            return "lr_pixel"
        if m == "phase_aware":
            return "hr_pixel"
        return "lr_pixel" if self.features.domain == "lr" else "hr_pixel"

    def feature_config(self) -> FeatureConfig:
        f = self.features
        return FeatureConfig(f.gradient_operator, f.gradient_window, f.gaussian_sigma, f.angle_bins,
                             tuple(f.strength_thresholds), tuple(f.coherence_thresholds),
                             f.flat_epsilon, f.tensor_snap_rel)

    @property
    def margin(self) -> int:
        """LR-pixel border excluded from training so patches AND features are fully valid."""
        if self.sampling.margin > 0:
            if self.sampling.margin < self.derived_margin:
                raise ConfigError(f"sampling.margin {self.sampling.margin} < required {self.derived_margin}")
            return self.sampling.margin
        return self.derived_margin

    @property
    def derived_margin(self) -> int:
        from .coordinates import required_halo
        if self.features.hash_mode == "phase_aware":   # + 1 LR pixel of tensor interpolation (spec 21.4)
            return max(self.radius, self.features.gradient_window // 2 + 2)
        if self.features.domain == "lr":
            return required_halo(self.filter.size, self.features.gradient_window)
        hr_margin = 1 + self.features.gradient_window // 2
        return max(self.radius, math.ceil((hr_margin + 1) / self.scale))

    def validate(self, need_thresholds: bool = True) -> "PolyphaseConfig":
        if self.algorithm != ALGORITHM:
            raise ConfigError(f"algorithm must be {ALGORITHM!r}")
        if self.upscale.factor != 2:
            raise ConfigError("Phase 1 supports upscale.factor = 2 only")
        if self.filter.domain != "lr":
            raise ConfigError("polyphase filters must have filter.domain = 'lr'")
        if self.filter.size < 1 or self.filter.size % 2 == 0:
            raise ConfigError("filter.size must be a positive odd integer")
        f = self.features
        if f.domain not in ("lr", "hr"):
            raise ConfigError("features.domain must be 'lr' or 'hr'")
        if f.hash_mode not in ("auto", "anchor", "pooled", "phase_aware"):
            raise ConfigError("features.hash_mode must be auto, anchor, pooled or phase_aware")
        if f.hash_mode in ("anchor", "pooled") and f.domain != "hr":
            raise ConfigError("hash_mode anchor/pooled (V4) requires features.domain = 'hr'")
        if f.hash_mode == "phase_aware" and f.domain != "lr":
            raise ConfigError("hash_mode phase_aware (V5) requires features.domain = 'lr'")
        if f.threshold_mode not in ("fixed", "file"):
            raise ConfigError("features.threshold_mode must be 'fixed' or 'file'")
        if f.strength_bins < 1 or f.coherence_bins < 1:
            raise ConfigError("strength_bins and coherence_bins must be >= 1")
        if self.interpolation != "bilinear":
            raise ConfigError("Phase 1 polyphase supports interpolation = 'bilinear' only")
        if self.chroma_interpolation != "bilinear":
            raise ConfigError("Phase 1 supports chroma_interpolation = 'bilinear' only")
        if self.color_space != "ycbcr_bt601_full" or self.boundary != "clamp" \
                or self.coordinate_convention != "half_pixel":
            raise ConfigError("unsupported color_space / boundary / coordinate_convention")
        if need_thresholds and not (f.threshold_mode == "file" and not f.strength_thresholds):
            if len(f.strength_thresholds) != f.strength_bins - 1 or len(f.coherence_thresholds) != f.coherence_bins - 1:
                raise ConfigError("threshold array lengths must equal bins - 1")
            self.feature_config().validate()
        s = self.solver
        sp = self.sampling
        if sp.mode not in ("all_valid", "uniform_random", "stratified_hash", "stratified_strength"):
            raise ConfigError(f"unknown sampling.mode {sp.mode!r}")
        if sp.weighting not in ("none", "preserve"):
            raise ConfigError("sampling.weighting must be 'none' or 'preserve'")
        if sp.mode == "uniform_random" and not self.train.max_pixels_per_image:
            raise ConfigError("sampling.mode uniform_random needs train.max_pixels_per_image > 0")
        if s.prior_strength < 0 or s.max_cond < 0 or not (0 <= s.min_rank_fraction <= 1):
            raise ConfigError("invalid prior_strength / max_cond / min_rank_fraction")
        if s.mode not in ("reference", "tikhonov", "dc", "prior"):
            raise ConfigError(f"unknown solver mode {s.mode!r}")
        if s.regularization < 0:
            raise ConfigError("regularization must be >= 0")
        if s.mode == "tikhonov" and s.regularization <= 0:
            raise ConfigError("tikhonov mode requires regularization > 0")
        if s.mode == "reference" and (s.regularization != 0 or s.prior_strength != 0):
            raise ConfigError("reference mode is unregularized; use mode='tikhonov' or 'prior'")
        if s.mode == "prior" and s.prior_strength <= 0:
            raise ConfigError("prior mode requires prior_strength > 0")
        for sub in (self.degradation, self.train, self.blend, self.back_projection):
            sub.validate()
        if f.gradient_window < 1 or f.gradient_window % 2 == 0 or f.gaussian_sigma <= 0:
            raise ConfigError("invalid gradient_window / gaussian_sigma")
        return self

    def with_thresholds(self, strength, coherence) -> "PolyphaseConfig":
        f = dataclasses.replace(self.features, strength_thresholds=tuple(float(v) for v in strength),
                                coherence_thresholds=tuple(float(v) for v in coherence))
        return dataclasses.replace(self, features=f).validate()

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def polyphase_config_from_dict(data: dict[str, Any], need_thresholds: bool = True) -> PolyphaseConfig:
    return _build(PolyphaseConfig, data).validate(need_thresholds)


def is_polyphase_toml(path: str | Path) -> bool:
    try:
        with open(path, "rb") as fh:
            return tomllib.load(fh).get("algorithm") == ALGORITHM
    except (OSError, tomllib.TOMLDecodeError):
        return False


def load_polyphase_config(path: str | Path, need_thresholds: bool = True) -> PolyphaseConfig:
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from None
    return polyphase_config_from_dict(data, need_thresholds)


def load_thresholds_file(path: str | Path) -> tuple[list[float], list[float]]:
    """User-provided / calibrated threshold file: {"strength_thresholds": [...], "coherence_thresholds": [...]}."""
    try:
        with open(path) as fh:
            d = json.load(fh)
        s, c = list(map(float, d["strength_thresholds"])), list(map(float, d["coherence_thresholds"]))
    except FileNotFoundError:
        raise ConfigError(f"thresholds file not found: {path}") from None
    except (KeyError, ValueError, TypeError) as e:
        raise ConfigError(f"invalid thresholds file {path}: {e}") from None
    for name, t in (("strength", s), ("coherence", c)):
        if not all(math.isfinite(v) for v in t) or any(b <= a for a, b in zip(t, t[1:])):
            raise ConfigError(f"{name} thresholds must be finite and strictly increasing")
    return s, c


def resolve_thresholds(cfg: PolyphaseConfig, thresholds_file: str | Path | None) -> PolyphaseConfig:
    """Freeze thresholds: --thresholds file overrides; 'file' mode without a file is an error."""
    if thresholds_file is not None:
        s, c = load_thresholds_file(thresholds_file)
        return cfg.with_thresholds(s, c)
    if cfg.features.threshold_mode == "file" and not cfg.features.strength_thresholds:
        raise ConfigError("features.threshold_mode = 'file': pass --thresholds <json> "
                          "(create it with `raisr calibrate`)")
    return cfg.validate()


@dataclass(frozen=True)
class ConversionConfig:
    method: str = "exact-polyphase"
    sum_tolerance: float = 1.0e-10
    verify_oracle: bool = True


def load_conversion_config(path: str | Path | None) -> ConversionConfig:
    if path is None:
        return ConversionConfig()
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return _build(ConversionConfig, data.get("conversion", {}), "conversion")
