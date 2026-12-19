"""Configuration dataclasses, TOML loading and validation.

Every algorithm parameter is explicit. Unknown keys are rejected so typos never
silently fall back to defaults.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised for invalid configuration values."""


@dataclass(frozen=True)
class FeatureConfig:
    gradient_operator: str = "central_difference"
    gradient_window: int = 9
    gaussian_sigma: float = 1.5
    angle_bins: int = 24
    strength_thresholds: tuple[float, ...] = (2.0e-4, 2.0e-3)
    coherence_thresholds: tuple[float, ...] = (0.25, 0.5)
    flat_epsilon: float = 1.0e-12
    tensor_snap_rel: float = 1.0e-12

    @property
    def strength_bins(self) -> int:
        return len(self.strength_thresholds) + 1

    @property
    def coherence_bins(self) -> int:
        return len(self.coherence_thresholds) + 1

    @property
    def hash_count(self) -> int:
        return self.angle_bins * self.strength_bins * self.coherence_bins

    def validate(self) -> None:
        if self.gradient_operator != "central_difference":
            raise ConfigError("only gradient_operator='central_difference' is supported in Phase 0")
        if self.gradient_window < 1 or self.gradient_window % 2 == 0:
            raise ConfigError("gradient_window must be a positive odd integer")
        if self.gaussian_sigma <= 0:
            raise ConfigError("gaussian_sigma must be > 0")
        if self.angle_bins < 1:
            raise ConfigError("angle_bins must be >= 1")
        for name in ("strength_thresholds", "coherence_thresholds"):
            t = list(getattr(self, name))
            if any(b <= a for a, b in zip(t, t[1:])):
                raise ConfigError(f"{name} must be strictly increasing")
            if t and t[0] < 0:
                raise ConfigError(f"{name} must be nonnegative")
        if any(not 0 < c < 1 for c in self.coherence_thresholds):
            raise ConfigError("coherence_thresholds must lie in (0, 1)")


@dataclass(frozen=True)
class DegradationConfig:
    method: str = "bicubic"  # bicubic | bilinear | area
    antialias: bool = True
    prefilter_sigma: float = 0.0

    def validate(self) -> None:
        # explicit_pair / rendered_pair: LR images are user-supplied; no synthetic generation occurs
        if self.method not in ("bicubic", "bilinear", "area", "explicit_pair", "rendered_pair"):
            raise ConfigError(f"unknown degradation method {self.method!r}")
        if self.prefilter_sigma < 0:
            raise ConfigError("prefilter_sigma must be >= 0")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    batch_size: int = 20000
    max_images: int = 0
    max_pixels_per_image: int = 0
    max_samples: int = 0
    checkpoint_every: int = 10
    val_fraction: float = 0.1
    test_fraction: float = 0.1

    def validate(self) -> None:
        if self.batch_size < 1:
            raise ConfigError("batch_size must be >= 1")
        for n in ("max_images", "max_pixels_per_image", "max_samples"):
            if getattr(self, n) < 0:
                raise ConfigError(f"{n} must be >= 0 (0 = unlimited)")
        if not (0 <= self.val_fraction and 0 <= self.test_fraction
                and self.val_fraction + self.test_fraction < 1):
            raise ConfigError("val_fraction + test_fraction must be in [0, 1)")


@dataclass(frozen=True)
class SolverConfig:
    mode: str = "reference"  # reference | tikhonov | dc
    alpha: float = 0.0
    alpha_relative: bool = True
    min_samples: int = 1000
    rank_rtol: float = 1.0e-12

    def validate(self) -> None:
        if self.mode not in ("reference", "tikhonov", "dc"):
            raise ConfigError(f"unknown solver mode {self.mode!r}")
        if self.alpha < 0:
            raise ConfigError("alpha must be >= 0")
        if self.mode == "tikhonov" and self.alpha <= 0:
            raise ConfigError("tikhonov mode requires alpha > 0")
        if self.mode == "reference" and self.alpha != 0:
            raise ConfigError("reference mode is unregularized; use mode='tikhonov'")


@dataclass(frozen=True)
class BlendConfig:
    census_threshold: float = 0.0
    lcc_saturation: int = 3
    hamming_max: int = 4

    def validate(self) -> None:
        if self.census_threshold < 0:
            raise ConfigError("census_threshold must be >= 0")
        if not 1 <= self.lcc_saturation <= 4:
            raise ConfigError("lcc_saturation must be in 1..4")
        if not 1 <= self.hamming_max <= 8:
            raise ConfigError("hamming_max must be in 1..8")


@dataclass(frozen=True)
class BackProjectionConfig:
    iterations: int = 0
    beta: float = 1.0

    def validate(self) -> None:
        if self.iterations < 0:
            raise ConfigError("iterations must be >= 0")


@dataclass(frozen=True)
class RaisrConfig:
    scale: int = 2
    filter_domain: str = "hr"
    filter_size: int = 11
    interpolation: str = "bilinear"
    chroma_interpolation: str = "bilinear"
    color_space: str = "ycbcr_bt601_full"
    boundary: str = "clamp"
    features: FeatureConfig = field(default_factory=FeatureConfig)
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    back_projection: BackProjectionConfig = field(default_factory=BackProjectionConfig)

    # ---- derived -------------------------------------------------------
    @property
    def radius(self) -> int:
        return self.filter_size // 2

    @property
    def pixel_types(self) -> int:
        return self.scale * self.scale

    @property
    def filter_count(self) -> int:
        return self.features.hash_count * self.pixel_types

    @property
    def margin(self) -> int:
        """Border width excluded from training (features and filter support)."""
        return required_margin(self)

    def validate(self) -> "RaisrConfig":
        if self.scale != 2:
            raise ConfigError("Phase 0 supports scale = 2 only")
        if self.filter_domain != "hr":
            raise ConfigError("Phase 0 supports filter_domain = 'hr' only")
        if self.filter_size < 1 or self.filter_size % 2 == 0:
            raise ConfigError("filter_size must be a positive odd integer")
        if self.interpolation not in ("bilinear", "bicubic"):
            raise ConfigError(f"unknown interpolation {self.interpolation!r}")
        if self.chroma_interpolation not in ("bilinear", "bicubic"):
            raise ConfigError(f"unknown chroma_interpolation {self.chroma_interpolation!r}")
        if self.color_space != "ycbcr_bt601_full":
            raise ConfigError("only color_space = 'ycbcr_bt601_full' is supported")
        if self.boundary != "clamp":
            raise ConfigError("only boundary = 'clamp' is supported")
        for sub in (self.features, self.degradation, self.train, self.solver,
                    self.blend, self.back_projection):
            sub.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(dataclasses.asdict(self)))

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


def required_margin(cfg: RaisrConfig) -> int:
    """Margin so that centered-difference gradients, the Gaussian window and the
    filter support all lie inside the image: max(filter radius, 1 + window//2)."""
    return max(cfg.radius, 1 + cfg.features.gradient_window // 2)


def _build(cls, data: dict[str, Any], path: str = ""):
    names = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(names)
    if unknown:
        raise ConfigError(f"unknown config key(s) in [{path or 'root'}]: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        f = names[name]
        if f.default_factory is not dataclasses.MISSING and dataclasses.is_dataclass(f.default_factory):
            if not isinstance(value, dict):
                raise ConfigError(f"[{name}] must be a table")
            kwargs[name] = _build(f.default_factory, value, name)
        else:
            default = f.default
            if isinstance(default, tuple):
                if not isinstance(value, (list, tuple)):
                    raise ConfigError(f"{name} must be an array")
                value = tuple(float(v) for v in value)
            elif isinstance(default, bool):
                if not isinstance(value, bool):
                    raise ConfigError(f"{name} must be a boolean")
            elif isinstance(default, int):
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ConfigError(f"{name} must be an integer")
            elif isinstance(default, float):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ConfigError(f"{name} must be a number")
                value = float(value)
            elif isinstance(default, str) and not isinstance(value, str):
                raise ConfigError(f"{name} must be a string")
            kwargs[name] = value
    return cls(**kwargs)


def config_from_dict(data: dict[str, Any]) -> RaisrConfig:
    return _build(RaisrConfig, data).validate()


def load_config(path: str | Path) -> RaisrConfig:
    path = Path(path)
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from None
    return config_from_dict(data)
