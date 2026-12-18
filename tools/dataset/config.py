"""Load and validate YAML dataset pipeline configuration (Phase 9.5)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError as e:
    raise ImportError("pyyaml is required: pip install pyyaml") from e


class ConfigError(ValueError):
    pass


@dataclass
class DatasetConfig:
    name: str
    version: str
    seed: int
    target_samples: int


@dataclass
class StorageConfig:
    max_bytes: int
    working_reserve_bytes: int


@dataclass
class GameIRSourceConfig:
    enabled: bool
    repository: str
    ratio: float
    subset: str
    prefer_mini: bool
    preserve_official_splits: bool


@dataclass
class OpenImagesSourceConfig:
    enabled: bool
    version: str
    ratio: float
    preserve_official_splits: bool
    allow_fallback_url: bool  # fall back to OriginalURL if S3 object absent (opt-in)


@dataclass
class PD12MSourceConfig:
    enabled: bool
    repository: str
    ratio: float


@dataclass
class SourceConfig:
    gameir: GameIRSourceConfig
    openimages: OpenImagesSourceConfig
    pd12m: PD12MSourceConfig


@dataclass
class SamplingConfig:
    method: str
    group_aware: bool


@dataclass
class SplitConfig:
    training: float
    validation: float
    test: float


@dataclass
class ImageConfig:
    minimum_short_edge: int
    preserve_original_resolution: bool
    allow_animated: bool


@dataclass
class DownloadConfig:
    workers: int
    per_host_concurrency: int
    retries: int
    connection_timeout_s: float
    read_timeout_s: float
    retry_backoff_s: float
    max_file_bytes: int
    jitter_factor: float          # random jitter as fraction of backoff delay
    source_failure_threshold: int  # consecutive failures before marking source unavailable
    max_attempts_multiplier: float # attempt ceiling = quota * multiplier


@dataclass
class DegradationConfig:
    scale: int
    primary_track: str
    retain_native_gameir_pairs: bool
    generate_training_pairs_on_demand: bool


@dataclass
class TrainingConfig:
    preserve_existing_thresholds: bool
    preserve_existing_solver: bool
    persist_training_patches: bool


@dataclass
class Config:
    dataset: DatasetConfig
    storage: StorageConfig
    sources: SourceConfig
    sampling: SamplingConfig
    splits: SplitConfig
    images: ImageConfig
    downloads: DownloadConfig
    degradation: DegradationConfig
    training: TrainingConfig


def _require(d: dict, key: str, section: str) -> Any:
    if key not in d:
        raise ConfigError(f"[{section}] missing required key: {key!r}")
    return d[key]


def _load_dataset_config(d: dict) -> DatasetConfig:
    s = "dataset"
    return DatasetConfig(
        name=_require(d, "name", s),
        version=_require(d, "version", s),
        seed=int(_require(d, "seed", s)),
        target_samples=int(_require(d, "target_samples", s)),
    )


def _load_storage_config(d: dict) -> StorageConfig:
    s = "storage"
    return StorageConfig(
        max_bytes=int(_require(d, "max_bytes", s)),
        working_reserve_bytes=int(_require(d, "working_reserve_bytes", s)),
    )


def _load_source_config(d: dict) -> SourceConfig:
    gi = d.get("gameir", {})
    oi = d.get("openimages", {})
    pd = d.get("pd12m", {})
    return SourceConfig(
        gameir=GameIRSourceConfig(
            enabled=bool(gi.get("enabled", True)),
            repository=gi.get("repository", "LLLebin/GameIR"),
            ratio=float(gi.get("ratio", 0.40)),
            subset=gi.get("subset", "GameIR-SR"),
            prefer_mini=bool(gi.get("prefer_mini", True)),
            preserve_official_splits=bool(gi.get("preserve_official_splits", True)),
        ),
        openimages=OpenImagesSourceConfig(
            enabled=bool(oi.get("enabled", True)),
            version=oi.get("version", "v7"),
            ratio=float(oi.get("ratio", 0.30)),
            preserve_official_splits=bool(oi.get("preserve_official_splits", True)),
            allow_fallback_url=bool(oi.get("allow_fallback_url", False)),
        ),
        pd12m=PD12MSourceConfig(
            enabled=bool(pd.get("enabled", True)),
            repository=pd.get("repository", "Spawning/PD12M"),
            ratio=float(pd.get("ratio", 0.30)),
        ),
    )


def _load_sampling_config(d: dict) -> SamplingConfig:
    return SamplingConfig(
        method=d.get("method", "deterministic_random"),
        group_aware=bool(d.get("group_aware", True)),
    )


def _load_split_config(d: dict) -> SplitConfig:
    s = "splits"
    training = float(d.get("training", 0.80))
    validation = float(d.get("validation", 0.10))
    test = float(d.get("test", 0.10))
    total = training + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ConfigError(f"[{s}] training + validation + test must sum to 1.0, got {total}")
    return SplitConfig(training=training, validation=validation, test=test)


def _load_image_config(d: dict) -> ImageConfig:
    return ImageConfig(
        minimum_short_edge=int(d.get("minimum_short_edge", 720)),
        preserve_original_resolution=bool(d.get("preserve_original_resolution", True)),
        allow_animated=bool(d.get("allow_animated", False)),
    )


def _load_download_config(d: dict) -> DownloadConfig:
    return DownloadConfig(
        workers=int(d.get("workers", 4)),
        per_host_concurrency=int(d.get("per_host_concurrency", 2)),
        retries=int(d.get("retries", 3)),
        connection_timeout_s=float(d.get("connection_timeout_s", 30.0)),
        read_timeout_s=float(d.get("read_timeout_s", 60.0)),
        retry_backoff_s=float(d.get("retry_backoff_s", 2.0)),
        max_file_bytes=int(d.get("max_file_bytes", 52428800)),
        jitter_factor=float(d.get("jitter_factor", 0.25)),
        source_failure_threshold=int(d.get("source_failure_threshold", 20)),
        max_attempts_multiplier=float(d.get("max_attempts_multiplier", 5.0)),
    )


def _load_degradation_config(d: dict) -> DegradationConfig:
    return DegradationConfig(
        scale=int(d.get("scale", 2)),
        primary_track=d.get("primary_track", "matched_training"),
        retain_native_gameir_pairs=bool(d.get("retain_native_gameir_pairs", True)),
        generate_training_pairs_on_demand=bool(d.get("generate_training_pairs_on_demand", True)),
    )


def _load_training_config(d: dict) -> TrainingConfig:
    return TrainingConfig(
        preserve_existing_thresholds=bool(d.get("preserve_existing_thresholds", True)),
        preserve_existing_solver=bool(d.get("preserve_existing_solver", True)),
        persist_training_patches=bool(d.get("persist_training_patches", False)),
    )


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML dataset pipeline config. Returns a Config instance."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"YAML parse error in {path}: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"Config must be a YAML mapping, got {type(raw).__name__}")

    def section(key: str) -> dict:
        v = raw.get(key, {})
        if not isinstance(v, dict):
            raise ConfigError(f"Config section [{key}] must be a mapping")
        return v

    return Config(
        dataset=_load_dataset_config(section("dataset")),
        storage=_load_storage_config(section("storage")),
        sources=_load_source_config(section("sources")),
        sampling=_load_sampling_config(section("sampling")),
        splits=_load_split_config(section("splits")),
        images=_load_image_config(section("images")),
        downloads=_load_download_config(section("downloads")),
        degradation=_load_degradation_config(section("degradation")),
        training=_load_training_config(section("training")),
    )
