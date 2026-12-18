"""Tests for tools/dataset/config.py"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest


def _write_yaml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "test.yaml"
    p.write_text(textwrap.dedent(content), encoding="utf-8")
    return p


MINIMAL_YAML = """
dataset:
  name: test-dataset
  version: v1
  seed: 42
  target_samples: 30
storage:
  max_bytes: 1000000000
  working_reserve_bytes: 100000000
sources:
  gameir:
    enabled: true
    repository: LLLebin/GameIR
    ratio: 0.40
    subset: GameIR-SR
    prefer_mini: true
    preserve_official_splits: true
  openimages:
    enabled: true
    version: v7
    ratio: 0.30
    preserve_official_splits: true
  pd12m:
    enabled: true
    repository: Spawning/PD12M
    ratio: 0.30
sampling:
  method: deterministic_random
  group_aware: true
splits:
  training: 0.80
  validation: 0.10
  test: 0.10
images:
  minimum_short_edge: 720
  preserve_original_resolution: true
  allow_animated: false
downloads:
  workers: 2
  per_host_concurrency: 1
  retries: 3
  connection_timeout_s: 30.0
  read_timeout_s: 60.0
  retry_backoff_s: 2.0
  max_file_bytes: 52428800
degradation:
  scale: 2
  primary_track: matched_training
  retain_native_gameir_pairs: true
  generate_training_pairs_on_demand: true
training:
  preserve_existing_thresholds: true
  preserve_existing_solver: true
  persist_training_patches: false
"""


def test_load_minimal(tmp_path: Path) -> None:
    from tools.dataset.config import load_config
    p = _write_yaml(tmp_path, MINIMAL_YAML)
    cfg = load_config(p)
    assert cfg.dataset.name == "test-dataset"
    assert cfg.dataset.seed == 42
    assert cfg.dataset.target_samples == 30
    assert cfg.storage.max_bytes == 1_000_000_000
    assert cfg.sources.gameir.enabled is True
    assert cfg.sources.gameir.ratio == pytest.approx(0.40)
    assert cfg.sources.openimages.ratio == pytest.approx(0.30)
    assert cfg.sources.pd12m.ratio == pytest.approx(0.30)
    assert cfg.sampling.method == "deterministic_random"
    assert cfg.splits.training == pytest.approx(0.80)
    assert cfg.splits.validation == pytest.approx(0.10)
    assert cfg.splits.test == pytest.approx(0.10)
    assert cfg.images.minimum_short_edge == 720
    assert cfg.images.allow_animated is False
    assert cfg.downloads.workers == 2
    assert cfg.downloads.retries == 3
    assert cfg.degradation.scale == 2
    assert cfg.degradation.retain_native_gameir_pairs is True
    assert cfg.training.persist_training_patches is False


def test_smoke_yaml_loads(tmp_path: Path) -> None:
    from tools.dataset.config import load_config
    smoke = Path("configs/dataset/smoke.yaml")
    if not smoke.exists():
        pytest.skip("smoke.yaml not found")
    cfg = load_config(smoke)
    assert cfg.dataset.target_samples == 30


def test_pilot_yaml_loads() -> None:
    from tools.dataset.config import load_config
    p = Path("configs/dataset/pilot.yaml")
    if not p.exists():
        pytest.skip("pilot.yaml not found")
    cfg = load_config(p)
    assert cfg.dataset.target_samples == 1000


def test_standard_yaml_loads() -> None:
    from tools.dataset.config import load_config
    p = Path("configs/dataset/standard.yaml")
    if not p.exists():
        pytest.skip("standard.yaml not found")
    cfg = load_config(p)
    assert cfg.dataset.target_samples == 10000


def test_missing_file_raises(tmp_path: Path) -> None:
    from tools.dataset.config import ConfigError, load_config
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nonexistent.yaml")


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    from tools.dataset.config import ConfigError, load_config
    p = tmp_path / "bad.yaml"
    p.write_text("{\n  broken: yaml: :\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(p)


def test_split_fractions_must_sum_to_one(tmp_path: Path) -> None:
    from tools.dataset.config import ConfigError, load_config
    bad = MINIMAL_YAML.replace("validation: 0.10", "validation: 0.20")
    p = _write_yaml(tmp_path, bad)
    with pytest.raises(ConfigError, match="sum"):
        load_config(p)


def test_missing_dataset_name_raises(tmp_path: Path) -> None:
    from tools.dataset.config import ConfigError, load_config
    bad = MINIMAL_YAML.replace("  name: test-dataset\n", "")
    p = _write_yaml(tmp_path, bad)
    with pytest.raises(ConfigError, match="name"):
        load_config(p)
