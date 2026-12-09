import dataclasses
from pathlib import Path

import numpy as np
import pytest

from raisr.polyphase.config import load_polyphase_config
from raisr.polyphase.filter_conversion import bilinear_phase_filters
from raisr.polyphase.model import PolyphaseModel, build_metadata

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def v3_cfg():
    return load_polyphase_config(ROOT / "configs" / "polyphase_smoke_test.toml")


@pytest.fixture(scope="session")
def v2_cfg(v3_cfg):
    f = dataclasses.replace(v3_cfg.features, domain="hr", gradient_window=5, gaussian_sigma=1.0)
    return dataclasses.replace(v3_cfg, features=f).validate()


def random_model(cfg, rng, noise=0.05, method="direct_training"):
    """Bilinear phase filters + noise: nontrivial phase-specific filters per hash."""
    base = bilinear_phase_filters(cfg.filter_size)
    w = base[None] + noise * rng.standard_normal((cfg.hash_count, cfg.taps, 4))
    return PolyphaseModel(w, build_metadata(cfg, method, "test-fp", 0))


@pytest.fixture
def make_model(rng):
    return lambda cfg, **kw: random_model(cfg, rng, **kw)
