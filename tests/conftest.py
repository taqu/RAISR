from pathlib import Path

import numpy as np
import pytest

from raisr.config import RaisrConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def smoke_cfg() -> RaisrConfig:
    return load_config(ROOT / "configs" / "smoke_test.toml")


@pytest.fixture(scope="session")
def canon_cfg() -> RaisrConfig:
    return load_config(ROOT / "configs" / "original_x2.toml")


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
