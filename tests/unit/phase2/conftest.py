import numpy as np
import pytest

from raisr.datasets.build import build_manifest
from raisr.image_io import save_image
from raisr.synthetic import generate_suite


@pytest.fixture(scope="session")
def tiny_set(tmp_path_factory):
    """12 deterministic 40x40 synthetic HR images + a v2 manifest (train/val/test split group-aware)."""
    d = tmp_path_factory.mktemp("tiny")
    suite = generate_suite(40, 40, 5, scenes=8)
    names = [k for k in suite if k.startswith("scene")][:8] + ["edge_30", "texture", "checker_8", "line_h"]
    for k in names:
        save_image(d / "hr" / f"{k}.png", suite[k])
    m = build_manifest("folder", d / "hr", d / "manifest.jsonl", name="tiny", category="synthetic",
                       val_fraction=0.2, test_fraction=0.2, seed=3)
    return d, m
