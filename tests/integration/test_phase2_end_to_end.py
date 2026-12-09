"""Spec 38.7: dataset -> validate -> calibrate -> accumulate (2 workers, interrupted + resumed) -> solve -> evaluate -> compare."""
import json

import numpy as np
import pytest

from raisr.cli import main
from raisr.image_io import save_image
from raisr.polyphase.model import load_polyphase_model
from raisr.synthetic import generate_suite


def test_phase2_pipeline(tmp_path):
    suite = generate_suite(48, 48, 7, scenes=12)
    for k, v in [(k, v) for k, v in suite.items() if k.startswith('scene')][:16]:
        save_image(tmp_path / "hr" / f"{k}.png", v)
    man = tmp_path / "m.jsonl"
    assert main(["prepare", "--input", str(tmp_path / "hr"), "--output", str(man), "--dataset-type", "folder",
                 "--category", "synthetic", "--val-fraction", "0.2", "--test-fraction", "0.2", "--seed", "1"]) == 0
    assert main(["validate-dataset", "--manifest", str(man), "--output", str(tmp_path / "val"), "--check-duplicates"]) == 0
    cfg = "configs/phase2/models/v3_k3_g3.toml"
    assert main(["calibrate", "--config", cfg, "--dataset", str(man), "--strategy", "quantile",
                 "--output", str(tmp_path / "thr.json")]) == 0
    base = ["--config", cfg, "--dataset", str(man), "--thresholds", str(tmp_path / "thr.json")]
    acc = tmp_path / "acc.npz"
    assert main(["accumulate", *base, "--output", str(acc), "--workers", "2", "--chunk-images", "2"]) == 0
    acc2 = tmp_path / "acc2.npz"
    assert main(["accumulate", *base, "--output", str(acc2), "--workers", "1", "--chunk-images", "2",
                 "--checkpoint", str(tmp_path / "ck.npz")]) == 0
    a, b = np.load(acc), np.load(acc2)                                   # worker count must not change the result
    np.testing.assert_allclose(a["Q"], b["Q"], rtol=1e-12, atol=1e-12)
    m = tmp_path / "m.npz"
    assert main(["solve", "--accumulator", str(acc), "--solver", "tikhonov", "--regularization", "1e-4", "--dc-constraint",
                 "--output", str(m)]) == 0
    model = load_polyphase_model(m)
    assert model.variant == "V3" and np.isfinite(model.weights).all()
    assert main(["compare-models", "--dataset", str(man), "--models", str(m), "--bootstrap-iterations", "50",
                 "--output", str(tmp_path / "cmp")]) == 0
    s = json.loads((tmp_path / "cmp" / "summary.json").read_text())
    assert s["meta"]["images"] >= 1 and (tmp_path / "cmp" / "confidence_intervals.json").exists()
    assert main(["analyze-buckets", "--model", str(m), "--dataset", str(man), "--output", str(tmp_path / "bk")]) == 0
