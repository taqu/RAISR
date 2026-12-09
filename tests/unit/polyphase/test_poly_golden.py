import json
import sys
from pathlib import Path

import numpy as np
import pytest

from raisr.color import rgb_to_ycbcr
from raisr.config import FeatureConfig
from raisr.polyphase import inference as I
from raisr.polyphase.config import polyphase_config_from_dict
from raisr.polyphase.coordinates import interleave_phases
from raisr.polyphase.features import lr_hash_map
from raisr.polyphase.model import PolyphaseModel, build_metadata
from reference import polyphase_scalar as PS

ROOT = Path(__file__).resolve().parents[3]
GD = ROOT / "tests" / "fixtures" / "polyphase_golden"


@pytest.fixture(scope="module")
def golden():
    meta = json.loads((GD / "metadata.json").read_text())
    g = {k: np.load(GD / f"{k}.npy") for k in meta["arrays"]}
    cfg = polyphase_config_from_dict(meta["config"])
    return meta, g, cfg


def test_fixture_shapes_dtypes_and_files(golden):
    meta, g, cfg = golden
    for k, spec in meta["arrays"].items():
        assert list(g[k].shape) == spec["shape"] and g[k].dtype.str == spec["dtype"]
        assert g[k].dtype.byteorder in ("<", "=", "|")
    assert g["weights_fp64"].shape == (216, 25, 4) and g["output_phases"].shape == (9, 11, 4)
    np.testing.assert_array_equal(g["weights_fp32"], g["weights_fp64"].astype(np.float32))   # coefficient order exact
    assert (GD / "boundary_cases").is_dir() and len(meta["boundary_cases"]) >= 8


def test_phase_tensor_to_image_mapping(golden):
    _, g, _ = golden
    hr = g["output_hr_luma"]
    ph = g["output_phases"]
    for y in range(ph.shape[0]):
        for x in range(ph.shape[1]):
            for p in range(4):
                assert hr[2 * y + (p >> 1), 2 * x + (p & 1)] == ph[y, x, p]
    np.testing.assert_array_equal(interleave_phases(ph), hr)


@pytest.mark.parametrize("backend", ["vectorized", "scalar"])
def test_pipeline_matches_golden(golden, backend):
    meta, g, cfg = golden
    model = PolyphaseModel(g["weights_fp64"], build_metadata(cfg, "direct_training", "golden", 0))
    rgb, res = I.upscale_rgb(g["input_lr_rgb"], model, I.PolyphaseOptions(backend=backend, save_intermediates=True))
    np.testing.assert_array_equal(res.hash_map, g["hash"])                                  # exact
    np.testing.assert_allclose(res.intermediates["output_phases"], g["output_phases"], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(res.raw_luma, g["output_hr_luma"], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(rgb, g["output_hr_rgb"], atol=1e-5, rtol=1e-5)
    if backend == "vectorized":
        np.testing.assert_allclose(res.intermediates["gx"], g["gradient_x"], atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(res.intermediates["gy"], g["gradient_y"], atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(res.intermediates["strength"], g["strength"], atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(res.intermediates["coherence"], g["coherence"], atol=1e-10, rtol=1e-8)
        np.testing.assert_array_equal(res.intermediates["angle_bin"], g["angle_bin"])
        np.testing.assert_array_equal(res.intermediates["strength_bin"], g["strength_bin"])
        np.testing.assert_array_equal(res.intermediates["coherence_bin"], g["coherence_bin"])


def test_fp32_runtime_weights(golden):
    meta, g, cfg = golden
    m32 = PolyphaseModel(g["weights_fp32"].astype(np.float64), build_metadata(cfg, "direct_training", "g", 0))
    rgb, _ = I.upscale_rgb(g["input_lr_rgb"], m32)
    np.testing.assert_allclose(rgb, g["output_hr_rgb"], atol=1e-5, rtol=1e-5)


def test_selected_patches_and_boundary_pixels(golden):
    _, g, cfg = golden
    y = g["input_lr_luma"]
    for (cy, cx), patch in zip(g["selected_patch_coords"], g["selected_patches"]):
        np.testing.assert_array_equal(patch, PS.extract_patch_scalar(y, int(cy), int(cx), 5))
    assert any(tuple(c) == (0, 0) for c in g["selected_patch_coords"])           # corner (clamped) patch included


def test_boundary_cases_and_sensitive_hashes(golden):
    meta, g, cfg = golden
    model = PolyphaseModel(g["weights_fp64"], build_metadata(cfg, "direct_training", "golden", 0))
    for name, info in meta["boundary_cases"].items():
        d = GD / "boundary_cases" / name
        img = np.load(d / "input_lr_luma.npy")
        res = I.upscale_luma(img, model)
        np.testing.assert_allclose(res.intermediates.get("output_phases", np.load(d / "output_phases.npy")),
                                   np.load(d / "output_phases.npy"), atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(res.raw_luma, interleave_phases(np.load(d / "output_phases.npy")), atol=1e-10, rtol=1e-8)
        if not info["boundary_sensitive"]:
            np.testing.assert_array_equal(res.hash_map, np.load(d / "hash.npy"))       # unambiguous -> exact
        else:
            assert info["note"]                                                         # recorded explicitly
    lo = np.load(GD / "boundary_cases" / "threshold_strength_below" / "hash.npy")[5, 5]
    hi = np.load(GD / "boundary_cases" / "threshold_strength_above" / "hash.npy")[5, 5]
    assert hi - lo == cfg.features.coherence_bins                                       # one strength bin apart
    assert meta["boundary_cases"]["constant"]["center_hash"] == 0


def test_golden_generator_refuses_silent_overwrite():
    sys.path.insert(0, str(ROOT / "tools"))
    import make_polyphase_golden as G
    assert G.main(["--output", str(GD)]) == 2
