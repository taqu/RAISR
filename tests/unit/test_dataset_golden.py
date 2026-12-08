import json
import sys
from pathlib import Path

import numpy as np
import pytest

from raisr.config import DegradationConfig, config_from_dict
from raisr.dataset import DatasetError, assign_splits, prepare_dataset
from raisr.degradation import crop_to_multiple, downsample, make_lr
from raisr.image_io import ImageError, load_image, save_image
from raisr.synthetic import generate_suite

ROOT = Path(__file__).resolve().parents[2]


def test_downsample_shapes_and_methods(rng):
    hr = rng.random((13, 18, 3))
    for m in ("bicubic", "bilinear", "area"):
        for aa in (True, False):
            lr = downsample(hr, 2, DegradationConfig(method=m, antialias=aa))
            assert lr.shape == (6, 9, 3)
    assert crop_to_multiple(hr, 2).shape == (12, 18, 3)
    np.testing.assert_allclose(downsample(np.full((8, 8), 0.4), 2, DegradationConfig()), 0.4, atol=1e-6)
    area = downsample(hr, 2, DegradationConfig(method="area"))
    np.testing.assert_allclose(area[0, 0], hr[:2, :2].mean(axis=(0, 1)))
    assert downsample(hr, 2, DegradationConfig(prefilter_sigma=1.0)).shape == (6, 9, 3)
    assert make_lr(hr, 2, DegradationConfig()).dtype == np.float32


def test_image_io_roundtrip_and_errors(tmp_path, rng):
    a = rng.random((5, 6, 3)).astype(np.float32)
    save_image(tmp_path / "a.png", a)
    b = load_image(tmp_path / "a.png")
    assert b.dtype == np.float32 and b.shape == a.shape and np.abs(a - b).max() <= 0.5 / 255 + 1e-6
    from PIL import Image
    Image.fromarray(np.full((4, 4), 128, np.uint8)).save(tmp_path / "g.png")
    assert load_image(tmp_path / "g.png").shape == (4, 4, 3)
    Image.fromarray(np.full((4, 4, 4), 200, np.uint8), "RGBA").save(tmp_path / "rgba.png")
    assert load_image(tmp_path / "rgba.png").shape == (4, 4, 3)
    for ext in ("bmp", "tiff", "jpg"):
        Image.fromarray((a * 255).astype(np.uint8)).save(tmp_path / f"x.{ext}")
        assert load_image(tmp_path / f"x.{ext}").shape == a.shape
    with pytest.raises(ImageError):
        load_image(tmp_path / "missing.png")


def test_split_is_image_level_deterministic():
    ids = [f"i{k}" for k in range(20)]
    a = assign_splits(ids, "auto", 0.2, 0.2, 5)
    assert a == assign_splits(list(reversed(ids)), "auto", 0.2, 0.2, 5)
    assert sorted(set(a.values())) == ["test", "train", "val"]
    assert sum(v == "test" for v in a.values()) == 4
    assert assign_splits(ids, "val", 0, 0, 1) == {i: "val" for i in ids}
    with pytest.raises(DatasetError):
        assign_splits(ids, "bogus", 0, 0, 1)


def test_prepare_synthetic_and_paired(tmp_path, smoke_cfg, rng):
    hr_dir, lr_dir = tmp_path / "hr", tmp_path / "lr"
    for name, (h, w) in {"a": (20, 22), "b": (21, 23)}.items():
        save_image(hr_dir / f"{name}.png", rng.random((h, w, 3)))
    m = prepare_dataset(hr_dir, tmp_path / "out", smoke_cfg, split="auto")
    e = {x["id"]: x for x in m["entries"]}
    assert e["a"]["lr_size"] == [11, 10] and e["b"]["lr_size"] == [11, 10]  # odd HR cropped
    assert len(e["a"]["checksum"]) == 64 and "degradation" in e["a"]
    assert m["fingerprint"] == prepare_dataset(hr_dir, tmp_path / "out2", smoke_cfg, split="auto")["fingerprint"]
    # paired mode: validated
    save_image(lr_dir / "a.png", rng.random((10, 11, 3)))
    save_image(lr_dir / "b.png", rng.random((10, 11, 3)))
    with pytest.raises(DatasetError, match="inconsistent pair"):
        prepare_dataset(hr_dir, tmp_path / "p", smoke_cfg, lr_dir=lr_dir)  # b: HR 21x23 != 2*LR
    save_image(hr_dir / "b.png", rng.random((20, 22, 3)))
    assert prepare_dataset(hr_dir, tmp_path / "p", smoke_cfg, lr_dir=lr_dir)["entries"][0]["degradation"]["mode"] == "paired"
    with pytest.raises(ImageError):
        prepare_dataset(tmp_path / "nonexistent", tmp_path / "q", smoke_cfg)
    (tmp_path / "empty").mkdir()
    with pytest.raises(DatasetError):
        prepare_dataset(tmp_path / "empty", tmp_path / "q", smoke_cfg)


def test_synthetic_suite_deterministic_and_complete():
    a = generate_suite(32, 32, 1, scenes=2)
    b = generate_suite(32, 32, 1, scenes=2)
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
        assert a[k].shape == (32, 32, 3) and a[k].dtype == np.float32 and 0 <= a[k].min() and a[k].max() <= 1
    for need in ("const_black", "const_gray", "const_white", "gradient_h", "gradient_v", "step_h", "step_v",
                 "line_h_subpixel", "checker_2", "siemens_star", "zone_plate", "impulse", "texture", "noise",
                 "color_boundaries", "edge_45"):
        assert need in a
    assert 0 < a["edge_45"][16, 16, 0] < 1 or a["edge_45"][16, 16, 0] in (0.1, 0.9)
    assert len(generate_suite(74, 62, 1, 1)["noise"]) == 74


def test_golden_matches_current_implementations():
    """Golden data was produced by the scalar reference; the vectorized pipeline must reproduce it."""
    sys.path.insert(0, str(ROOT / "tools"))
    import make_golden as G
    from raisr.config import config_from_dict
    from raisr.inference import InferenceOptions, upscale_rgb
    from raisr.model import RaisrModel, build_metadata

    gdir = ROOT / "tests" / "fixtures" / "golden"
    meta = json.loads((gdir / "metadata.json").read_text())
    cfg = config_from_dict(meta["config"])
    g = {k: np.load(gdir / f"{k}.npy") for k in meta["arrays"]}
    for k, spec in meta["arrays"].items():
        assert list(g[k].shape) == spec["shape"] and g[k].dtype.str == spec["dtype"]
    model = RaisrModel(g["weights"], build_metadata(cfg, "golden", 0))
    for backend in ("vectorized", "scalar"):
        rgb, res = upscale_rgb(g["input_lr"], model, InferenceOptions(backend=backend, blend="hamming",
                                                                       save_intermediates=True))
        np.testing.assert_allclose(res.init, g["initial_hr"], atol=1e-10, rtol=1e-8)
        np.testing.assert_array_equal(res.filter_ids, g["filter_id"])
        np.testing.assert_allclose(res.raw, g["filtered_luma"], atol=1e-10, rtol=1e-8)
        np.testing.assert_allclose(res.weight, g["census_weights"], atol=0, rtol=0)
        np.testing.assert_allclose(rgb, g["output_rgb"], atol=1e-5, rtol=1e-5)
        if backend == "vectorized":
            i = res.intermediates
            np.testing.assert_array_equal(i["hash_id"], g["feature_hash"])
            np.testing.assert_array_equal(i["pixel_type"], g["pixel_type"])
            np.testing.assert_allclose(i["gradient_x"], g["gradient_x"], atol=1e-10, rtol=1e-8)
            np.testing.assert_allclose(i["gradient_y"], g["gradient_y"], atol=1e-10, rtol=1e-8)
            np.testing.assert_allclose(i["strength"], g["strength"], atol=1e-10, rtol=1e-8)
            np.testing.assert_allclose(i["coherence"], g["coherence"], atol=1e-10, rtol=1e-8)
    # fixtures are never regenerated by tests: the generator refuses without --force
    assert G.main(["--output", str(gdir)]) == 2
    assert meta["byte_order"].startswith("little")
