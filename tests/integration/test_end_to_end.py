import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from raisr.accumulator import NormalEquationAccumulator
from raisr.cli import main
from raisr.config import load_config
from raisr.dataset import prepare_dataset
from raisr.image_io import load_image, save_image
from raisr.inference import InferenceOptions, upscale_rgb
from raisr.model import load_model
from raisr.synthetic import generate_suite
from raisr.trainer import train

ROOT = Path(__file__).resolve().parents[2]


def _write_images(d: Path, n=14, size=32, seed=3):
    suite = generate_suite(size, size, seed, scenes=n)
    names = [k for k in suite if k.startswith("scene")] + ["edge_45", "texture", "siemens_star", "checker_8"]
    for k in names:
        save_image(d / f"{k}.png", suite[k])


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("e2e")


def test_smoke_pipeline(workdir, smoke_cfg, capsys):
    cfgp = str(ROOT / "configs" / "smoke_test.toml")
    hr = workdir / "hr"
    _write_images(hr)
    ds, mp = workdir / "prepared", workdir / "model.npz"
    assert main(["prepare", "--input", str(hr), "--output", str(ds), "--config", cfgp, "--split", "auto"]) == 0
    manifest = json.loads((ds / "manifest.json").read_text())
    splits = {e["split"] for e in manifest["entries"]}
    assert splits == {"train", "val", "test"}
    assert main(["train", "--dataset", str(ds), "--config", cfgp, "--output", str(mp),
                 "--checkpoint", str(workdir / "ck.npz")]) == 0
    model = load_model(mp)
    assert model.weights.shape == (8, 2, 2, 4, 5, 5) and np.isfinite(model.weights).all()
    assert model.metadata["training_samples"] > 0
    test_id = next(e["id"] for e in manifest["entries"] if e["split"] == "test")
    lr = np.load(ds / "lr" / f"{test_id}.npy")
    outs = {}
    for backend in ("vectorized", "scalar"):
        outs[backend], _ = upscale_rgb(lr[:10, :11], model, InferenceOptions(backend=backend, blend="structure"))
    np.testing.assert_allclose(outs["scalar"], outs["vectorized"], atol=1e-5, rtol=1e-5)
    assert np.isfinite(outs["vectorized"]).all() and outs["vectorized"].shape == (20, 22, 3)
    ev = workdir / "eval"
    assert main(["evaluate", "--dataset", str(ds), "--model", str(mp), "--output", str(ev),
                 "--methods", "bilinear,bicubic,raisr,raisr-structure,raisr-hamming,raisr-bp",
                 "--max-images", "2"]) == 0
    for p in ("summary.json", "metrics.csv", "report.md"):
        assert (ev / p).is_file()
    assert any((ev / "images").iterdir()) and any((ev / "comparisons").iterdir()) and any((ev / "error_maps").iterdir())
    summ = json.loads((ev / "summary.json").read_text())
    assert summ["aggregate"]["raisr-bp"]["back_projection"] is True
    assert summ["aggregate"]["raisr"]["back_projection"] is False
    # RAISR trained on the same family should beat bilinear on luma PSNR
    assert summ["aggregate"]["raisr"]["luma_full_psnr"] > summ["aggregate"]["bilinear"]["luma_full_psnr"]
    # upscale CLI incl. intermediates
    src = workdir / "in.png"
    save_image(src, lr)
    assert main(["upscale", "--input", str(src), "--model", str(mp), "--output", str(workdir / "o.png"),
                 "--save-intermediates", "--tile-size", "4", "--blend", "hamming"]) == 0
    assert (workdir / "o_intermediates" / "angle.npy").is_file()
    assert (workdir / "o_intermediates" / "census_weight.png").is_file()
    assert main(["inspect", "--model", str(mp)]) == 0
    assert "fallback usage" in capsys.readouterr().out


def test_resume_does_not_duplicate(workdir, smoke_cfg):
    ds = workdir / "prepared"
    ck = workdir / "ck2.npz"
    full = train(smoke_cfg, ds, None)
    # process only 3 images, checkpoint, then resume to completion
    cfg3 = load_config(ROOT / "configs" / "smoke_test.toml")
    import dataclasses
    part_cfg = dataclasses.replace(cfg3, train=dataclasses.replace(cfg3.train, max_images=3))
    train(part_cfg, ds, None, checkpoint=ck)
    # resume with max_images=3 as well -> nothing more may be processed
    again = train(part_cfg, ds, None, checkpoint=ck, resume=True)
    assert again.metadata["training_images"] == 3
    # incompatible fingerprint (different max_images changes entry list) must be rejected
    with pytest.raises(Exception):
        train(smoke_cfg, ds, None, checkpoint=ck, resume=True)
    # manual resume of the same plan: save after 3, then continue with full list under same split
    acc = NormalEquationAccumulator.load(ck, part_cfg.to_dict(), _fp(ds, part_cfg))
    assert len(acc.completed) == 3 and len(set(acc.completed)) == 3
    assert full.metadata["training_images"] > 3


def _fp(ds, cfg):
    from raisr.dataset import load_manifest, select_entries
    from raisr.trainer import _split_fingerprint
    m = load_manifest(ds)
    entries = select_entries(m, "train")[:cfg.train.max_images or None]
    return _split_fingerprint(m, entries, "train")


def test_resume_equals_uninterrupted(workdir, smoke_cfg):
    ds, ck = workdir / "prepared", workdir / "ck3.npz"
    base = train(smoke_cfg, ds, None)
    # simulate interruption: accumulate first 4 images by hand into a checkpoint with the full fingerprint
    from raisr.dataset import load_manifest, load_pair, select_entries
    from raisr.trainer import accumulate_image, _split_fingerprint
    m = load_manifest(ds)
    entries = select_entries(m, "train")
    acc = NormalEquationAccumulator(smoke_cfg.filter_count, smoke_cfg.filter_size ** 2)
    for i, e in enumerate(entries[:4]):
        lr, hr = load_pair(ds, e, 2)
        accumulate_image(acc, lr, hr, smoke_cfg, np.random.default_rng([smoke_cfg.train.seed, i]))
        acc.images += 1
        acc.completed.append(e["id"])
    acc.save(ck, smoke_cfg.to_dict(), _split_fingerprint(m, entries, "train"), smoke_cfg.train.seed)
    resumed = train(smoke_cfg, ds, None, checkpoint=ck, resume=True)
    np.testing.assert_allclose(resumed.weights, base.weights, atol=1e-8)
    assert resumed.metadata["training_samples"] == base.metadata["training_samples"]


@pytest.mark.slow
def test_canonical_layout_864_filters(workdir, canon_cfg, tmp_path):
    import dataclasses
    hr = tmp_path / "hr"
    _write_images(hr, n=4, size=48, seed=9)
    ds = tmp_path / "ds"
    prepare_dataset(hr, ds, canon_cfg, split="train")
    cfg = dataclasses.replace(canon_cfg, solver=dataclasses.replace(canon_cfg.solver, min_samples=100))
    model = train(cfg, ds, tmp_path / "m.npz")
    assert model.weights.shape == (24, 3, 3, 4, 11, 11)
    assert model.flat_weights.shape == (864, 121)
    r = load_model(tmp_path / "m.npz")
    np.testing.assert_array_equal(r.weights, model.weights)
    assert r.metadata["filter_domain"] == "hr" and r.metadata["scale"] == 2
    assert np.isfinite(r.weights).all()
    lr = np.load(ds / "lr" / "edge_45.npy")
    rgb, _ = upscale_rgb(lr, r, InferenceOptions())
    assert rgb.shape == (48, 48, 3) and np.isfinite(rgb).all()


def test_cli_errors_and_help():
    assert main(["inspect", "--model", "does_not_exist.npz"]) != 0
    r = subprocess.run([sys.executable, "-m", "raisr.cli", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "prepare" in r.stdout
    for sub in ("prepare", "train", "upscale", "evaluate", "inspect"):
        r = subprocess.run([sys.executable, "-m", "raisr.cli", sub, "--help"], capture_output=True, text=True)
        assert r.returncode == 0
    r = subprocess.run([sys.executable, "-m", "raisr.cli", "upscale", "--input", "nope.png",
                        "--model", "nope.npz", "--output", "x.png"], capture_output=True, text=True)
    assert r.returncode != 0 and "error" in r.stderr.lower()
    r = subprocess.run([sys.executable, "-m", "raisr.cli", "train", "--dataset", "nodir", "--output", "m.npz",
                        "--config", "configs/smoke_test.toml"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "error" in r.stderr.lower()
