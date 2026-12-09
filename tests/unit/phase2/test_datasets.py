import json
import shutil

import numpy as np
import pytest
from PIL import Image

from raisr.datasets import augmentation as aug
from raisr.datasets.build import build_manifest
from raisr.datasets.deduplication import find_duplicates, find_leakage
from raisr.datasets.manifest import Manifest, ManifestError, normalize_record
from raisr.datasets.paired import open_dataset
from raisr.datasets.splitting import assign_splits, nested_subsets
from raisr.datasets.validation import validate_manifest
from raisr.degradation import make_lr
from raisr.datasets import degradation_profiles as dp
from raisr.polyphase.patches import hr_targets

from tests.phase2_helpers import write_png


def test_manifest_roundtrip_relative_paths_and_header(tiny_set):
    d, m = tiny_set
    first = json.loads((d / "manifest.jsonl").read_text().splitlines()[0])
    assert first["manifest_version"] == 2 and first["root"] == "hr"       # relative root, no drive letters
    m2 = Manifest.load(d / "manifest.jsonl")
    assert m2.fingerprint() == m.fingerprint() and len(m2.records) == 12
    for r in m2.records:
        assert not r["hr_path"].startswith("/") and ":" not in r["hr_path"] and r["hr_sha256"]


def test_fingerprint_independent_of_workstation_location(tiny_set, tmp_path):
    d, m = tiny_set
    shutil.copytree(d, tmp_path / "moved")
    assert Manifest.load(tmp_path / "moved" / "manifest.jsonl").fingerprint() == m.fingerprint()


def test_record_validation_rejects_bad_records():
    base = dict(image_id="a", dataset="d", category="natural", split="train", hr_path="x.png", scale=2, source_group="a")
    normalize_record(base)
    for bad in (dict(base, hr_path="/abs/x.png"), dict(base, hr_path="C:\\x.png"), dict(base, hr_path="../x.png"),
                dict(base, split="dev"), dict(base, category="cats")):
        with pytest.raises(ManifestError):
            normalize_record(bad)
    with pytest.raises(ManifestError):
        normalize_record({k: v for k, v in base.items() if k != "source_group"})
    with pytest.raises(ManifestError):
        Manifest([base, base])                                             # duplicate id


def test_validation_flags_missing_corrupt_and_size_issues(tiny_set, tmp_path):
    d, m = tiny_set
    shutil.copytree(d, tmp_path / "v")
    root = tmp_path / "v"
    (root / "hr" / "edge_30.png").write_bytes(b"not an image")
    (root / "hr" / "texture.png").unlink()
    rep = validate_manifest(Manifest.load(root / "manifest.jsonl"))
    codes = {i["code"] for i in rep["issues"]}
    assert not rep["ok"] and {"corrupt", "missing"} <= codes or {"checksum", "missing"} <= codes
    assert rep["counts"]["errors"] >= 2


def test_explicit_pairs_size_relation_and_rejection(tmp_path):
    hr, lr = tmp_path / "HR", tmp_path / "LR"
    rng = np.random.default_rng(0)
    for i in range(3):
        write_png(hr / f"im{i}.png", rng.random((32, 32, 3)))
        write_png(lr / f"im{i}x2.png", rng.random((16, 16, 3)))
    write_png(hr / "bad.png", rng.random((32, 32, 3)))
    write_png(lr / "badx2.png", rng.random((15, 16, 3)))                 # wrong size -> must be rejected, not resized
    m = build_manifest("pairs", hr, tmp_path / "pairs.jsonl", lr_input=lr, name="pr", split="test")
    rep = validate_manifest(m)
    bad = [i for i in rep["issues"] if i["code"] == "pair_size"]
    assert len(bad) == 1 and "bad" in bad[0]["image_id"] and not rep["ok"]
    ds = open_dataset(tmp_path / "pairs.jsonl")
    e = [x for x in ds.entries("test") if "im0" in x["image_id"]][0]
    lr_img, hr_img = ds.load_pair(e)
    assert lr_img.shape[:2] == (16, 16) and hr_img.shape[:2] == (32, 32)
    with pytest.raises(ValueError, match="not resized"):
        ds.load_pair([x for x in ds.entries("test") if "bad" in x["image_id"]][0])


def test_duplicates_exact_pixel_and_perceptual(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.random((32, 32, 3))
    write_png(tmp_path / "a.png", a)
    shutil.copy(tmp_path / "a.png", tmp_path / "a_copy.png")                       # byte-identical
    Image.fromarray((a * 255).astype(np.uint8)).save(tmp_path / "a_re.png", optimize=True, pnginfo=None)
    im = Image.open(tmp_path / "a.png"); im.save(tmp_path / "a_q.bmp")             # re-encoded, identical pixels
    write_png(tmp_path / "other.png", rng.random((32, 32, 3)))
    write_png(tmp_path / "near.png", np.clip(a + 0.01 * rng.standard_normal(a.shape), 0, 1))
    m = build_manifest("folder", tmp_path, tmp_path / "m.jsonl", name="dd", split="train")
    kinds = {d["kind"]: d["ids"] for d in find_duplicates(m)}
    assert any("a_copy" in i for i in kinds["file_sha256"]) and any("a_q" in i for i in kinds["pixel_sha256"])
    assert not any("other" in i for ids in kinds.values() for i in ids)
    perc = [d for d in find_duplicates(m, perceptual=True) if d["kind"] == "perceptual"]
    assert perc and any("near" in i for p in perc for i in p["ids"])


def test_leakage_detection_hash_group_and_sequence(tmp_path):
    rng = np.random.default_rng(2)
    a = rng.random((32, 32, 3))
    write_png(tmp_path / "x.png", a)
    shutil.copy(tmp_path / "x.png", tmp_path / "y.png")
    write_png(tmp_path / "z.png", rng.random((32, 32, 3)))
    recs = []
    for name, sp, grp, seq in (("x", "train", "gx", None), ("y", "test", "gy", None), ("z", "val", "gx", "s1")):
        recs.append(dict(image_id=name, dataset="t", category="synthetic", split=sp, hr_path=f"{name}.png", scale=2,
                         source_group=grp, sequence_id=seq))
    recs.append(dict(recs[2], image_id="w", split="test", hr_path="z.png", source_group="gw"))
    m = Manifest(recs, tmp_path)
    reasons = [i["reason"] for i in find_leakage(m)]
    assert any("duplicate" in r for r in reasons) and any("source_group" in r for r in reasons) \
        and any("sequence_id" in r for r in reasons)
    clean = Manifest([dict(recs[0]), dict(recs[2], image_id="q", source_group="gq", sequence_id=None, hr_path="z.png")],
                     tmp_path)
    assert find_leakage(clean) == []


def test_group_aware_splitting_is_deterministic_and_keeps_groups_together():
    recs = [dict(image_id=f"i{i}", dataset="d", category="natural", split="train", hr_path=f"{i}.png", scale=2,
                 source_group=f"g{i // 3}") for i in range(30)]
    a = assign_splits(Manifest(recs, "."), 0.2, 0.2, seed=5, respect_existing=False)
    b = assign_splits(Manifest(recs, "."), 0.2, 0.2, seed=5, respect_existing=False)
    assert [r["split"] for r in a.records] == [r["split"] for r in b.records]
    by_group = {}
    for r in a.records:
        by_group.setdefault(r["source_group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_group.values())
    assert {r["split"] for r in a.records} == {"train", "val", "test"}


def test_nested_subsets_are_nested_and_deterministic():
    ids = [f"i{i}" for i in range(40)]
    s = nested_subsets(ids, [5, 10, 20, 40], seed=1)
    assert set(s[5]) < set(s[10]) < set(s[20]) < set(s[40]) and s == nested_subsets(ids, [40, 5, 20, 10], seed=1)
    with pytest.raises(ValueError):
        nested_subsets(ids, [41], 1)


def test_external_benchmarks_cannot_be_used_for_training(tmp_path):
    rng = np.random.default_rng(3)
    for i in range(3):
        write_png(tmp_path / "Set5" / f"b{i}_HR.png", rng.random((32, 32, 3)))
    m = build_manifest("set5", tmp_path / "Set5", tmp_path / "set5.jsonl")
    assert all(r["external_benchmark"] and r["split"] == "test" for r in m.records)
    ds = open_dataset(tmp_path / "set5.jsonl")
    assert len(ds.entries("test")) == 3
    with pytest.raises(ValueError, match="external benchmark"):
        ds.entries("test", for_training=True)


# --------------------------------------------------------------------------- augmentation
@pytest.mark.parametrize("t", range(8))
def test_augmentation_lr_hr_relationship_and_phase_mapping(t, rng):
    hr = rng.random((24, 20, 3))
    prof = dp.profile_config("area")                       # exact box average: exactly equivariant under D4
    lr = make_lr(hr, 2, prof).astype(np.float64)
    lr_t, hr_t = aug.transform(lr, t), aug.transform(hr, t)
    np.testing.assert_allclose(make_lr(hr_t, 2, prof), lr_t, atol=1e-6)         # LR/HR spatial relation preserved
    T0, T1 = hr_targets(hr[..., 0]), hr_targets(hr_t[..., 0])                   # (H, W, 4) phase targets
    tr = aug._OPS[t][0]
    for p in range(4):
        q = aug.phase_after(p, t)
        # find the LR cell mapping: transform the per-phase plane the same way
        plane = aug.transform(T0[..., p], t)
        np.testing.assert_array_equal(plane, T1[..., q])                         # phase p -> phase_after(p, t)


def test_augmentation_validation_and_group_structure():
    assert sorted(aug.phase_after(p, t) for t in range(8) for p in range(4)).count(0) == 8
    for t in range(8):
        assert sorted(aug.phase_after(p, t) for p in range(4)) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        aug.transform(np.zeros((2, 2)), 8)
    comp = {tuple(aug.transform(np.arange(6).reshape(2, 3), t).ravel()) for t in range(8)}
    assert len(comp) == 8                                                         # 8 distinct dihedral images


def test_degradation_profiles_primary_equals_phase0_operator(rng):
    from raisr.config import DegradationConfig
    hr = rng.random((20, 24, 3))
    a = make_lr(hr, 2, dp.profile_config("bicubic_aa"))
    b = make_lr(hr, 2, DegradationConfig("bicubic", True, 0.0))
    np.testing.assert_array_equal(a, b)
    meta = dp.profile_metadata("bicubic_aa", 2)
    assert meta["antialias"] and meta["coordinate_convention"] == "half_pixel" and meta["random_parameters"] is None
    with pytest.raises(KeyError):
        dp.profile_config("explicit_pair")
