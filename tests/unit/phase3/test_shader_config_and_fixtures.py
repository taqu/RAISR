"""Phase 3 CPU-side tests: shader config generation / validation, FP32 shader-oriented reference, fixture integrity."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))

import generate_shader_config as G  # noqa: E402
from reference import polyphase_fp32 as R32  # noqa: E402
from reference import polyphase_scalar as PS  # noqa: E402
from reference import scalar as S  # noqa: E402

FIX = ROOT / "tests/fixtures/phase3_golden"
MODEL = FIX / "model"


@pytest.fixture
def model_copy(tmp_path):
    d = tmp_path / "m"
    shutil.copytree(MODEL, d)
    return d


def _edit(d: Path, fn):
    m = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    fn(m)
    (d / "metadata.json").write_text(json.dumps(m), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ generator / validation
def test_preferred_model_dimensions():
    m, d = G.validate_export(MODEL)
    assert (d["hashes"], d["taps"], d["halo"]) == (48, 25, 2)
    assert (d["angle"], d["strength"], d["coherence"]) == (8, 3, 2)
    raw = (MODEL / "weights_fp32.bin").read_bytes()
    assert len(raw) == 19_200 and len(raw) // 4 == 4_800
    assert hashlib.sha256(raw).hexdigest() == m["weights_sha256"]


def test_generated_hlsli_matches_metadata(tmp_path):
    assert G.main(["--model", str(MODEL), "--out", str(tmp_path)]) == 0
    txt = (tmp_path / "RAISRModelConfig.hlsli").read_text()
    m, d = G.validate_export(MODEL)
    f = m["features"]
    for line in ("#define RAISR_FILTER_SIZE          5", "#define RAISR_FILTER_TAPS          25", "#define RAISR_ANGLE_BINS           8",
                 "#define RAISR_STRENGTH_BINS        3", "#define RAISR_COHERENCE_BINS       2", "#define RAISR_TENSOR_WINDOW        3"):
        assert line in txt
    for t in f["strength_thresholds"] + f["coherence_thresholds"]:
        assert G.f32(t) in txt                                           # thresholds come from the export, FP32 round-trip literals
    spec = json.loads((tmp_path / "shader_config.json").read_text())
    assert spec["spec"]["strength_thresholds"] == [float(np.float32(t)) for t in f["strength_thresholds"]]
    assert spec["spec_fingerprint"] in txt and not spec["compile_only"]
    assert sum(spec["gaussian_weights"]) == pytest.approx(1.0, abs=1e-15)


def test_gaussian_weights_match_scalar_reference():
    ref = np.array(S.gaussian_window_scalar(3, 1.0)).ravel()
    assert np.array_equal(np.array(G.gaussian_weights(3, 1.0)), ref)


def test_spec_fingerprint_changes_with_thresholds_and_not_with_coefficients(model_copy, tmp_path):
    a = G.build_spec(*G.validate_export(model_copy))
    # coefficients are not part of the specialization: a different table with a valid checksum keeps the fingerprint
    raw = bytearray((model_copy / "weights_fp32.bin").read_bytes()); raw[0:4] = np.float32(0.5).tobytes()
    (model_copy / "weights_fp32.bin").write_bytes(bytes(raw))
    _edit(model_copy, lambda m: m.__setitem__("weights_sha256", hashlib.sha256(bytes(raw)).hexdigest()))
    b = G.build_spec(*G.validate_export(model_copy))
    assert G.spec_fingerprint(a) == G.spec_fingerprint(b)
    _edit(model_copy, lambda m: m["features"]["strength_thresholds"].__setitem__(0, m["features"]["strength_thresholds"][0] * 1.01))
    c = G.build_spec(*G.validate_export(model_copy))
    assert G.spec_fingerprint(a) != G.spec_fingerprint(c)


@pytest.mark.parametrize("edit,needle", [
    (lambda m: m.__setitem__("variant", "V2"), "V3"),
    (lambda m: m.__setitem__("boundary", "mirror"), "boundary"),
    (lambda m: m.__setitem__("color_conversion", "BT.709 limited"), "colour"),
    (lambda m: m.__setitem__("hash_count", 47), "hash_count"),
    (lambda m: m["features"].__setitem__("gradient_operator", "sobel"), "gradient"),
    (lambda m: m["features"].__setitem__("strength_thresholds", [0.1, 0.05]), "increasing"),
    (lambda m: m["features"].__setitem__("coherence_thresholds", []), "threshold counts"),
    (lambda m: m.__setitem__("required_lr_halo", 3), "halo"),
    (lambda m: m["features"].pop("flat_epsilon"), "missing"),
    (lambda m: m.__setitem__("weights_layout", "[tap][hash][phase]"), "layout"),
])
def test_incompatible_metadata_is_rejected(model_copy, edit, needle):
    _edit(model_copy, edit)
    with pytest.raises(G.ConfigError, match=needle):
        G.validate_export(model_copy)


def test_truncated_or_corrupted_weights_rejected(model_copy):
    w = model_copy / "weights_fp32.bin"
    raw = w.read_bytes()
    w.write_bytes(raw[:-4])
    with pytest.raises(G.ConfigError, match="bytes"):
        G.validate_export(model_copy)
    flipped = bytearray(raw); flipped[10] ^= 1
    w.write_bytes(bytes(flipped))
    with pytest.raises(G.ConfigError, match="sha256"):
        G.validate_export(model_copy)


def test_generator_cli_exit_code_on_bad_model(model_copy, tmp_path):
    _edit(model_copy, lambda m: m.__setitem__("variant", "V1"))
    assert G.main(["--model", str(model_copy), "--out", str(tmp_path / "o")]) == 2


def test_compile_only_bins_flagged(tmp_path):
    assert G.main(["--model", str(MODEL), "--out", str(tmp_path), "--compile-only-bins", "12", "3", "2"]) == 0
    spec = json.loads((tmp_path / "shader_config.json").read_text())
    assert spec["compile_only"] and spec["spec"]["hash_count"] == 72
    assert "COMPILE-ONLY" in (tmp_path / "RAISRModelConfig.hlsli").read_text()
    assert G.main(["--model", str(MODEL), "--out", str(tmp_path), "--compile-only-bins", "12", "3", "3"]) == 2   # would need new thresholds


# -------------------------------------------------------------------------------------------------- hash layout
def test_hash_covers_every_bin_combination_once():
    a, s, c = np.meshgrid(np.arange(8), np.arange(3), np.arange(2), indexing="ij")
    h = R32.hash_index(a, s, c, 3, 2)
    assert sorted(h.ravel().tolist()) == list(range(48))
    assert h[7, 2, 1] == 47 and h[0, 0, 0] == 0


# ------------------------------------------------------------------------------------------------ FP32 shader-oriented reference
def _case(name, group="cases"):
    d = FIX / group / name
    return np.load(d / "input_lr_rgb.npy"), np.load(d / "fp64_master.npz"), np.load(d / "fp64_fp32coef.npz"), np.load(d / "fp32_shader.npz")


@pytest.mark.parametrize("name", ["scene0", "scene1", "noise", "colors", "hedge"])
def test_fp32_reference_close_to_fp64(name):
    _, m64, c64, s32 = _case(name)
    for k, tol in (("gradient_x", 1e-6), ("tensor_abc", 1e-6), ("eigenvalues", 1e-6)):
        assert np.abs(m64[k] - s32[k].astype(np.float64)).max() < tol
    agree = (m64["hash"] == s32["hash"]).mean()
    assert agree > 0.99
    same = m64["hash"] == s32["hash"]
    d = np.abs(c64["raw_output_phases"] - s32["raw_output_phases"].astype(np.float64))
    assert d[np.repeat(same[..., None], 4, 2)].max() < 1e-5          # matching-hash pixels: FP32 filtering tolerance


def test_fixture_hash_matches_independent_scalar_oracle():
    rgb, m64, _, _ = _case("rand_5x5", "boundary_cases")
    from raisr.polyphase.model import load_polyphase_model
    model = load_polyphase_model(ROOT / "tests/fixtures/phase2_golden/model.npz")
    y = (0.299 * rgb[..., 0].astype(np.float64) + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
    h = PS.lr_features_scalar(y, model.config.feature_config())["hash"]
    assert np.array_equal(h, m64["hash"])


@pytest.mark.parametrize("name", ["rand_1x1", "rand_1x7", "rand_7x1", "rand_2x2", "rand_33x1"])
def test_boundary_fixtures_finite_and_in_range(name):
    rgb, m64, c64, s32 = _case(name, "boundary_cases")
    h, w = rgb.shape[:2]
    for ref in (m64, s32):
        assert ref["hash"].shape == (h, w) and 0 <= ref["hash"].min() and ref["hash"].max() < 48
        assert np.isfinite(ref["output_hr_rgb_unclipped"]).all()
        assert ref["output_hr_rgb"].shape == (2 * h, 2 * w, 3)


def test_fixture_inventory():
    meta = json.loads((FIX / "metadata.json").read_text())
    groups = {(c["group"], c["name"]) for c in meta["cases"]}
    for need in ("black", "gray", "white", "hramp", "vramp", "dramp", "hedge", "vedge", "dedge", "thin_line_h", "subpixel_line", "checker",
                 "siemens", "zoneplate", "impulse", "noise", "color_bands", "colors"):
        assert ("cases", need) in groups
    for need in ("rand_1x1", "rand_1x7", "rand_7x1", "rand_2x2", "rand_9x9", "rand_13x17", "rand_16x16"):
        assert ("boundary_cases", need) in groups
    assert (FIX / "threshold_probes" / "tensor_probes.npz").exists() and (FIX / "model_fingerprint.txt").exists()


def test_threshold_probe_expectations_are_self_consistent():
    P = np.load(FIX / "threshold_probes" / "feature_probes.npz")
    m, d = G.validate_export(MODEL)
    nb, sb, cb = 8, 3, 2
    tags = [str(t) for t in P["tags"]]
    bins = P["fp32_threshold_rule_bins"]
    for i, t in enumerate(tags):
        if t.startswith("bin_"):                                     # constructed from (a, s, c): must round trip exactly
            a, s, c = (int(v) for v in t.split("_")[1:])
            assert tuple(bins[i]) == (a, s, c)
            assert P["fp32_threshold_rule_hash"][i] == (a * sb + s) * cb + c
    # strength ulp probes straddle the FP32 threshold: one ulp below -> lower bin, equal/above -> upper bin
    below = [i for i, t in enumerate(tags) if t == "strength0_ulp-1"][0]
    at = [i for i, t in enumerate(tags) if t == "strength0_ulp+0"][0]
    assert bins[below][1] == 0 and bins[at][1] == 1                  # equality falls into the UPPER bin
