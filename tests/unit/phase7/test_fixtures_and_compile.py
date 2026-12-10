"""Phase 7 fixture generation (no hardware) and DXC compilation of the storage variants (skipped when dxc is absent)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from raisr.phase7 import fixtures, fp16, hlsl, identity, response

ROOT = Path(__file__).resolve().parents[3]
GOLDEN_EXPORT = ROOT / "tests/fixtures/phase3_golden/model"


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sparse_model(h=8, taps=13, seed=3):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.1, (h, taps, 4)).astype(np.float32)
    w[:, taps // 2, :] += 0.8
    w[0, 1, 2] = np.float32(2.0 ** -23)                         # a binary16 subnormal, so the fixtures must carry it
    w[1, 2, 0] = np.float32(2.0 ** -26)                         # flushes to zero in binary16: must be reported, not hidden
    return w


@pytest.fixture(scope="module")
def sparse_fixture(tmp_path_factory):
    from raisr.polyphase.kernel_support import get_kernel
    offs = [tuple(o) for o in get_kernel("d13").offsets]
    out = tmp_path_factory.mktemp("fx")
    w = _sparse_model()
    m = fixtures.generate_model_fixtures("T7", w, offs, out, metadata={"kernel": "d13", "angle_bins": 8}, image_root=None, natural_hash=0, cpu_hash_hashcount=48)
    return out / "T7", w, offs, m


def test_fixture_files_and_identities(sparse_fixture):
    d, w, offs, m = sparse_fixture
    for f in ("manifest.json", "weights_fp32.bin", "weights_fp16_packed.bin", "weights_fp16_decoded_fp32.bin", "subnormals.json",
              "constant_response.json", "constant_response_quantized.json"):
        assert (d / f).is_file(), f
    assert (d / "weights_fp32.bin").read_bytes() == w.astype("<f4").tobytes()
    assert m["identities"]["source_coefficients_sha256"] == identity.sha256_hex((d / "weights_fp32.bin").read_bytes())
    assert m["identities"]["packed_fp16_payload_sha256"] == identity.sha256_hex((d / "weights_fp16_packed.bin").read_bytes())
    assert m["hardware_required_to_generate"] is False
    assert m["historical"]["identity"] == "UNVERIFIED"
    assert json.loads((d / "manifest.json").read_text())["identities"] == m["identities"]


def test_decoded_expectation_matches_packed_payload(sparse_fixture):
    d, w, _, _ = sparse_fixture
    exp = np.frombuffer((d / "weights_fp16_decoded_fp32.bin").read_bytes(), "<f4").reshape(w.shape)
    assert np.array_equal(exp, fp16.unpack_uint2((d / "weights_fp16_packed.bin").read_bytes(), *w.shape[:2]))
    assert np.array_equal(exp, w.astype(np.float16).astype(np.float32))


def test_subnormal_and_flush_are_reported_with_exact_location(sparse_fixture):
    d, w, _, m = sparse_fixture
    cat = json.loads((d / "subnormals.json").read_text())
    assert m["subnormal_count"] == 1 and m["flushed_to_zero_count"] == 1
    s = cat["subnormal"][0]
    assert (s["hash"], s["tap"], s["phase"]) == (0, 1, 2) and s["fp16_bits"] == "0x0002"
    f = cat["flushed_to_zero"][0]
    assert (f["hash"], f["tap"], f["phase"]) == (1, 2, 0) and f["decoded_fp32_value"] == 0.0


def test_cases_have_references_and_quantisation_is_visible(sparse_fixture):
    d, w, _, m = sparse_fixture
    names = [c["name"] for c in m["cases"]]
    assert names and all(n.startswith("constant/") for n in names)
    case = d / "cases" / names[2]
    orig, q = np.load(case / "fixed_hash_orig_fp32.npz"), np.load(case / "fixed_hash_quantized_fp32.npz")
    q64 = np.load(case / "fixed_hash_quantized_fp64.npz")
    assert orig["output_hr_rgb"].shape[0] == 2 * np.load(case / "input_lr_rgb.npy").shape[0]
    assert not np.array_equal(orig["raw_output_phases"], q["raw_output_phases"])                 # binary16 differs from FP32 ...
    assert np.abs(orig["raw_output_phases"] - q["raw_output_phases"]).max() < 2e-3                  # ... but only slightly
    assert np.abs(q["raw_output_phases"].astype(np.float64) - q64["raw_output_phases"]).max() < 1e-5   # FP32 shader-order ~ FP64 reference
    assert np.load(case / "hash.npy").dtype == np.uint32 and int(np.load(case / "hash.npy").max()) < w.shape[0]


def test_hash_provenance_is_stated_and_never_claims_cpu_hash_for_other_hash_space(sparse_fixture):
    assert all("not a CPU feature hash" in c["hash_source"] for c in sparse_fixture[3]["cases"])


def test_embedded_only_for_single_hash(sparse_fixture):
    assert sparse_fixture[3]["representations"]["embedded_fp32"].startswith("not_applicable")


def test_cbv_representation_sizes(sparse_fixture):
    r = sparse_fixture[3]["representations"]
    assert r["fp32_cbv"]["payload_bytes"] == 8 * 13 * 16 and r["packed_fp16"]["bytes"] == 8 * 13 * 8


def test_decoded_oracle_export_is_loadable_shape(tmp_path):
    out = tmp_path / "fx"
    md = json.loads((GOLDEN_EXPORT / "metadata.json").read_text())
    w = np.frombuffer((GOLDEN_EXPORT / md["weights_file"]).read_bytes(), "<f4").reshape(md["weights_shape"]).copy()
    m = fixtures.generate_model_fixtures("G", w, response.dense_offsets(5), out, metadata={"k": 1}, image_root=None, export_dir=GOLDEN_EXPORT, cpu_hash_hashcount=48)
    oracle = out / "G" / m["decoded_oracle_export"]
    omd = json.loads((oracle / "metadata.json").read_text())
    wb = (oracle / omd["weights_file"]).read_bytes()
    assert identity.sha256_hex(wb) == omd["weights_sha256"]
    assert np.array_equal(np.frombuffer(wb, "<f4").reshape(w.shape), w.astype(np.float16).astype(np.float32))
    assert omd["weights_sha256"] != md["weights_sha256"] and "DERIVED ORACLE" in omd["note"]
    assert json.loads((GOLDEN_EXPORT / "metadata.json").read_text()) == md                        # source export untouched


def test_missing_frozen_models_reported_blocked_not_invented(tmp_path):
    tool = _load_tool("generate_phase7_fixtures")
    rc = tool.main(["--frozen-root", str(tmp_path / "none"), "--output", str(tmp_path / "o")])
    assert rc == 12
    st = json.loads((tmp_path / "o" / "generation_status.json").read_text())
    assert set(st) == {"J0", "J3", "J7", "J9", "J10"} and set(st.values()) == {"BLOCKED_MODELS_MISSING"}
    assert not any(p.name.startswith("J") for p in (tmp_path / "o").iterdir() if p.is_dir())


def test_fixture_manifest_identical_across_processes(tmp_path):
    code = (
        "import json,sys,numpy as np\n"
        "from raisr.phase7 import fixtures\n"
        "from raisr.polyphase.kernel_support import get_kernel\n"
        "rng=np.random.default_rng(3); w=rng.normal(0,.1,(8,13,4)).astype(np.float32)\n"
        "m=fixtures.generate_model_fixtures('P',w,[tuple(o) for o in get_kernel('d13').offsets],sys.argv[1],metadata={'k':1},image_root=None)\n"
        "print(json.dumps([m['identities'],[c['name'] for c in m['cases']]],sort_keys=True))\n")
    outs = {subprocess.run([sys.executable, "-c", code, str(tmp_path / f"o{i}")], capture_output=True, text=True, check=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": str(i)}).stdout for i in range(3)}
    assert len(outs) == 1


# --------------------------------------------------------------------------------------------------------- DXC compilation
dxc_missing = shutil.which("dxc") is None
pytestmark_dxc = pytest.mark.skipif(dxc_missing, reason="dxc not on PATH: shader compilation NOT verified (a skip is not a pass)")


@pytest.fixture(scope="module")
def compiler():
    return _load_tool("compile_phase7_variants")


@pytestmark_dxc
@pytest.mark.parametrize("storage", [0, 1, 2])
def test_golden_shape_compiles_for_each_storage(compiler, tmp_path, storage):
    base = (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text()
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(base)
    r = compiler.compile_one(tmp_path, f"g{storage}", "RAISR.hlsl", ["RAISR_MODE=0", f"RAISR_WEIGHT_STORAGE={storage}"], [cfg, ROOT / "shaders"])
    assert r["compiled"], r.get("stderr_tail")
    assert r["has_weight_resource"]
    if storage == 1:
        assert any("PackedFilterWeights" in b for b in r["resource_bindings"])
        assert not any(b.startswith("FilterWeights") for b in r["resource_bindings"])
    if storage == 2:
        assert any("RAISRWeights" in b for b in r["resource_bindings"])


@pytestmark_dxc
def test_embedded_single_hash_variant_declares_no_weight_resource(compiler, tmp_path):
    base = (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text()
    kernel, fs, a, s, c, sparse = compiler.SHAPES["J10"]
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(compiler.make_config(base, kernel, fs, a, s, c, sparse))
    offs = compiler.offsets_for(kernel, fs)
    w = np.random.default_rng(1).normal(0, 0.2, (1, len(offs), 4)).astype(np.float32)
    (cfg / "RAISREmbeddedWeights.hlsli").write_text(hlsl.emit_embedded_hlsli(w, offs, "T"))
    emb = compiler.compile_one(tmp_path, "emb", "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=3"], [cfg, ROOT / "shaders"])
    ref = compiler.compile_one(tmp_path, "ref", "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=0"], [cfg, ROOT / "shaders"])
    assert emb["compiled"] and ref["compiled"], (emb.get("stderr_tail"), ref.get("stderr_tail"))
    assert not emb["has_weight_resource"] and ref["has_weight_resource"]
    assert emb["buffer_loads"] == 0 and ref["buffer_loads"] > 0


@pytestmark_dxc
def test_embedded_requires_single_hash(compiler, tmp_path):
    base = (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text()
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(base)
    (cfg / "RAISREmbeddedWeights.hlsli").write_text("static const float4 RAISR_EMBEDDED_WEIGHTS[25];\n")
    r = compiler.compile_one(tmp_path, "bad", "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=3"], [cfg, ROOT / "shaders"])
    assert not r["compiled"]


@pytestmark_dxc
def test_sparse_packed_compiles(compiler, tmp_path):
    base = (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text()
    kernel, fs, a, s, c, sparse = compiler.SHAPES["J7"]
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(compiler.make_config(base, kernel, fs, a, s, c, sparse))
    for st in (0, 1, 2):
        r = compiler.compile_one(tmp_path, f"j7_{st}", "RAISR.hlsl", ["RAISR_MODE=0", f"RAISR_WEIGHT_STORAGE={st}"], [cfg, ROOT / "shaders"])
        assert r["compiled"], r.get("stderr_tail")


# -------------------------------------------------------------------------------------------------- kernel order / completion run
def test_dense_offsets_match_registry_kernel_order():
    from raisr.polyphase.kernel_support import get_kernel
    for name, fs in (("s25", 5), ("s9", 3)):
        assert response.dense_offsets(fs) == [tuple(o) for o in get_kernel(name).offsets]


def test_completion_pipeline_on_standin_model_and_minimal_dataset(tmp_path):
    from raisr.config import RaisrConfig
    from raisr.dataset import prepare_dataset
    from raisr.image_io import save_image
    from raisr.synthetic import random_scene
    hr = tmp_path / "hr"
    hr.mkdir()
    rng = np.random.default_rng(5)
    for i in range(8):
        save_image(hr / f"img{i}.png", random_scene(48, 48, rng).astype(np.float32))
    cfg = RaisrConfig()
    ds = tmp_path / "ds"
    prepare_dataset(hr, ds, cfg, split="val")                      # every image in the 'val' split
    tool = _load_tool_path("run_phase7_completion", ROOT / "experiments/phase7/run_phase7_completion.py")
    out = tmp_path / "out"
    rc = tool.main(["--frozen-root", str(tmp_path / "missing"), "--export-dir", str(GOLDEN_EXPORT), "--dataset-dir", str(ds),
                    "--bootstrap", "300", "--out", str(out)])
    assert rc == 12                                                # J models blocked -> non-zero, never silently OK
    st = json.loads((out / "status.json").read_text())
    assert st["standin_golden_8x3x2"] == "EVALUATED_STANDIN" and st["J0"] == "BLOCKED_MODELS_MISSING"
    r = json.loads((out / "standin_golden_8x3x2.json").read_text())
    e = r["evaluation"]
    assert e["n_images"] == 8 and len(e["per_image_psnr"]["fp16_fp32acc"]) == 8
    assert abs(e["mean_psnr_loss_fp16_vs_fp32_db"]["fp64acc"]) < 0.01
    assert e["paired_bootstrap"]["fp64acc"]["iterations"] == 300
    assert e["max_rgb_difference"]["fp16_fp64_vs_fp16_fp32acc_max_abs_rgb"] < 1e-4       # accumulation precision effect is tiny
    c = json.loads((out / "evaluation_contract.json").read_text())
    assert c["n_images"] == 8 and c["border_px"] == 4 and "FP64" in c["accumulation"]["cpu_reference"]
    assert r["identity"]["historical"]["identity"] == "UNVERIFIED"


def _load_tool_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
