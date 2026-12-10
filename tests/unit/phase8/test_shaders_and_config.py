"""Phase 8 shader-side tests: transformed-threshold generation, specialization identity, DXC compile + DXIL inspection (skipped without dxc),
and a hardware tensor-classification test (skipped without a hardware D3D12 adapter and a built harness)."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase8 import fast_hash, reference, tensors  # noqa: E402
from raisr.phase8.algebraic_coherence import transform_coherence_threshold  # noqa: E402
from raisr.phase8.shader_config import render_hash_config, render_model_config  # noqa: E402

DXC = shutil.which("dxc")
BASE = (ROOT / "shaders/generated/RAISRModelConfig.hlsli").read_text(encoding="utf-8")
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"


def _tool(name):
    s = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_hash_config_contains_original_and_transformed_values_and_is_deterministic():
    t1, m1 = render_hash_config([0.7560918801604306], [5e-4, 5e-3], "unit test")
    t2, m2 = render_hash_config([0.7560918801604306], [5e-4, 5e-3], "unit test")
    assert t1 == t2 and m1["config_sha256"] == m2["config_sha256"]
    assert m1["transformed_coherence_thresholds_fp64"] == [transform_coherence_threshold(0.7560918801604306)]
    assert "0.7560918801604306" in t1 and "RAISR_COHERENCE_THRESHOLDS_K[1]" in t1
    assert render_hash_config([0.7560918801604306], [], "other source")[1]["config_sha256"] != m1["config_sha256"]      # source is part of the identity
    t0, _ = render_hash_config([], [], "angle-only")
    assert "RAISR_COHERENCE_K_AVAILABLE" in t0 and "static const float RAISR_COHERENCE_THRESHOLDS_K" not in t0      # no zero-length arrays


def test_transformed_thresholds_are_never_hand_written_in_shaders():
    for p in (ROOT / "shaders").glob("RAISR*Classification.hlsli"):
        txt = p.read_text(encoding="utf-8")
        assert "THRESHOLDS_K = {" not in txt and "0.92572" not in txt


def test_model_config_rewrite_changes_only_bins_and_thresholds():
    spec = tensors.SYNTH_8x4x3
    t = render_model_config(BASE, spec)
    import re
    assert re.search(r"#define RAISR_ANGLE_BINS\s+8", t) and re.search(r"#define RAISR_STRENGTH_BINS\s+4", t) and re.search(r"#define RAISR_COHERENCE_BINS\s+3", t)
    keep = lambda x: [l for l in x.splitlines() if not re.search(r"BINS|THRESHOLDS|HASH_COUNT|fingerprint", l)]
    assert keep(t) == keep(BASE)              # everything except bins / thresholds is untouched
    assert t.count("RAISR_STRENGTH_THRESHOLDS[3]") == 1 and t.count("RAISR_COHERENCE_THRESHOLDS[2]") == 1
    assert "RAISR_GAUSS_WEIGHTS" in t and "RAISR_FLAT_EPSILON" in t


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    if not DXC:
        pytest.skip("dxc not available")
    p7 = _tool("compile_phase7_variants")
    p8 = _tool("compile_phase8_variants")
    out = tmp_path_factory.mktemp("p8")
    cfg = out / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(BASE, encoding="utf-8", newline="\n")
    (cfg / "RAISRHashConfig.hlsli").write_text(render_hash_config([0.7560918801604306], [], "unit test")[0], encoding="utf-8", newline="\n")
    res = {}
    for v in range(5):
        for src, tag, extra in (("RAISR.hlsl", "raw", ["RAISR_MODE=0"]), ("Phase8TensorClassify.hlsl", "tensor", [])):
            res[(v, tag)] = p8.compile_inspect(out, f"H{v}_{tag}", src, [*extra, f"RAISR_HASH_VARIANT={v}"], [cfg, ROOT / "shaders"])
    return res


def test_all_variants_compile(compiled):
    assert all(r["compiled"] for r in compiled.values()), {k: r.get("stderr_tail") for k, r in compiled.items() if not r["compiled"]}


def test_h4_removes_atan_sqrt_and_division_h0_has_them(compiled):
    h0, h4 = compiled[(0, "raw")]["dxil_ops"], compiled[(4, "raw")]["dxil_ops"]
    assert h0["atan"] >= 1 and h0["sqrt"] >= 1 and h0["fdiv"] >= 1
    assert (h4["atan"], h4["sqrt"], h4["rsqrt"], h4["fdiv"]) == (0, 0, 0, 0)


def test_single_feature_variants_remove_only_their_own_operations(compiled):
    o = {v: compiled[(v, "tensor")]["dxil_ops"] for v in range(5)}
    assert o[1]["atan"] == 0 and o[1]["sqrt"] == o[0]["sqrt"]            # H1 angle only
    assert o[2]["atan"] == o[0]["atan"] and o[2]["sqrt"] == o[0]["sqrt"]   # H2: strength is algebraic, but sqrt is still needed for coherence
    assert o[3]["atan"] == o[0]["atan"] and o[3]["sqrt"] < o[0]["sqrt"]    # H3 removes the coherence square roots


def test_phase8_does_not_change_h0_dxil_for_adaptive_models_vs_recorded_hash():
    rec = ROOT / "outputs/phase8/audit/dxil_sha256_before_phase8_edits.txt"
    cur = ROOT / "build/shaders/raisr_raw.dxil"
    if not (rec.is_file() and cur.is_file()):
        pytest.skip("pre-edit DXIL hashes or built shaders not present")
    import hashlib
    before = dict(reversed(l.split()) for l in rec.read_text().splitlines())
    assert hashlib.sha256(cur.read_bytes()).hexdigest() == before["raisr_raw"]


def test_non_adaptive_direct_load_shader_has_no_feature_extraction():
    if not DXC:
        pytest.skip("dxc not available")
    p7 = _tool("compile_phase7_variants")
    p8 = _tool("compile_phase8_variants")
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        cfg = out / "cfg"
        cfg.mkdir()
        (cfg / "RAISRModelConfig.hlsli").write_text(p7.make_config(BASE, "d13", 5, 1, 1, 1, True), encoding="utf-8", newline="\n")
        r = p8.compile_inspect(out, "j9", "RAISR.hlsl", ["RAISR_MODE=0"], [cfg, ROOT / "shaders"])
        assert r["compiled"] and (r["dxil_ops"]["atan"], r["dxil_ops"]["sqrt"], r["dxil_ops"]["fdiv"]) == (0, 0, 0)


@pytest.mark.skipif(not EXE.is_file(), reason="harness not built")
def test_gpu_tensor_classification_matches_cpu_algebraic_exactly(tmp_path):
    lst = subprocess.run([str(EXE), "--list-adapters"], capture_output=True, text=True)
    ad = [json.loads(l) for l in lst.stdout.splitlines() if l.startswith("{")]
    hw = [x for x in ad if not x.get("software")]
    if not hw or not DXC:
        pytest.skip("no hardware adapter or dxc")
    g8 = _tool("run_phase8_gpu")
    spec = g8.golden_spec(ROOT / "tests/fixtures/phase3_golden/model")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "RAISRModelConfig.hlsli").write_text(render_model_config(BASE, spec), encoding="utf-8", newline="\n")
    (cfg / "RAISRHashConfig.hlsli").write_text(render_hash_config(spec.coherence_thresholds, spec.strength_thresholds, spec.source)[0], encoding="utf-8", newline="\n")
    A, B, C = tensors.random_tensors(20_000, 5)
    inp = tmp_path / "t.npy"
    np.save(inp, np.stack([A, B, C], 1).astype(np.float32))
    p7 = _tool("compile_phase7_variants")
    r = p7.compile_one(tmp_path, "h4", "Phase8TensorClassify.hlsl", ["RAISR_HASH_VARIANT=4"], [cfg, ROOT / "shaders"])
    assert r["compiled"]
    u, _ = g8.run_probe(EXE, ROOT / "build/shaders", ROOT / "tests/fixtures/phase3_golden/model", tmp_path / "h4.dxil", inp, tmp_path / "o", ["--adapter-index", str(hw[0]["index"])], [])
    cpu = fast_hash.compute_hash(A, B, C, spec, "H4", np.float32)
    assert (u[:, 0] == cpu["angle"]).all()                       # angle classification is comparison-only: bit-reproducible CPU <-> GPU
    assert int(u[:, 3].max()) < spec.hash_count
    # strength / coherence may differ from the CPU in a handful of FMA-contraction boundary cases; all must be within the derived bound
    from raisr.phase8 import boundary_analysis as ba
    truth = reference.reference_bins(A, B, C, spec, np.float64)
    bins = dict(angle=u[:, 0].astype(np.int64), strength=u[:, 1].astype(np.int64), coherence=u[:, 2].astype(np.int64), hash=u[:, 3].astype(np.int64))
    res = ba.classify_deviations(A, B, C, spec, truth, {"g": bins}, {"g": "ALG32"})["g"]["counts"]
    assert all(res[k] == 0 for k in res if k not in ("EXACT_MATCH", "NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE", "DEGENERACY_POLICY_DIFFERENCE"))
