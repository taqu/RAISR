"""Shader compilation tests (no GPU needed): preferred / alternative / full-hash configurations, diagnostic variants, failure modes."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import generate_shader_config as G  # noqa: E402

MODEL = ROOT / "tests/fixtures/phase3_golden/model"
FULL_HASH = ROOT / "outputs/phase2/export/V3_g3_phase0_prior1e-3"        # 24x3x3 export (untracked outputs/; skipped when absent)


def find_dxc() -> Path | None:
    # Windows SDK DXC must come before the VulkanSDK one (VulkanSDK dxil.dll 1.10 produces a PSVRuntimeInfoSize mismatch).
    winsdk = sorted((Path("C:/Program Files (x86)/Windows Kits/10/bin")).glob("*/x64/dxc.exe"), reverse=True)
    cands = [str(p) for p in winsdk] + [shutil.which("dxc")]
    for c in cands:
        if c and Path(c).exists() and (Path(c).parent / "dxil.dll").exists():
            return Path(c)
    return None


DXC = find_dxc()
pytestmark = pytest.mark.skipif(DXC is None, reason="dxc.exe with dxil.dll not found (Windows SDK)")


def compile_hlsl(cfg_dir: Path, tmp: Path, *, source="RAISR.hlsl", entry="CSMain", defs=(), extra=()):
    out = tmp / "o.dxil"
    cmd = [str(DXC), "-T", "cs_6_2", "-E", entry, "-O3", "-I", str(cfg_dir), "-I", str(ROOT / "shaders"), "-Fo", str(out), *extra]
    for d in defs:
        cmd += ["-D", d]
    cmd.append(str(ROOT / "shaders" / source))
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr, out


@pytest.fixture(scope="module")
def preferred_cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cfg")
    assert G.main(["--model", str(MODEL), "--out", str(d)]) == 0
    return d


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_preferred_all_modes_compile(preferred_cfg, tmp_path, mode):
    rc, log, out = compile_hlsl(preferred_cfg, tmp_path, defs=[f"RAISR_MODE={mode}"])
    assert rc == 0, log
    assert out.stat().st_size > 1000


@pytest.mark.parametrize("entry", ["CSProbeTensor", "CSProbeFeature"])
def test_probe_kernels_compile(preferred_cfg, tmp_path, entry):
    rc, log, _ = compile_hlsl(preferred_cfg, tmp_path, source="RAISRProbe.hlsl", entry=entry)
    assert rc == 0, log


def test_accumulation_variants_and_debug_build_compile(preferred_cfg, tmp_path):
    assert compile_hlsl(preferred_cfg, tmp_path, defs=["RAISR_ACCUM_MAD=0"])[0] == 0
    assert compile_hlsl(preferred_cfg, tmp_path, extra=["-Od", "-Zi", "-Qembed_debug"])[0] == 0


def test_alternative_hash_12x3x2_compiles(tmp_path):
    cfg = tmp_path / "cfg"
    assert G.main(["--model", str(MODEL), "--out", str(cfg), "--compile-only-bins", "12", "3", "2"]) == 0
    rc, log, _ = compile_hlsl(cfg, tmp_path)
    assert rc == 0, log


@pytest.mark.skipif(not FULL_HASH.exists(), reason="24x3x3 Phase 2 export not present (outputs/ is not tracked)")
def test_full_hash_24x3x3_compiles(tmp_path):
    cfg = tmp_path / "cfg"
    assert G.main(["--model", str(FULL_HASH), "--out", str(cfg)]) == 0
    rc, log, _ = compile_hlsl(cfg, tmp_path)
    assert rc == 0, log


def test_missing_generated_config_fails_clearly(tmp_path):
    rc, log, _ = compile_hlsl(tmp_path, tmp_path)                       # empty include dir: no RAISRModelConfig.hlsli
    assert rc != 0 and "RAISRModelConfig.hlsli" in log


def test_unsupported_mode_fails(preferred_cfg, tmp_path):
    rc, log, _ = compile_hlsl(preferred_cfg, tmp_path, defs=["RAISR_MODE=7"])
    assert rc != 0 and "RAISR_MODE" in log


def test_inconsistent_tap_count_fails(preferred_cfg, tmp_path):
    bad = tmp_path / "bad"
    shutil.copytree(preferred_cfg, bad)
    p = bad / "RAISRModelConfig.hlsli"
    p.write_text(p.read_text().replace("RAISR_FILTER_TAPS          25", "RAISR_FILTER_TAPS          24"))
    rc, log, _ = compile_hlsl(bad, tmp_path)
    assert rc != 0 and "RAISR_FILTER_TAPS" in log
