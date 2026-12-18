"""Compile-only tests for Phase 9 artifact suppression HLSL shader variants.

Verifies that the suppression header compiles cleanly for all modes (0-5)
with the reference model (J9 sparse D13 1-bin) and J0 (dense S25 48-bin).
Tests RAISR_ARTIFACT_SUPPRESSION_MODE=0 as a no-op (output equals baseline).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SHADERS = ROOT / "shaders"
MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
WINSDK_DXC = Path(r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe")


def dxc_available() -> bool:
    p = WINSDK_DXC if WINSDK_DXC.exists() else "dxc"
    try:
        r = subprocess.run([str(p), "--version"], capture_output=True, timeout=10)
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


requires_dxc = pytest.mark.skipif(not dxc_available(), reason="DXC not available")


def _dxc() -> str:
    return str(WINSDK_DXC) if WINSDK_DXC.exists() else "dxc"


def _compile(tmp: Path, model_id: str, mode: int, fmt: int = 0) -> tuple[bool, str]:
    gen_dir = MODELS_ROOT / model_id / "shader_generated"
    if not gen_dir.exists():
        return False, f"shader_generated dir missing for {model_id}"
    dxil = tmp / f"raisr_{model_id}_sup{mode}_fmt{fmt}.dxil"
    asm = tmp / f"raisr_{model_id}_sup{mode}_fmt{fmt}.asm"
    defines = [
        "RAISR_MODE=0",
        f"RAISR_ARTIFACT_SUPPRESSION_MODE={mode}",
    ]
    if fmt > 0:
        defines.append(f"RAISR_OUTPUT_FMT={fmt}")
    extra = ["-enable-16bit-types"] if fmt == 1 else []
    cmd = [
        _dxc(), "-T", "cs_6_2", "-E", "CSMain", "-O3",
        *[f for d in defines for f in ("-D", d)],
        *[f for inc in [gen_dir, SHADERS] for f in ("-I", str(inc))],
        *extra,
        "-Fo", str(dxil), "-Fc", str(asm),
        str(SHADERS / "RAISR.hlsl"),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    stderr = (p.stderr + p.stdout).strip()
    return p.returncode == 0, stderr


@requires_dxc
@pytest.mark.parametrize("mode", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize("model_id", ["J9", "J0"])
def test_suppression_mode_compiles(model_id: str, mode: int, tmp_path: Path):
    ok, stderr = _compile(tmp_path, model_id, mode, fmt=0)
    if not ok:
        # Print last few lines for diagnostics
        lines = stderr.splitlines()[-5:]
        pytest.fail(f"{model_id} mode={mode} RGBA32F: compile failed\n" + "\n".join(lines))


@requires_dxc
@pytest.mark.parametrize("mode", [1, 4])
@pytest.mark.parametrize("fmt", [1, 2])
def test_suppression_output_formats_compile(mode: int, fmt: int, tmp_path: Path):
    ok, stderr = _compile(tmp_path, "J9", mode, fmt=fmt)
    if not ok:
        lines = stderr.splitlines()[-5:]
        pytest.fail(f"J9 mode={mode} fmt={fmt}: compile failed\n" + "\n".join(lines))


@requires_dxc
def test_mode0_produces_valid_dxil(tmp_path: Path):
    ok, stderr = _compile(tmp_path, "J9", mode=0, fmt=0)
    assert ok, f"mode=0 (identity) failed to compile: {stderr[:200]}"
    dxil = tmp_path / "raisr_J9_sup0_fmt0.dxil"
    assert dxil.exists() and dxil.stat().st_size > 0


@requires_dxc
def test_suppression_header_exists():
    header = SHADERS / "RAISRArtifactSuppression.hlsli"
    assert header.exists(), f"Suppression header not found: {header}"


@requires_dxc
def test_mode0_dxil_matches_no_suppression(tmp_path: Path):
    """RAISR_ARTIFACT_SUPPRESSION_MODE=0 must produce same DXIL as no-define baseline."""
    import hashlib

    def sha256(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    ok0, _ = _compile(tmp_path, "J9", mode=0, fmt=0)
    if not ok0:
        pytest.skip("Could not compile suppression-disabled shader")

    # Compile without the suppression define at all
    gen_dir = MODELS_ROOT / "J9" / "shader_generated"
    dxil_ref = tmp_path / "raisr_J9_ref.dxil"
    asm_ref = tmp_path / "raisr_J9_ref.asm"
    cmd = [
        _dxc(), "-T", "cs_6_2", "-E", "CSMain", "-O3",
        "-D", "RAISR_MODE=0",
        "-I", str(gen_dir), "-I", str(SHADERS),
        "-Fo", str(dxil_ref), "-Fc", str(asm_ref),
        str(SHADERS / "RAISR.hlsl"),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        pytest.skip("Could not compile reference shader (without suppression define)")

    sha_sup0 = sha256(tmp_path / "raisr_J9_sup0_fmt0.dxil")
    sha_ref = sha256(dxil_ref)
    assert sha_sup0 == sha_ref, (
        f"RAISR_ARTIFACT_SUPPRESSION_MODE=0 produces different DXIL than no suppression define\n"
        f"  with define: {sha_sup0[:16]}\n  without:     {sha_ref[:16]}"
    )
