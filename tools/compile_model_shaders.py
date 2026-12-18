"""Compile all DXIL shader variants for each frozen candidate model.

For every model in FROZEN_MODELS, reads its shader_generated/RAISRModelConfig.hlsli
and compiles the full set of variants needed for benchmarking and validation:
  - raisr_raw / _rgba16f / _rgba8               (fp32 weights, 3 output formats)
  - raisr_raw_packed / _rgba16f / _rgba8         (Phase 7: packed binary16)
  - raisr_raw_cbv / _rgba16f / _rgba8            (Phase 7: root CBV, if fits ≤64KB)
  - raisr_raw_nomad                              (non-adaptive bypass: RAISR_ACCUM_MAD=0)
  - raisr_fixed_hash / _packed / _cbv            (1-hash models only)
  - raisr_raw_embedded                           (1-hash models only: weights in HLSL constants)

Each model's compiled shaders land in:
  outputs/phase5/runtime_models/<ID>/shader_built/<name>.dxil

A manifest is saved to:
  outputs/phase5/runtime_models/compile_manifest.json

Usage:
  uv run python tools/compile_model_shaders.py [--models J0 J3 ...] [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase7 import hlsl, identity  # noqa: E402


FROZEN_MODELS = ["J0", "J3", "J7", "J9", "J10"]
MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"


def dxc_path() -> str:
    winsdk = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
    if Path(winsdk).exists():
        return winsdk
    return "dxc"


def dxc_version(dxc: str) -> str:
    try:
        r = subprocess.run([dxc, "--version"], capture_output=True, text=True, timeout=10)
        return (r.stdout + r.stderr).splitlines()[0].strip()
    except Exception:
        return "unknown"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compile_one(dxc: str, out_dir: Path, name: str, source: str, includes: list[Path], defines: list[str],
                extra_flags: list[str] | None = None) -> dict:
    dxil = out_dir / f"{name}.dxil"
    asm = out_dir / f"{name}.asm"
    inc_args = []
    for i in includes:
        inc_args += ["-I", str(i)]
    def_args = []
    for d in defines:
        def_args += ["-D", d]
    extra = extra_flags or []
    cmd = [dxc, "-T", "cs_6_2", "-E", "CSMain", "-O3",
           *def_args, *inc_args, *extra,
           "-Fo", str(dxil), "-Fc", str(asm),
           str(ROOT / "shaders" / source)]
    r: dict = {"name": name, "cmd": " ".join(cmd), "defines": defines}
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    r["exit_code"] = p.returncode
    r["compiled"] = p.returncode == 0 and dxil.exists()
    if r["compiled"]:
        r["dxil_bytes"] = dxil.stat().st_size
        r["dxil_sha256"] = sha256_file(dxil)
    else:
        r["stderr"] = (p.stderr + p.stdout).strip().splitlines()[-8:]
    return r


SUPPRESSION_NAMES = {1: "p1", 2: "p2", 3: "p3", 4: "p4", 5: "p5"}


def compile_model(model_id: str, dxc: str, force: bool, suppression_modes: list[int] | None = None,
                  models_root: Path | None = None) -> dict:
    model_dir = (models_root or MODELS_ROOT) / model_id
    gen_dir = model_dir / "shader_generated"
    out_dir = model_dir / "shader_built"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    model_fp = meta["model_fingerprint"]
    weights_sha = meta["weights_sha256"]
    weights_shape = meta["weights_shape"]  # [hash_count, taps, phases]
    hash_count, taps, phases = weights_shape
    is_sparse = "active_tap_count" in meta
    cbv_bytes = hash_count * taps * phases * 4
    can_cbv = cbv_bytes <= 65536
    is_single_hash = (hash_count == 1)

    includes = [gen_dir, ROOT / "shaders"]
    shaders_dir = ROOT / "shaders"

    # Copy shader config JSON for the harness
    gen_cfg = gen_dir / "shader_config.json"
    if gen_cfg.exists():
        (out_dir / "shader_config.json").write_bytes(gen_cfg.read_bytes())

    # Copy RAISRModelConfig.hlsli for reference
    src_cfg = gen_dir / "RAISRModelConfig.hlsli"
    dst_cfg = out_dir / "RAISRModelConfig.hlsli"
    if src_cfg.exists() and (force or not dst_cfg.exists()):
        dst_cfg.write_text(src_cfg.read_text(encoding="utf-8"), encoding="utf-8")

    results = []

    def compile(name: str, source: str, defines: list[str], extra: list[str] | None = None) -> dict:
        dxil = out_dir / f"{name}.dxil"
        if not force and dxil.exists():
            existing = {"name": name, "compiled": True, "dxil_bytes": dxil.stat().st_size,
                        "dxil_sha256": sha256_file(dxil), "skipped": True}
            return existing
        return compile_one(dxc, out_dir, name, source, includes, defines, extra)

    # ---- fp32 weights (storage 0) ----
    results.append(compile("raisr_raw",              "RAISR.hlsl", ["RAISR_MODE=0"]))
    results.append(compile("raisr_debug",            "RAISR.hlsl", ["RAISR_MODE=2"]))
    results.append(compile("raisr_fixed_hash",       "RAISR.hlsl", ["RAISR_MODE=1"]))
    results.append(compile("raisr_fixed_hash_debug", "RAISR.hlsl", ["RAISR_MODE=3"]))
    results.append(compile("raisr_raw_rgba16f", "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_OUTPUT_FMT=1"],
                            ["-enable-16bit-types"]))
    results.append(compile("raisr_raw_rgba8",   "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_OUTPUT_FMT=2"]))
    results.append(compile("raisr_raw_r10g10b10a2", "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_OUTPUT_FMT=3"]))
    results.append(compile("raisr_raw_nomad",   "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_ACCUM_MAD=0"]))

    # ---- packed binary16 (storage 1) ----
    results.append(compile("raisr_raw_packed",         "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=1"]))
    results.append(compile("raisr_raw_packed_rgba16f",  "RAISR.hlsl",
                            ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=1", "RAISR_OUTPUT_FMT=1"],
                            ["-enable-16bit-types"]))
    results.append(compile("raisr_raw_packed_rgba8",    "RAISR.hlsl",
                            ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=1", "RAISR_OUTPUT_FMT=2"]))

    # ---- root CBV fp32 (storage 2) — only if fits ≤64KB ----
    if can_cbv:
        results.append(compile("raisr_raw_cbv",        "RAISR.hlsl", ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=2"]))
        results.append(compile("raisr_raw_cbv_rgba16f",  "RAISR.hlsl",
                                ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=2", "RAISR_OUTPUT_FMT=1"],
                                ["-enable-16bit-types"]))
        results.append(compile("raisr_raw_cbv_rgba8",    "RAISR.hlsl",
                                ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=2", "RAISR_OUTPUT_FMT=2"]))

    # ---- fixed-hash packed/cbv variants (1-hash models only) ----
    if is_single_hash:
        results.append(compile("raisr_fixed_hash_packed",   "RAISR.hlsl", ["RAISR_MODE=1", "RAISR_WEIGHT_STORAGE=1"]))
        if can_cbv:
            results.append(compile("raisr_fixed_hash_cbv",  "RAISR.hlsl", ["RAISR_MODE=1", "RAISR_WEIGHT_STORAGE=2"]))

        # ---- embedded weights (storage 3) — generate RAISREmbeddedWeights.hlsli from frozen coefficients ----
        weights_bin = model_dir / "weights_fp32.bin"
        if weights_bin.exists():
            w = np.frombuffer(weights_bin.read_bytes(), dtype=np.float32).reshape(weights_shape)
            # get tap offsets for sparse models
            offsets = None
            if is_sparse and "tap_offsets_x" in meta and "tap_offsets_y" in meta:
                offsets = list(zip(meta["tap_offsets_x"], meta["tap_offsets_y"]))
            embedded_hlsli = out_dir / "RAISREmbeddedWeights.hlsli"
            embedded_src = hlsl.emit_embedded_hlsli(w, offsets, model_id)
            embedded_hlsli.write_text(embedded_src, encoding="utf-8", newline="\n")
            # Verify round-trip
            w_rt = hlsl.parse_embedded_hlsli(embedded_src)
            assert np.array_equal(w_rt, w), f"Embedded round-trip failed for {model_id}"
            emb_includes = [out_dir, gen_dir, ROOT / "shaders"]
            if not force and (out_dir / "raisr_raw_embedded.dxil").exists():
                r_emb = {"name": "raisr_raw_embedded", "compiled": True,
                         "dxil_bytes": (out_dir / "raisr_raw_embedded.dxil").stat().st_size,
                         "dxil_sha256": sha256_file(out_dir / "raisr_raw_embedded.dxil"), "skipped": True}
            else:
                r_emb = compile_one(dxc, out_dir, "raisr_raw_embedded", "RAISR.hlsl",
                                    emb_includes, ["RAISR_MODE=0", "RAISR_WEIGHT_STORAGE=3"])
            results.append(r_emb)

    # ---- Phase 9 artifact suppression variants ----
    for mode in (suppression_modes or []):
        if mode == 0:
            continue  # mode=0 is raisr_raw; already compiled above
        pname = SUPPRESSION_NAMES.get(mode, f"sup{mode}")
        # Reference format (RGBA32F)
        results.append(compile(f"raisr_raw_{pname}", "RAISR.hlsl",
                               ["RAISR_MODE=0", f"RAISR_ARTIFACT_SUPPRESSION_MODE={mode}"]))
        # RGBA16F output
        results.append(compile(f"raisr_raw_{pname}_rgba16f", "RAISR.hlsl",
                               ["RAISR_MODE=0", f"RAISR_ARTIFACT_SUPPRESSION_MODE={mode}",
                                "RAISR_OUTPUT_FMT=1"],
                               ["-enable-16bit-types"]))
        # RGBA8 output
        results.append(compile(f"raisr_raw_{pname}_rgba8", "RAISR.hlsl",
                               ["RAISR_MODE=0", f"RAISR_ARTIFACT_SUPPRESSION_MODE={mode}",
                                "RAISR_OUTPUT_FMT=2"]))
        # R10G10B10A2 output
        results.append(compile(f"raisr_raw_{pname}_r10g10b10a2", "RAISR.hlsl",
                               ["RAISR_MODE=0", f"RAISR_ARTIFACT_SUPPRESSION_MODE={mode}",
                                "RAISR_OUTPUT_FMT=3"]))

    # Copy baseline DXILs from build/shaders/ so the EXE can use them with this model's shader_config.json
    build_shaders = ROOT / "build/shaders"
    baseline_names = [
        "baseline_nearest.dxil", "baseline_nearest_rgba16f.dxil", "baseline_nearest_rgba8.dxil",
        "baseline_bilinear.dxil", "baseline_bilinear_rgba16f.dxil", "baseline_bilinear_rgba8.dxil",
        "baseline_bicubic.dxil", "baseline_bicubic_rgba16f.dxil", "baseline_bicubic_rgba8.dxil",
    ]
    for bn in baseline_names:
        src = build_shaders / bn
        dst = out_dir / bn
        if src.exists() and (force or not dst.exists()):
            shutil.copy2(src, dst)
            results.append({"name": bn[:-5], "compiled": True, "dxil_bytes": dst.stat().st_size,
                            "dxil_sha256": sha256_file(dst), "copied": True})

    n_ok = sum(1 for r in results if r.get("compiled"))
    n_skip = sum(1 for r in results if r.get("skipped"))
    n_total = len(results)
    for r in results:
        status = "SKIP" if r.get("skipped") else ("OK" if r.get("compiled") else "FAIL")
        print(f"  [{status}] {r['name']}" + (f"  {r.get('dxil_bytes',0):>7} B  sha={r.get('dxil_sha256','')[:16]}..." if r.get("compiled") else
              ("" if r.get("skipped") else f"  {'; '.join(r.get('stderr',[])[-1:][:60][:1])}") ))

    return {
        "model_id": model_id,
        "model_fingerprint": model_fp,
        "weights_sha256": weights_sha,
        "weights_shape": weights_shape,
        "hash_count": hash_count,
        "taps": taps,
        "is_sparse": is_sparse,
        "can_cbv": can_cbv,
        "cbv_bytes": cbv_bytes,
        "is_single_hash": is_single_hash,
        "compiled": n_ok,
        "skipped": n_skip,
        "failed": n_total - n_ok,
        "total": n_total,
        "variants": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None,
                    help="Models to compile (default: all in models-root)")
    ap.add_argument("--models-root", type=Path, default=MODELS_ROOT,
                    help=f"Directory containing model subdirectories (default: {MODELS_ROOT})")
    ap.add_argument("--force", action="store_true", help="Recompile even if DXIL already exists")
    ap.add_argument("--suppression-modes", nargs="+", type=int, default=[],
                    help="Phase 9 suppression modes to compile (1=P1 2=P2 3=P3 4=P4 5=P5)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Output manifest path (default: <models-root>/compile_manifest.json)")
    a = ap.parse_args()

    models_root = a.models_root
    out_path = a.out or (models_root / "compile_manifest.json")

    if a.models is None:
        a.models = [d.name for d in sorted(models_root.iterdir()) if d.is_dir() and (d / "metadata.json").exists()]
    elif "all" in a.models:
        a.models = FROZEN_MODELS

    dxc = dxc_path()
    ver = dxc_version(dxc)
    print(f"DXC: {dxc}")
    print(f"Version: {ver}")
    print(f"Models root: {models_root}")

    manifest: dict = {"dxc": dxc, "dxc_version": ver, "models": {}}
    all_ok = True

    for mid in a.models:
        model_dir = models_root / mid
        if not model_dir.exists():
            print(f"\n[SKIP] {mid}: model directory not found at {model_dir}")
            continue
        print(f"\n=== {mid} ===")
        result = compile_model(mid, dxc, a.force, suppression_modes=a.suppression_modes,
                               models_root=models_root)
        manifest["models"][mid] = result
        if result["failed"] > 0:
            all_ok = False
            print(f"  FAIL: {result['failed']}/{result['total']} variants failed")
        else:
            print(f"  OK: {result['compiled']} compiled, {result['skipped']} skipped")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nManifest: {out_path}")

    total_fail = sum(r.get("failed", 0) for r in manifest["models"].values())
    total_compiled = sum(r.get("compiled", 0) for r in manifest["models"].values())
    total_skipped = sum(r.get("skipped", 0) for r in manifest["models"].values())
    print(f"Total: {total_compiled} compiled, {total_skipped} skipped, {total_fail} failed")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
