"""Compile the Phase 3 shader variants with DXC and inspect the generated DXIL (Phase 3 brief 34.1 - 34.3).

    uv run python tools/inspect_shader.py --model tests/fixtures/phase3_golden/model --output outputs/phase3/shaders [--dxc PATH]

Writes <output>/{reference,fixed_hash,debug}.{dxil,asm}, compilation_report.json (compiler version, shader model, entry, flags, defines, fingerprints,
instruction statistics per variant) and compiles the alternative hash layouts (12x3x2 compile-only, 24x3x3 when its export exists).
Statistics are counted from the DXC disassembly; they say nothing about hardware register allocation or the driver's final ISA.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import generate_shader_config as G  # noqa: E402

VARIANTS = [  # name, source, entry, defines, extra flags
    ("reference", "RAISR.hlsl", "CSMain", ["RAISR_MODE=0"], ["-O3"]),
    ("reference_nomad", "RAISR.hlsl", "CSMain", ["RAISR_MODE=0", "RAISR_ACCUM_MAD=0"], ["-O3"]),
    ("fixed_hash", "RAISR.hlsl", "CSMain", ["RAISR_MODE=1"], ["-O3"]),
    ("debug", "RAISR.hlsl", "CSMain", ["RAISR_MODE=2"], ["-O3"]),
    ("fixed_hash_debug", "RAISR.hlsl", "CSMain", ["RAISR_MODE=3"], ["-O3"]),
    ("reference_debugbuild", "RAISR.hlsl", "CSMain", ["RAISR_MODE=0"], ["-Od", "-Zi", "-Qembed_debug"]),
    ("probe_tensor", "RAISRProbe.hlsl", "CSProbeTensor", [], ["-O3"]),
    ("probe_feature", "RAISRProbe.hlsl", "CSProbeFeature", [], ["-O3"]),
]


def find_dxc(explicit: str | None) -> Path:
    # Windows SDK DXC must come before the VulkanSDK one (VulkanSDK dxil.dll 1.10 produces a PSVRuntimeInfoSize mismatch).
    winsdk = sorted(Path("C:/Program Files (x86)/Windows Kits/10/bin").glob("*/x64/dxc.exe"), reverse=True)
    cands = ([explicit] if explicit else []) + [str(p) for p in winsdk] + [shutil.which("dxc")]
    for c in cands:
        if c and Path(c).exists() and (Path(c).parent / "dxil.dll").exists():
            return Path(c)
    raise SystemExit("dxc.exe with dxil.dll not found (needed for signed DXIL); pass --dxc")


def stats(asm: str) -> dict:
    call = lambda pat: len(re.findall(r"= call [^\n]*" + pat, asm))
    body = asm.split("define void @", 1)[-1]
    return dict(
        instructions=len(re.findall(r"^\s+(?:%\w+ = |store |br |ret |call )", body, re.M)),
        texture_loads=call(r"@dx\.op\.textureLoad"),
        structured_buffer_loads=call(r"@dx\.op\.(?:bufferLoad|rawBufferLoad)"),
        texture_stores=len(re.findall(r"call void @dx\.op\.textureStore", asm)),
        buffer_stores=len(re.findall(r"call void @dx\.op\.(?:bufferStore|rawBufferStore)", asm)),
        fmad_intrinsics=call(r"@dx\.op\.tertiary\.f32\(i32 46"),
        fma_intrinsics=call(r"@dx\.op\.tertiary\.f64\(i32 47"),
        fmul=len(re.findall(r"= fmul ", asm)), fadd=len(re.findall(r"= fadd ", asm)), fdiv=len(re.findall(r"= fdiv ", asm)),
        fast_math_flagged_fmul_fadd=len(re.findall(r"= f(?:mul|add) fast ", asm)),
        sqrt=call(r"@dx\.op\.unary\.f32\(i32 24"), atan=call(r"@dx\.op\.unary\.f32\(i32 17"),
        local_alloca=len(re.findall(r"= alloca ", asm)), getelementptr=len(re.findall(r"= getelementptr ", asm)),
        branches=len(re.findall(r"^\s+br ", body, re.M)), loop_metadata=len(re.findall(r"llvm\.loop", asm)), phi_nodes=len(re.findall(r"= phi ", asm)))


def compile_one(dxc, cfg_dir, name, source, entry, defines, flags, out_dir):
    dxil, asm = out_dir / f"{name}.dxil", out_dir / f"{name}.asm"
    cmd = [str(dxc), "-T", "cs_6_2", "-E", entry, *flags, "-I", str(cfg_dir), "-I", str(ROOT / "shaders"), "-Fo", str(dxil), "-Fc", str(asm)]
    for d in defines:
        cmd += ["-D", d]
    cmd.append(str(ROOT / "shaders" / source))
    r = subprocess.run(cmd, capture_output=True, text=True)
    rec = dict(name=name, source=source, entry=entry, shader_model="cs_6_2", flags=flags, defines=defines, command=" ".join(cmd), returncode=r.returncode,
               diagnostics=(r.stdout + r.stderr).strip())
    if r.returncode == 0:
        rec.update(dxil_bytes=dxil.stat().st_size, dxil_sha256=hashlib.sha256(dxil.read_bytes()).hexdigest(), **stats(asm.read_text(errors="replace")))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--dxc")
    a = ap.parse_args(argv)
    dxc = find_dxc(a.dxc)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    ver = subprocess.run([str(dxc), "--version"], capture_output=True, text=True)
    version = (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout + ver.stderr).strip() else "unknown"
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "cfg"
        assert G.main(["--model", a.model, "--out", str(cfg)]) == 0
        spec = json.loads((cfg / "shader_config.json").read_text())
        report = dict(dxc=str(dxc), dxc_version=version, shader_model="cs_6_2", spec_fingerprint=spec["spec_fingerprint"], source_weights_sha256=spec["source_weights_sha256"],
                      native_16bit_types="not enabled (-enable-16bit-types absent)", fp_options="DXC default (IEEE FP32, fast-math flags on unqualified HLSL arithmetic; no 'precise')",
                      variants=[], alternative_hash_layouts=[])
        for v in VARIANTS:
            report["variants"].append(compile_one(dxc, cfg, *v, out))
        for tag, mdl, extra in (("12x3x2 (compile-only: bin count changed, thresholds of the 8x3x2 export)", a.model, ["--compile-only-bins", "12", "3", "2"]),
                                ("24x3x3 (Phase 2 export V3_g3_phase0_prior1e-3)", str(ROOT / "outputs/phase2/export/V3_g3_phase0_prior1e-3"), [])):
            if not Path(mdl, "metadata.json").exists():
                report["alternative_hash_layouts"].append(dict(layout=tag, status="NOT_EXECUTED (export absent)"))
                continue
            c2 = Path(tmp) / ("cfg_" + tag.split()[0])
            if G.main(["--model", mdl, "--out", str(c2), *extra]) != 0:
                report["alternative_hash_layouts"].append(dict(layout=tag, status="CONFIG_REJECTED"))
                continue
            rec = compile_one(dxc, c2, "alt_" + tag.split()[0], "RAISR.hlsl", "CSMain", ["RAISR_MODE=0"], ["-O3"], Path(tmp))
            report["alternative_hash_layouts"].append(dict(layout=tag, status="COMPILED" if rec["returncode"] == 0 else "FAILED", **{k: rec.get(k) for k in ("returncode", "dxil_bytes", "instructions", "diagnostics")}))
    (out / "compilation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    ok = all(v["returncode"] == 0 for v in report["variants"]) and all(x.get("status") in ("COMPILED",) or str(x.get("status")).startswith("NOT_EXECUTED") for x in report["alternative_hash_layouts"])
    ref = next(v for v in report["variants"] if v["name"] == "reference")
    print(f"{version}\nreference: {ref['instructions']} instr, {ref['texture_loads']} texture loads, {ref['structured_buffer_loads']} coefficient loads, {ref['fmad_intrinsics']} fmad, "
          f"{ref['sqrt']} sqrt, {ref['atan']} atan, {ref['local_alloca']} alloca, {ref['loop_metadata']} loops\nall variants compiled: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
