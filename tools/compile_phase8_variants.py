"""Compile Phase 8 hash variants (H0-H5) with DXC and inspect the DXIL.  COMPILE-ONLY: no device execution.

Configurations are the Phase 7 shape configs (J0/J3/J7/J9/J10-like) built from the golden export's generated shader configuration; their
THRESHOLDS are the golden model's (compile-only; NOT trained J-model thresholds).  For each (shape, variant) both the full reconstruction
shader (RAISR.hlsl, raw mode) and the tensor-only diagnostic (Phase8TensorClassify.hlsl) are compiled; selected Phase 6 shared variants
are compiled with H0/H4 to show the hash stage plugs into them.

DXIL operation counts come from the DXC disassembly (not driver ISA, not measured performance).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.phase8.shader_config import render_hash_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("compile_phase7_variants", ROOT / "tools/compile_phase7_variants.py")
p7 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p7)

UNARY = {17: "atan", 24: "sqrt", 25: "rsqrt", 6: "fabs", 21: "exp", 22: "log", 12: "cos", 13: "sin"}


def inspect(asm: str) -> dict:
    ops = {name: len(re.findall(rf"@dx\.op\.unary\.f32\(i32 {code},", asm)) for code, name in UNARY.items()}
    return dict(atan=ops["atan"], sqrt=ops["sqrt"], rsqrt=ops["rsqrt"], transcendental_other=ops["exp"] + ops["log"] + ops["cos"] + ops["sin"],
                fdiv=len(re.findall(r"= fdiv ", asm)), fmul=len(re.findall(r"= fmul ", asm)), fmad=len(re.findall(r"@dx\.op\.tertiary\.f32\(i32 46,", asm)),
                fcmp=len(re.findall(r"= fcmp ", asm)), select=len(re.findall(r"= select ", asm)), branches=len(re.findall(r"\bbr i1 ", asm)),
                texture_loads=len(re.findall(r"@dx\.op\.textureLoad", asm)), buffer_loads=len(re.findall(r"@dx\.op\.(?:buffer|rawBuffer)Load", asm)),
                cbuffer_loads=len(re.findall(r"@dx\.op\.cbufferLoad", asm)),
                instructions=len(re.findall(r"^\s+%\S+ = |^\s+call void", asm, flags=re.M)))


def compile_inspect(out: Path, name: str, source: str, defines: list, incs: list, entry: str = "CSMain") -> dict:
    r = p7.compile_one(out, name, source, defines, incs, entry)
    if r["compiled"]:
        r["dxil_ops"] = inspect((out / f"{name}.asm").read_text(encoding="utf-8", errors="replace"))
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-config", type=Path, default=ROOT / "shaders/generated/RAISRModelConfig.hlsli")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8/shader_compilation")
    ap.add_argument("--shared", default="1,4")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.base_config.read_text(encoding="utf-8")
    golden_tau = [0.7560918801604306]          # the golden model's original coherence threshold (compile-only)
    results = []
    for mid, (kernel, fs, ab, sb, cb, sparse) in p7.SHAPES.items():
        cfg = a.out / f"cfg_{mid}"
        cfg.mkdir(exist_ok=True)
        (cfg / "RAISRModelConfig.hlsli").write_text(p7.make_config(base, kernel, fs, ab, sb, cb, sparse), encoding="utf-8", newline="\n")
        text, meta = render_hash_config(golden_tau if cb == 2 else [], source=f"compile-only shape config {mid} (golden thresholds; not trained J-model thresholds)")
        (cfg / "RAISRHashConfig.hlsli").write_text(text, encoding="utf-8", newline="\n")
        adaptive = ab * sb * cb > 1
        variants = [0] + ([1, 2, 3, 4] if adaptive and ab == 8 else []) + ([5] if ab == 8 and sb == 1 and cb == 1 else [])
        incs = [cfg, ROOT / "shaders"]
        for v in variants:
            for src, tag, extra in (("RAISR.hlsl", "raw", ["RAISR_MODE=0"]), ("Phase8TensorClassify.hlsl", "tensor", [])):
                r = compile_inspect(a.out, f"{mid}_H{v}_{tag}", src, [*extra, f"RAISR_HASH_VARIANT={v}"], incs)
                r.update(model_shape=mid, hash_variant=f"H{v}", stage=tag, config_sha256=meta["config_sha256"])
                results.append(r)
                o = r.get("dxil_ops", {})
                print(f"{r['name']:<18} {'OK ' if r['compiled'] else 'FAIL'} " + (f"{r['dxil_bytes']:>7} B atan={o['atan']} sqrt={o['sqrt']} fdiv={o['fdiv']} br={o['branches']} sel={o['select']} instr={o['instructions']}" if r["compiled"] else " ".join(r.get("stderr_tail", [])[-2:])))
        if adaptive and a.shared:
            for sv in a.shared.split(","):
                for v in ([0, 4] if ab == 8 and sb > 1 else [0] + ([5] if ab == 8 else [])):
                    r = compile_inspect(a.out, f"{mid}_shared{sv}_H{v}", "RAISRShared.hlsl", ["RAISR_MODE=0", f"RAISR_SHARED_VARIANT={sv}", f"RAISR_HASH_VARIANT={v}"], incs)
                    r.update(model_shape=mid, hash_variant=f"H{v}", stage="shared", shared_variant=int(sv))
                    results.append(r)
                    print(f"{r['name']:<18} {'OK ' if r['compiled'] else 'FAIL'} " + (f"{r['dxil_bytes']:>7} B atan={r['dxil_ops']['atan']} sqrt={r['dxil_ops']['sqrt']}" if r["compiled"] else " ".join(r.get("stderr_tail", [])[-2:])))
    ok = sum(r["compiled"] for r in results)
    summary = {"compiled": ok, "failed": len(results) - ok, "total": len(results), "scope": "compile-only; DXIL counts are compiler output, not hardware measurements", "results": results}
    (a.out / "compilation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"compiled {ok}/{len(results)}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
