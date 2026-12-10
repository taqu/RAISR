"""Compile the Phase 7 coefficient-storage variants with DXC and inspect the result.  COMPILE-ONLY: nothing here executes on a device.

For every (shape, storage, shader) combination this records: compile success (exit code, stderr), DXIL size, SHA-256, the disassembly's
declared resource bindings, and the number of structured/raw buffer loads, constant-buffer loads and texture loads.  Whether embedded
FP32 constants become immediate operands is NOT assumed: the disassembly is inspected for remaining constant-data accesses.

Shapes (compile configuration only; derived from the golden 8x3x2 5x5 export's shader configuration with bin counts / taps overridden):

    J0-like  s25 dense 5x5, 48 hashes        J3-like  d13 sparse, 48 hashes       J7-like  d13 sparse, 8 hashes
    J9-like  d13 sparse, 1 hash              J10-like s9  dense 3x3, 1 hash

These reproduce the SHAPES of the retained models.  The embedded variants need coefficient values: the frozen J9/J10 tables are used when
``--frozen-root`` has them, otherwise a SYNTHETIC deterministic table is used and the result is labelled ``synthetic_coefficients``.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.phase7 import hlsl, identity, response  # noqa: E402
from raisr.polyphase.kernel_support import get_kernel  # noqa: E402

SHAPES = {  # id -> (kernel, filter_size, angle, strength, coherence, sparse)
    "J0": ("s25", 5, 8, 3, 2, False), "J3": ("d13", 5, 8, 3, 2, True), "J7": ("d13", 5, 8, 1, 1, True),
    "J9": ("d13", 5, 1, 1, 1, True), "J10": ("s9", 3, 1, 1, 1, False),
}


def offsets_for(kernel: str, fs: int):
    return response.dense_offsets(fs) if kernel in ("s25", "s9") else [tuple(o) for o in get_kernel(kernel).offsets]


def make_config(base: str, kernel: str, fs: int, a: int, s: int, c: int, sparse: bool) -> str:
    """Rewrite the generated golden configuration for another model SHAPE (thresholds only need to be well-formed for compilation)."""
    t = base
    taps = len(offsets_for(kernel, fs))
    rep = {"RAISR_FILTER_SIZE": fs, "RAISR_FILTER_RADIUS": fs // 2, "RAISR_FILTER_TAPS": taps, "RAISR_ANGLE_BINS": a, "RAISR_STRENGTH_BINS": s, "RAISR_COHERENCE_BINS": c}
    for k, v in rep.items():
        t, n = re.subn(rf"(#define {k}\s+)\S+", rf"\g<1>{v}", t)
        assert n == 1, k
    thr_s = "{ 0.000559740001f, 0.00480165938f }" if s == 3 else "{ 0.0f }"
    thr_c = "{ 0.756091893f }" if c == 2 else "{ 0.0f }"
    t = re.sub(r"static const float RAISR_STRENGTH_THRESHOLDS\[\d+\] = \{[^}]*\};", f"static const float RAISR_STRENGTH_THRESHOLDS[{max(s - 1, 1)}] = {thr_s};", t)
    t = re.sub(r"static const float RAISR_COHERENCE_THRESHOLDS\[\d+\] = \{[^}]*\};", f"static const float RAISR_COHERENCE_THRESHOLDS[{max(c - 1, 1)}] = {thr_c};", t)
    if sparse:
        offs = offsets_for(kernel, fs)
        table = ", ".join(f"int2({dx}, {dy})" for dx, dy in offs)
        t = t.rstrip()
        assert t.endswith("#endif")
        # RAISRSparseFilter.hlsli tests `#ifndef RAISR_TAP_OFFSETS`, so the table must be reachable through a MACRO of that name.
        t = t[: -len("#endif")] + (f"\n#define RAISR_SPARSE 1\nstatic const int2 RAISR_TAP_OFFSET_TABLE[{len(offs)}] = {{ {table} }};\n"
                                   "#define RAISR_TAP_OFFSETS RAISR_TAP_OFFSET_TABLE\n\n#endif\n")
    return t


def dxc_path() -> str:
    # Prefer the Windows SDK DXC over the VulkanSDK one; the VulkanSDK dxil.dll 1.10
    # produces a PSVRuntimeInfoSize mismatch that fails DXIL validation.
    winsdk = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe"
    if Path(winsdk).exists():
        return winsdk
    return "dxc"


def compile_one(out: Path, name: str, source: str, defines: list[str], incs: list[Path], entry: str = "CSMain") -> dict:
    dxil, asm = out / f"{name}.dxil", out / f"{name}.asm"
    cmd = [dxc_path(), "-T", "cs_6_2", "-E", entry, "-O3", *sum([["-D", d] for d in defines], []),
           *sum([["-I", str(i)] for i in incs], []), "-Fo", str(dxil), "-Fc", str(asm), str(ROOT / "shaders" / source)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    r = {"name": name, "source": source, "defines": defines, "exit_code": p.returncode, "compiled": p.returncode == 0 and dxil.exists()}
    if not r["compiled"]:
        r["stderr_tail"] = (p.stderr or p.stdout).strip().splitlines()[-6:]
        return r
    text = asm.read_text(encoding="utf-8", errors="replace")
    r["dxil_bytes"] = dxil.stat().st_size
    r["dxil_sha256"] = identity.file_fingerprint(dxil)
    r["resource_bindings"] = [l.strip("; ").rstrip() for l in text.splitlines() if re.match(r";\s+\w+\s+(texture|cbuffer|UAV)\s", l)]
    r["buffer_loads"] = len(re.findall(r"@dx\.op\.(?:buffer|rawBuffer)Load", text))
    r["cbuffer_loads"] = len(re.findall(r"@dx\.op\.cbufferLoad", text))
    r["texture_loads"] = len(re.findall(r"@dx\.op\.textureLoad", text))
    r["internal_constant_data"] = len(re.findall(r"internal (?:unnamed_addr )?constant", text))
    r["instruction_count_approx"] = len(re.findall(r"^\s+%\S+ = |^\s+call void", text, flags=re.M))
    r["has_weight_resource"] = bool(re.search(r"\b(FilterWeights|PackedFilterWeights|RAISRWeights)\b", " ".join(r["resource_bindings"])))
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-config", type=Path, default=ROOT / "shaders/generated/RAISRModelConfig.hlsli")
    ap.add_argument("--frozen-root", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase7/compile")
    ap.add_argument("--shared", default="1,2,4", help="Phase 6 groupshared variants to compile with packed weights (empty to skip)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    base = a.base_config.read_text(encoding="utf-8")
    results = []
    for mid, (kernel, fs, ab, sb, cb, sparse) in SHAPES.items():
        offs = offsets_for(kernel, fs)
        cfg_dir = a.out / f"cfg_{mid}"
        cfg_dir.mkdir(exist_ok=True)
        (cfg_dir / "RAISRModelConfig.hlsli").write_text(make_config(base, kernel, fs, ab, sb, cb, sparse), encoding="utf-8", newline="\n")
        hashes = ab * sb * cb
        storages = [0, 1] + ([2] if hashes * len(offs) * 16 <= 65536 else []) + ([3] if hashes == 1 else [])
        embedded_note = None
        if 3 in storages:
            if a.frozen_root and (a.frozen_root / mid / "weights.npy").is_file():
                w = np.load(a.frozen_root / mid / "weights.npy").astype(np.float32)
                embedded_note = "frozen_coefficients"
            else:
                w = np.random.default_rng(77).normal(0, 0.2, (1, len(offs), 4)).astype(np.float32)
                embedded_note = "synthetic_coefficients(compile-only)"
            (cfg_dir / "RAISREmbeddedWeights.hlsli").write_text(hlsl.emit_embedded_hlsli(w, offs, mid), encoding="utf-8", newline="\n")
            rt = hlsl.parse_embedded_hlsli((cfg_dir / "RAISREmbeddedWeights.hlsli").read_text(encoding="utf-8"))
            assert np.array_equal(rt, w), "embedded round trip failed"
        for st in storages:
            d = ["RAISR_MODE=0", f"RAISR_WEIGHT_STORAGE={st}"]
            r = compile_one(a.out, f"{mid}_raw_storage{st}", "RAISR.hlsl", d, [cfg_dir, ROOT / "shaders"])
            r.update(model_shape=mid, kernel=kernel, hash_count=hashes, taps=len(offs), storage=st, sparse=sparse,
                     **({"coefficient_provenance": embedded_note} if st == 3 else {}))
            results.append(r)
            print(f"{r['name']:<24} {'OK ' if r['compiled'] else 'FAIL'} " + (f"{r['dxil_bytes']:>7} B  buf_loads={r['buffer_loads']:>3} cbuf_loads={r['cbuffer_loads']:>3} weight_resource={r['has_weight_resource']}" if r["compiled"] else " ".join(r.get("stderr_tail", [])[-1:])))
        if a.shared:
            for v in a.shared.split(","):
                for st in (0, 1):
                    r = compile_one(a.out, f"{mid}_shared{v}_storage{st}", "RAISRShared.hlsl", ["RAISR_MODE=0", f"RAISR_SHARED_VARIANT={v}", f"RAISR_WEIGHT_STORAGE={st}"],
                                    [cfg_dir, ROOT / "shaders"])
                    r.update(model_shape=mid, kernel=kernel, hash_count=hashes, taps=len(offs), storage=st, sparse=sparse, shared_variant=int(v))
                    results.append(r)
                    print(f"{r['name']:<24} {'OK ' if r['compiled'] else 'FAIL'} " + (f"{r['dxil_bytes']:>7} B" if r["compiled"] else " ".join(r.get("stderr_tail", [])[-1:])))
    ok = sum(r["compiled"] for r in results)
    summary = {"compiled": ok, "failed": len(results) - ok, "total": len(results), "scope": "compile-only; no device execution", "results": results}
    (a.out / "compile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"compiled {ok}/{len(results)}")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
