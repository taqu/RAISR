"""Disassemble and check every DXIL the benchmark loads; writes <run>/shader_audit.md and <run>/shaders/*.asm.

    uv run python -m tools.phase10_6_1.shader_audit --run <dir>

Exit 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from . import common as C


def dxc_path() -> Path:
    cache = (C.ROOT / "build-p1061-j10_r1" / "shaders" / "dxc_flags.txt").read_text(encoding="utf-8")
    return Path(cache.split("dxc=", 1)[1].splitlines()[0])


def disassemble(dxil: Path) -> str:
    p = subprocess.run([str(dxc_path()), "-dumpbin", str(dxil)], capture_output=True, text=True, errors="replace")
    if p.returncode:
        raise SystemExit(f"dxc -dumpbin failed for {dxil}: {p.stderr}")
    return p.stdout


def summarise(asm: str) -> dict:
    calls = lambda op: len(re.findall(rf"= call [^\n]*@dx\.op\.{op}\.|^\s*call void @dx\.op\.{op}\.", asm, re.M))
    binds = re.findall(r"^; (\S+)\s+(cbuffer|texture|sampler|UAV)\s+\S+\s+\S+\s+\S+\s+([a-z]+\d+)\s+\d+\s*$", asm, re.M)
    threads = re.search(r"NumThreads=\((\d+),(\d+),(\d+)\)", asm)
    return {"texture_loads": calls("textureLoad"), "texture_gathers": calls("textureGather"),
            "buffer_loads": calls("rawBufferLoad") + calls("bufferLoad"), "texture_stores": calls("textureStore"),
            "atan_calls": len(re.findall(r"@dx\.op\.unary\.f32\(i32 17,", asm)),
            "num_threads": [int(v) for v in threads.groups()] if threads else None,
            "bindings": {f"{reg}": name for name, _, reg in binds}}


def expected_raisr(method: str) -> dict:
    size, taps, bins = C.EXPECTED_SUPPORT[method]
    # unique LR texels: the filter support, the 3x3 chroma patch and (adaptive) the radius-2 gradient cross of the 3x3 tensor
    meta = json.loads((C.model_dir(method) / "metadata.json").read_text(encoding="utf-8"))
    r = size // 2
    support = set(zip(meta.get("tap_offsets_x", []), meta.get("tap_offsets_y", []))) or \
        {(x, y) for x in range(-r, r + 1) for y in range(-r, r + 1)}
    texels = support | {(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)}
    if bins > 1:
        texels |= {(x + dx, y + dy) for x in (-1, 0, 1) for y in (-1, 0, 1) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
    return {"texture_loads": len(texels), "buffer_loads": taps, "texture_stores": 4, "classification": bins > 1}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    run = ap.parse_args(argv).run.resolve()
    asm_dir = run / "shaders"
    asm_dir.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, str, bool, str]] = []
    rows = []

    def check(method, name, ok, detail):
        checks.append((method, name, bool(ok), str(detail)))

    targets = [(m, C.shader_dir(m) / "raisr_raw.dxil") for m in C.MODELS]
    targets += [(m, C.shader_dir(m) / f"baseline_{m}.dxil") for m in C.BASELINES]
    targets += [(n, C.shader_dir("fsr1_easu") / f"{n}.dxil") for n in ("fsr1_easu", "fsr1_rcas", "fsr1_ref_easu", "fsr1_ref_rcas")]
    for name, dxil in targets:
        asm = disassemble(dxil)
        (asm_dir / f"{name}.asm").write_text(asm, encoding="utf-8")
        s = summarise(asm)
        rows.append((name, dxil.relative_to(C.ROOT).as_posix(), C.sha256(dxil), s))
        if name in C.MODELS:
            e = expected_raisr(name)
            for k in ("texture_loads", "buffer_loads", "texture_stores"):
                check(name, k, s[k] == e[k], f"{s[k]} (expected {e[k]})")
            check(name, "classification", (s["atan_calls"] > 0) == e["classification"], f"atan calls {s['atan_calls']}")
            check(name, "bindings", {"cb0", "t0", "t1", "u0"} <= set(s["bindings"]), s["bindings"])
            check(name, "num_threads", s["num_threads"] == [8, 8, 1], s["num_threads"])
            size, taps, bins = C.EXPECTED_SUPPORT[name]
            meta = json.loads((C.model_dir(name) / "metadata.json").read_text(encoding="utf-8"))
            cfg = json.loads((C.shader_dir(name) / "shader_config.json").read_text(encoding="utf-8"))
            spec = cfg["spec"]
            check(name, "export_matches_brief", (meta["filter_size"], meta.get("active_tap_count", meta["filter_size"] ** 2),
                                                 meta["hash_count"]) == (size, taps, bins), "support/taps/bins")
            check(name, "weights_sha256", C.sha256(C.model_dir(name) / meta["weights_file"]) == meta["weights_sha256"]
                  == cfg["source_weights_sha256"], meta["weights_sha256"][:16])
            f = meta["features"]
            import numpy as np
            same = all([float(np.float32(a)) for a in f[k]] == spec[k] for k in ("strength_thresholds", "coherence_thresholds"))
            check(name, "thresholds", same, "model thresholds == compiled thresholds (FP32)")
            check(name, "tap_order", spec.get("tap_offsets_x") == meta.get("tap_offsets_x")
                  and spec.get("tap_offsets_y") == meta.get("tap_offsets_y"), "sparse offsets and order")
            check(name, "phase_and_stride", spec["phase_count"] == 4 and spec["coefficient_layout"] == "[hash][tap][phase]", "float4 per (hash, tap)")
        elif name in C.BASELINES:
            check(name, "no_weight_reads", s["buffer_loads"] == 0, s["buffer_loads"])
            check(name, "integer_loads_not_sampler", s["texture_loads"] > 0 and s["texture_gathers"] == 0, f"{s['texture_loads']} Load, 0 sample/gather")
            check(name, "output_writes", s["texture_stores"] == 4, s["texture_stores"])

    # disposable negative test: a mismatched model / shader pair must be rejected at load time
    bad = []
    for model, shader in (("j3_r1", "j3_d1"), ("j9_d1", "j3_d1"), ("j10_r1", "j9_d1")):
        jobs = run / "shaders" / f"mismatch_{model}_on_{shader}.tsv"
        jobs.write_text("\t".join(["method", model, "raisr", str(C.shader_dir(shader)), str(C.model_dir(model))]) + "\n", encoding="utf-8")
        p = subprocess.run([str(C.exe("RaisrBenchmark")), "--jobs", str(jobs), "--out", str(run / "shaders" / "mismatch_out")],
                           capture_output=True, text=True, errors="replace")
        check(model, f"rejects_{shader}_shader", p.returncode == 1, p.stderr.strip()[-200:])

    failed = [c for c in checks if not c[2]]
    md = ["# Shader audit\n", f"DXC: `{dxc_path()}`. Flags: `-T cs_6_2 -O3` (FSR1 adds `-HV 2018`); see `cmake/RaisrShaders.cmake`.\n",
          f"**{len(checks) - len(failed)}/{len(checks)} checks passed.**\n", "## Method to DXIL\n",
          "| shader | DXIL | SHA-256 | texture loads | gathers | weight loads | stores | atan | numthreads | bindings |", "|" + "---|" * 10]
    for name, path, digest, s in rows:
        md.append(f"| {name} | `{path}` | `{digest[:16]}` | {s['texture_loads']} | {s['texture_gathers']} | {s['buffer_loads']} | "
                  f"{s['texture_stores']} | {s['atan_calls']} | {s['num_threads']} | {', '.join(f'{k}={v}' for k, v in sorted(s['bindings'].items()))} |")
    md += ["\n## Checks\n", "| method | check | result | detail |", "|---|---|---|---|"]
    md += [f"| {m} | {n} | {'PASS' if ok else 'FAIL'} | {d.replace('|', '/').replace(chr(10), ' ')} |" for m, n, ok, d in checks]
    md += ["\n## Dispatch dimensions\n",
           "RAISR and baselines: one thread per LR pixel, `ceil(LR/8)` groups; FSR1: `ceil(HR/8)` groups of 64 threads. "
           "Odd-size coverage is exercised by the `odd_37x29` numerical case. Single-bin models (j10_r1, j9_d1) fold "
           "classification away (no atan). Execution of the intended specialization is confirmed by the numerical "
           "comparison and the discrimination matrix in `numerical_validation.json`.\n"]
    notes = run / "shader_notes.md"
    if notes.is_file():
        md.append(notes.read_text(encoding="utf-8"))
    C.write_atomic(run / "shader_audit.md", "\n".join(md) + "\n")
    print(f"shader audit: {len(checks) - len(failed)}/{len(checks)} passed")
    for c in failed:
        print("  FAIL", c)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
