"""PIX GPU capture cross-check of representative 4K dispatches (needs PIX for Windows).

    uv run python -m tools.phase10_6_1.pix --run <dir>

Writes <run>/pix/capture.wpix, a C++ export of it, and summary.json: the ordered dispatches with their shader, group counts
and barriers, checked against the plan. PIX durations need the GUI (see the runbook).
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import numpy as np

from . import common as C
from .analyze import read_jsonl, sample_ms
from .bench import block, write_jobs

METHODS = ("bilinear", "j3_d1", "j9_d1", "fsr1_easu", "fsr1_easu_rcas")


def pixtool() -> Path | None:
    found = sorted(Path(r"C:\Program Files\Microsoft PIX").glob("*/pixtool.exe"))
    return found[-1] if found else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    run = ap.parse_args(argv).run.resolve()
    out = run / "pix"
    if out.exists():
        raise SystemExit(f"{out} already exists; use a fresh run directory")
    out.mkdir(parents=True)
    tool = pixtool()
    if tool is None:
        C.write_json(out / "summary.json", {"status": "BLOCKED", "missing": "PIX for Windows (pixtool.exe)"})
        return 0
    inp = out / "4K.npy"
    np.save(inp, C.ramp_rgb(*C.SIZES["4K"]))
    plan = [dict(block(m, "4K", 0, 3), warmup=1, iterations=3) for m in METHODS]
    write_jobs(out / "jobs.tsv", plan, {"4K": inp}, 0)
    # pixtool parses the raw Windows command line: the quotes must follow "=", so pass strings, not argv lists.
    capture = (f'"{tool}" launch "{C.exe("RaisrBenchmark")}" --working-directory="{out}" '
               f'--command-line="--jobs jobs.tsv --out native --pix" '
               f'programmatic-capture --until-exit save-capture "{out / "capture.wpix"}"')
    cpp = out / "cpp"
    export = f'"{tool}" open-capture "{out / "capture.wpix"}" export-to-cpp "{cpp}" --force'
    log = []
    for line in (capture, export):
        try:
            p = subprocess.run(line, capture_output=True, text=True, errors="replace", timeout=600)
        except subprocess.TimeoutExpired:
            log.append(line + "\nTIMEOUT")
            break
        log.append(line + f"\n{p.stdout}{p.stderr}\nexit={p.returncode}")
        if p.returncode:
            break
    (out / "pixtool.log").write_text("\n".join(log), encoding="utf-8")
    if not (cpp / "CreatePSOs.cpp").is_file():
        C.write_json(out / "summary.json", {"status": "BLOCKED", "missing": "PIX capture/export failed, see pix/pixtool.log"})
        print("PIX capture failed; see", out / "pixtool.log")
        return 0
    expected = [C.shader_dir("bilinear") / "baseline_bilinear.dxil", C.shader_dir("j3_d1") / "raisr_raw.dxil",
                C.shader_dir("j9_d1") / "raisr_raw.dxil", C.shader_dir("fsr1_easu") / "fsr1_easu.dxil",
                C.shader_dir("fsr1_easu") / "fsr1_rcas.dxil"]
    events = parse_export(cpp, {p.stat().st_size: p.relative_to(C.ROOT).as_posix() for p in expected})
    W, H = C.SIZES["4K"]
    raisr_dims, fsr_dims = [(W + 7) // 8, (H + 7) // 8, 1], [(2 * W + 7) // 8, (2 * H + 7) // 8, 1]
    # plan order, 1 warmup + 3 measured per method; EASU+RCAS alternates its two passes
    want = [(expected[0], raisr_dims)] * 4 + [(expected[1], raisr_dims)] * 4 + [(expected[2], raisr_dims)] * 4 \
        + [(expected[3], fsr_dims)] * 4 + [(expected[3], fsr_dims), (expected[4], fsr_dims)] * 4
    got = [(e["shader"], e["groups"]) for e in events]
    match = got == [(p.relative_to(C.ROOT).as_posix(), d) for p, d in want]
    native = {}
    for s in read_jsonl(out / "native" / "raw_samples.jsonl"):
        native.setdefault(s["method"], []).append(sample_ms(s))
    C.write_json(out / "summary.json", {
        "status": "STRUCTURE_VERIFIED" if match else "MISMATCH", "dispatches": events, "expected_dispatch_count": len(want),
        "shader_identity": "PSO bytecode length equals the DXIL file size (all five sizes are distinct)",
        "pix_durations": "PENDING: pixtool save-event-list reports 'No context' for this compute-only capture",
        "native_ms_in_captured_process": native})
    print(f"PIX: {len(events)} dispatches, match={match}")
    return 0


def parse_export(cpp: Path, sizes: dict[int, str]) -> list[dict]:
    """Ordered dispatches of an exported capture: shader (by bytecode size), group counts, barriers recorded before each."""
    psos = dict(re.findall(r"void CreateComputePipelineState_(\d+)\(\).*?cpsoDesc\.CS = [^\n]*?, (\d+) \};",
                           (cpp / "CreatePSOs.cpp").read_text(errors="replace"), re.S))
    out, current, barriers = [], {}, {}
    pattern = re.compile(r"GetCommandList\((\d+)\)->(SetPipelineState|Dispatch|ResourceBarrier)\(([^;]*)\);")
    for file in sorted(cpp.glob("CommandLists_*.cpp")):
        for cl, op, arg in pattern.findall(file.read_text(errors="replace")):
            if op == "SetPipelineState":
                current[cl] = re.search(r"\((\d+)\)", arg).group(1)
            elif op == "ResourceBarrier":
                barriers[cl] = barriers.get(cl, 0) + 1
            else:
                out.append({"command_list": int(cl), "shader": sizes.get(int(psos[current[cl]]), f"size {psos[current[cl]]}"),
                            "groups": [int(v) for v in arg.split(",")], "barrier_calls_before": barriers.pop(cl, 0)})
    return out


if __name__ == "__main__":
    raise SystemExit(main())
