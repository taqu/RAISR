"""<run>/manifest.json: environment, toolchain, hashes, commands, run order and seed."""
from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
from pathlib import Path

from . import common as C

FSR1_COMMIT = "a21ffb8f6c13233ba336352bdff293894c706575"


def cmd(*argv: str) -> str:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, errors="replace", cwd=C.ROOT, timeout=60)
        return (p.stdout or p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"UNAVAILABLE: {exc}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    run = ap.parse_args(argv).run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    build = C.ROOT / "build-p1061-j10_r1"
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    compiler = next(iter(build.glob("CMakeFiles/*/CMakeCXXCompiler.cmake")), None)
    ctext = compiler.read_text(encoding="utf-8", errors="replace") if compiler else ""
    grab = lambda pat, text: (m.group(1) if (m := re.search(pat, text)) else "UNAVAILABLE")
    dxc = grab(r"dxc=(.+)", (build / "shaders" / "dxc_flags.txt").read_text(encoding="utf-8"))
    loaded = [C.shader_dir(m) / "raisr_raw.dxil" for m in C.MODELS] + [C.shader_dir(m) / "raisr_debug.dxil" for m in C.MODELS]
    loaded += [C.shader_dir(m) / f"baseline_{m}.dxil" for m in C.BASELINES]
    loaded += [C.shader_dir("fsr1_easu") / f"{n}.dxil" for n in ("fsr1_easu", "fsr1_rcas", "fsr1_ref_easu", "fsr1_ref_rcas")]
    files = [C.exe("RaisrBenchmark"), C.exe("Fsr1Reference")] + loaded
    for m in C.MODELS:
        files += [C.model_dir(m) / "metadata.json", C.model_dir(m) / "weights_fp32.bin", C.shader_dir(m) / "shader_config.json"]
    headers = C.ROOT / "build" / "third_party" / "fsr1"
    files += [headers / "ffx_a.h", headers / "ffx_fsr1.h"]
    status = cmd("git", "status", "--porcelain", "--untracked-files=all", "--", "CMakeLists.txt", "cmake", "shaders", "tests",
                 "tools", "runtime", "scripts")
    (run / "working_tree.diff").write_text(cmd("git", "diff", "HEAD", "--", "CMakeLists.txt", "cmake", "shaders", "tests",
                                               "tools", "runtime", "scripts"), encoding="utf-8")
    protocols = {}
    for p in ("legacy", "audited", "investigation"):
        f = run / p / "plan.json"
        if f.is_file():
            d = json.loads(f.read_text(encoding="utf-8"))
            protocols[p] = {k: d[k] for k in ("seed", "warmup", "iterations", "debug_layer", "competing_load", "commands", "input_sha256")}
            protocols[p]["run_order"] = [f"{b['method']}@{b['resolution']}#r{b['repetition']}/b{b['batch_size']}"
                                         + ("/empty" if b["empty_bracket"] else "") for b in d["blocks"]]
    C.write_json(run / "manifest.json", {
        "schema_version": "raisr-manifest/1", "run_id": run.name,
        "git": {"commit": cmd("git", "rev-parse", "HEAD"), "branch": cmd("git", "rev-parse", "--abbrev-ref", "HEAD"),
                "relevant_changes": status.splitlines(), "diff": "working_tree.diff"},
        "environment": {"os": platform.platform(), "python": platform.python_version(),
                        "gpu": cmd("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
                        "adapter": "see <protocol>/**/adapter.json"},
        "toolchain": {"cmake": cmd("cmake", "--version").splitlines()[0], "generator": grab(r"CMAKE_GENERATOR:INTERNAL=(.+)", cache),
                      "msvc": grab(r'CMAKE_CXX_COMPILER_VERSION "([^"]+)"', ctext),
                      "windows_sdk": grab(r"Windows Kits[/\\]10[/\\]bin[/\\]([\d.]+)", dxc), "dxc": dxc, "dxc_version": cmd(dxc, "--version"),
                      "shader_flags": "-T cs_6_2 -O3 (FSR1: -HV 2018)", "config": "Release", "fsr1_upstream_commit": FSR1_COMMIT},
        "sha256": {f.relative_to(C.ROOT).as_posix(): C.sha256(f) for f in files if f.is_file()},
        "missing_files": [str(f) for f in files if not f.is_file()],
        "protocols": protocols,
    })
    print(f"manifest -> {run / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
