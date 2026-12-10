"""Phase 8.5: output-format x diagnostic-workload timing matrix on the executable model (dense golden = J0-SHAPED STAND-IN, not J0).

Workloads (all write the complete HR image): WriteOnly, ReadAndReplicate, Nearest, Bilinear, Bicubic, FullRAISR(H0).
Not covered (recorded, not faked): FixedHashRAISR (needs a hash map binding in the benchmark path), RGBA16F/RGBA8 *input* formats (harness input is RGBA32F only).
Benchmarks run with the debug layer OFF; variant order rotates each repetition; spread > 10% => unstable.
Sanity stage: each diagnostic/baseline is run once through inference (RGBA32F) and its output checked for completeness (finite, expected value rule).
"""
from __future__ import annotations

import argparse, csv, importlib.util, json, statistics, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


g7 = _load("run_phase7_gpu", ROOT / "tools/run_phase7_gpu.py")
SUF = {"rgba32f": "", "rgba16f": "_rgba16f", "rgba8": "_rgba8"}
WL = {"WriteOnly": "diag_write_only", "ReadAndReplicate": "diag_read_replicate", "Nearest": "baseline_nearest", "Bilinear": "baseline_bilinear",
      "Bicubic": "baseline_bicubic", "FullRAISR_H0": "raisr_raw"}


def run(exe, model, sdir, adapter, args):
    p = subprocess.run([str(exe), "--model", str(model), "--shader-dir", str(sdir), *adapter, *args], capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=Path, default=ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe")
    ap.add_argument("--shader-dir", type=Path, default=ROOT / "build/shaders")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "tests/fixtures/phase3_golden/model")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8_5")
    ap.add_argument("--adapter-index", type=int, default=0)
    ap.add_argument("--workloads", default="constant,ramp,smooth_noise,zoneplate,white_noise")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--iterations", type=int, default=500); ap.add_argument("--repetitions", type=int, default=5)
    a = ap.parse_args()
    ad = ["--adapter-index", str(a.adapter_index)]
    w, h = map(int, a.size.split("x"))
    imgs = g7.make_workloads(w, h)
    tmp = a.out / "tmp"; tmp.mkdir(parents=True, exist_ok=True); (a.out / "diagnostics").mkdir(exist_ok=True); (a.out / "formats").mkdir(exist_ok=True)
    # --- sanity: completeness of every diagnostic output (RGBA32F, small image) ---
    small = g7.make_workloads(64, 48)["smooth_noise"]; sp = tmp / "small.npy"; np.save(sp, small)
    sanity = {}
    for wl, f in WL.items():
        o = tmp / f"{f}.npy"
        code, txt = run(a.exe, a.model_dir, a.shader_dir, ad, ["--input", str(sp), "--output", str(o), "--shader-file", f + ".dxil"])
        if code != 0: sanity[wl] = {"ok": False, "detail": txt[-200:]}; continue
        y = np.load(o).astype(np.float64)
        e = {"ok": bool(np.isfinite(y).all()), "shape": list(y.shape), "min": float(y.min()), "max": float(y.max()), "all_zero_pixels": int((y.reshape(-1, y.shape[-1])[:, :3].max(1) == 0).sum())}
        if wl == "Nearest": e["equals_replicated_input"] = bool(np.allclose(y, np.repeat(np.repeat(small, 2, 0), 2, 1)[..., :y.shape[-1]], atol=1e-6))
        sanity[wl] = e
    print("sanity", json.dumps(sanity)[:900])
    rows = []
    for wlname in a.workloads.split(","):
        ip = tmp / f"in_{wlname}.npy"; np.save(ip, imgs[wlname])
        for fmt in ("rgba32f", "rgba16f", "rgba8"):
            names = list(WL); runs = {n: [] for n in names}; extra = {n: [] for n in names}
            for rep in range(a.repetitions):
                for n in names[rep % len(names):] + names[:rep % len(names)]:
                    j = tmp / "b.json"
                    code, txt = run(a.exe, a.model_dir, a.shader_dir, ad, ["--benchmark", "--input", str(ip), "--output-format", fmt, "--shader-file", WL[n] + SUF[fmt] + ".dxil",
                                                                     "--warmup", str(a.warmup), "--iterations", str(a.iterations), "--json", str(j)])
                    if code != 0: raise SystemExit(f"{n}/{fmt}: {txt[-300:]}")
                    g = json.loads(j.read_text(encoding="utf-8"))["gpu_ms"]; runs[n].append(g["median"]); extra[n].append((g["min"], g["mean"], g["p95"], g["p99"], g["max"]))
            for n in names:
                m = statistics.median(runs[n]); sp_ = 100 * (max(runs[n]) - min(runs[n])) / m
                rows.append({"workload_content": wlname, "output_format": fmt, "shader": n, "median_ms": m, "min_ms": min(x[0] for x in extra[n]), "mean_ms": statistics.mean(x[1] for x in extra[n]),
                             "p95_ms": statistics.median(x[2] for x in extra[n]), "p99_ms": statistics.median(x[3] for x in extra[n]), "max_ms": max(x[4] for x in extra[n]),
                             "run_spread_pct": sp_, "stable": sp_ <= 10.0, "repetitions": a.repetitions, "debug_layer": False, "model": "golden stand-in (J0-shaped, not J0)"})
            print(wlname, fmt, {n: round(statistics.median(runs[n]), 3) for n in names}, flush=True)
    for d, name in ((a.out / "diagnostics", "workload_timings.csv"), ):
        with (d / name).open("w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    with (a.out / "formats/format_timings.csv").open("w", newline="", encoding="utf-8") as f:
        fr = [r for r in rows if r["shader"] == "FullRAISR_H0"]; wr = csv.DictWriter(f, fr[0].keys()); wr.writeheader(); wr.writerows(fr)
    (a.out / "diagnostics/sanity.json").write_text(json.dumps(sanity, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
