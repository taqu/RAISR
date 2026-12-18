"""Stage 9.9 — GPU Performance Benchmark for Artifact Suppression Variants.

Extends the Phase 8.5 benchmark infrastructure to measure suppression overhead
for the retained candidates (P0, P1, P4_range, P5_p1_bilin) at three resolutions.

Outputs:
    outputs/phase9/hardware/<workstation>/<adapter_id>/
        suppression_timings.csv
        suppression_overhead.json

Usage:
    uv run python tools/benchmark_phase9.py [--models J9 J10] [--adapter-index 0]
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from raisr.phase9.synthetic import generate_phase9_suite

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"
MODELS = ["J0", "J3", "J7", "J9", "J10"]

# Resolutions: (lr_w, lr_h, hr_w, hr_h)
RESOLUTIONS = [
    (960, 540, 1920, 1080),
    (1280, 720, 2560, 1440),
    (1920, 1080, 3840, 2160),
]

# Retained suppression variants: (name, dxil_name)
SUPPRESSION_VARIANTS = [
    ("P0_baseline",   "raisr_raw"),
    ("P1",            "raisr_raw_p1"),
    ("P4_range",      "raisr_raw_p4"),
    ("P5_p1_bilin",   "raisr_raw_p5"),
]

# Content workloads: (name, function(h, w) -> ndarray)
WORKLOAD_NAMES = ["smooth_noise", "white_noise", "const_mid", "step_h"]


def _make_workload(name: str, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    if name == "smooth_noise":
        from scipy.ndimage import gaussian_filter
        raw = rng.random((h, w, 3), dtype=np.float32)
        return gaussian_filter(raw, sigma=(4, 4, 0)).astype(np.float32)
    if name == "white_noise":
        return rng.random((h, w, 3), dtype=np.float32).astype(np.float32)
    if name == "const_mid":
        return np.full((h, w, 3), 0.5, dtype=np.float32)
    if name == "step_h":
        img = np.zeros((h, w, 3), dtype=np.float32)
        img[h // 2:] = 1.0
        return img
    return rng.random((h, w, 3), dtype=np.float32).astype(np.float32)


def _query_adapter(adapter: int) -> dict:
    cmd = [str(EXE), "--query-adapter", "--adapter-index", str(adapter)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if p.returncode == 0:
        try:
            return json.loads(p.stdout)
        except json.JSONDecodeError:
            pass
    return {"adapter_index": adapter, "description": "unknown"}


def bench_one(model_dir: Path, shader_dir: Path, dxil_name: str, out_fmt: str,
              input_npy: Path, warmup: int, iters: int, adapter: int,
              json_out: Path) -> dict | None:
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--benchmark",
        "--input", str(input_npy),
        "--output-format", out_fmt,
        "--warmup", str(warmup),
        "--iterations", str(iters),
        "--adapter-index", str(adapter),
        "--mode", "raw", "--weights", "fp32",
        "--shader-file", dxil_name,
        "--json", str(json_out),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or not json_out.exists():
        return None
    info = json.loads(json_out.read_text(encoding="utf-8"))
    return info.get("gpu_ms")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--adapter-index", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--workstation-id", default=platform.node())
    ap.add_argument("--out-base", type=Path, default=ROOT / "outputs/phase9/hardware")
    a = ap.parse_args(argv)

    if not EXE.exists():
        print(f"ERROR: GPU test EXE not found: {EXE}", file=sys.stderr)
        print("Build first: cmake --build build --config Release --target raisr_gpu_test", file=sys.stderr)
        return 1

    # Identify adapter
    adapter_info = _query_adapter(a.adapter_index)
    adapter_id = adapter_info.get("description", "unknown").replace(" ", "_")[:32]
    out_dir = a.out_base / a.workstation_id / adapter_id / "phase9_suppression"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}")
    print(f"Adapter: {adapter_info.get('description', 'unknown')}")

    all_rows: list[dict] = []

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)

        for mid in a.models:
            model_dir = MODELS_ROOT / mid
            if not model_dir.exists():
                print(f"[SKIP] {mid}: model directory not found")
                continue
            shader_dir = model_dir / "shader_built"
            print(f"\n=== {mid} ===")

            for lr_w, lr_h, hr_w, hr_h in RESOLUTIONS:
                res_tag = f"{hr_w}x{hr_h}"
                for wl_name in WORKLOAD_NAMES:
                    # Generate LR workload
                    wl_lr = _make_workload(wl_name, lr_h, lr_w)
                    input_npy = tmp / f"input_{mid}_{res_tag}_{wl_name}.npy"
                    np.save(input_npy, wl_lr)

                    p0_median = None
                    for var_name, dxil_base in SUPPRESSION_VARIANTS:
                        dxil_name = f"{dxil_base}.dxil"
                        if not (shader_dir / dxil_name).exists():
                            print(f"  [SKIP] {var_name}: {dxil_name} missing")
                            continue

                        json_out = tmp / "bench.json"
                        medians = []
                        for _rep in range(a.repetitions):
                            if json_out.exists():
                                json_out.unlink()
                            g = bench_one(model_dir, shader_dir, dxil_name, "rgba32f",
                                          input_npy, a.warmup, a.iterations, a.adapter_index, json_out)
                            if g is None:
                                break
                            medians.append(g["median"])

                        if len(medians) < a.repetitions:
                            print(f"  [FAIL] {mid}/{var_name}/{res_tag}: bench failed")
                            continue

                        med = statistics.median(medians)
                        spread = 100 * (max(medians) - min(medians)) / med if med > 0 else 0

                        if var_name == "P0_baseline":
                            p0_median = med

                        overhead_ms = round(med - p0_median, 4) if p0_median is not None else None
                        overhead_ratio = round(med / p0_median, 4) if p0_median is not None and p0_median > 0 else None

                        row = {
                            "model_id": mid,
                            "suppression": var_name,
                            "resolution": res_tag,
                            "lr_resolution": f"{lr_w}x{lr_h}",
                            "content": wl_name,
                            "output_format": "rgba32f",
                            "median_ms": round(med, 4),
                            "spread_pct": round(spread, 2),
                            "stable": spread <= 10.0,
                            "overhead_ms": overhead_ms,
                            "overhead_ratio": overhead_ratio,
                            "reps": a.repetitions,
                            "warmup": a.warmup,
                            "iterations": a.iterations,
                            "adapter": adapter_info.get("description", "unknown"),
                        }
                        all_rows.append(row)
                        print(f"  {mid}/{var_name}/{res_tag}/{wl_name}: {med:.3f}ms "
                              f"overhead={overhead_ms:+.3f}ms" if overhead_ms is not None
                              else f"  {mid}/{var_name}/{res_tag}/{wl_name}: {med:.3f}ms")

    # Write CSV
    if all_rows:
        fieldnames = list(all_rows[0].keys())
        csv_path = out_dir / "suppression_timings.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for row in all_rows:
                w.writerow(row)
        print(f"\nWritten: {csv_path}")

    # Overhead summary
    overhead: dict = {}
    for mid in a.models:
        overhead[mid] = {}
        for var_name, _ in SUPPRESSION_VARIANTS:
            if var_name == "P0_baseline":
                continue
            var_rows = [r for r in all_rows if r["model_id"] == mid and r["suppression"] == var_name
                        and r.get("overhead_ratio") is not None]
            if var_rows:
                ratios = [r["overhead_ratio"] for r in var_rows]
                overhead_ms_vals = [r["overhead_ms"] for r in var_rows if r["overhead_ms"] is not None]
                overhead[mid][var_name] = {
                    "overhead_ratio_mean": round(float(np.mean(ratios)), 4),
                    "overhead_ratio_max": round(float(np.max(ratios)), 4),
                    "overhead_ms_mean": round(float(np.mean(overhead_ms_vals)), 4) if overhead_ms_vals else None,
                    "within_5pct_target": float(np.mean(ratios)) <= 1.05,
                    "n": len(var_rows),
                }

    result = {
        "workstation_id": a.workstation_id,
        "adapter": adapter_info,
        "models": a.models,
        "suppression_variants": [v[0] for v in SUPPRESSION_VARIANTS],
        "overhead_target": "< 5% over P0_baseline (engineering screening target)",
        "per_model_overhead": overhead,
    }
    overhead_path = out_dir / "suppression_overhead.json"
    overhead_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Written: {overhead_path}")

    # Print summary
    print("\n--- Suppression Overhead Summary ---")
    for mid in a.models:
        print(f"\n  {mid}:")
        for var_name, _ in SUPPRESSION_VARIANTS:
            if var_name == "P0_baseline":
                continue
            o = overhead.get(mid, {}).get(var_name)
            if o:
                within = "✓" if o["within_5pct_target"] else "✗"
                print(f"    {var_name:<20} ratio={o['overhead_ratio_mean']:.3f}x "
                      f"({'+{:.3f}ms avg'.format(o['overhead_ms_mean'] or 0)}) {within}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
