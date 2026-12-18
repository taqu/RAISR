"""Per-model hardware benchmark for all frozen candidate models.

Measures GPU dispatch time for each model across:
  - Coefficient storage variants (fp32, packed, cbv, embedded)
  - Output format combinations (rgba32f, rgba16f, rgba8)
  - Non-adaptive bypass (raisr_raw_nomad)
  - Standard baseline shaders (nearest, bilinear) for relative comparison

Records: model_id, model_fingerprint, shader_variant, output_format,
         GPU adapter, driver, resolution, content, warmup, iterations, stability.

Usage:
  uv run python tools/benchmark_frozen_models.py [--models J0 J3 ...] [--size 1920x1080]
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g7 = _load("run_phase7_gpu", ROOT / "tools/run_phase7_gpu.py")

MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
EXE = ROOT / "build/tests/gpu/Release/raisr_gpu_test.exe"
MODELS = ["J0", "J3", "J7", "J9", "J10"]

# Variants to benchmark per model: (name, shader_file, output_format)
# name used for CSV column, shader_file must exist in model's shader_built/
BASE_VARIANTS = [
    # Baseline (copied into shader_built/ by compile_model_shaders.py)
    ("baseline_nearest_32f",   "baseline_nearest",   "rgba32f",  "baseline_nearest.dxil"),
    ("baseline_nearest_16f",   "baseline_nearest_rgba16f", "rgba16f", "baseline_nearest_rgba16f.dxil"),
    # fp32 weights, all 3 output formats
    ("raisr_fp32_32f",    "raisr_raw",         "rgba32f",  "raisr_raw.dxil"),
    ("raisr_fp32_16f",    "raisr_raw_rgba16f", "rgba16f",  "raisr_raw_rgba16f.dxil"),
    ("raisr_fp32_8",      "raisr_raw_rgba8",   "rgba8",    "raisr_raw_rgba8.dxil"),
    # packed binary16 weights
    ("raisr_packed_32f",  "raisr_raw_packed",  "rgba32f",  "raisr_raw_packed.dxil"),
    ("raisr_packed_16f",  "raisr_raw_packed_rgba16f", "rgba16f", "raisr_raw_packed_rgba16f.dxil"),
    # cbv fp32 weights
    ("raisr_cbv_32f",     "raisr_raw_cbv",     "rgba32f",  "raisr_raw_cbv.dxil"),
    ("raisr_cbv_16f",     "raisr_raw_cbv_rgba16f", "rgba16f", "raisr_raw_cbv_rgba16f.dxil"),
    # non-adaptive bypass
    ("raisr_nomad_32f",   "raisr_raw_nomad",   "rgba32f",  "raisr_raw_nomad.dxil"),
]
SINGLE_HASH_EXTRAS = [
    ("raisr_embedded_32f", "raisr_raw_embedded", "rgba32f", "raisr_raw_embedded.dxil"),
]


def bench_one(model_dir: Path, shader_dir: Path, shader_file: str | None, output_format: str,
              input_npy: Path, warmup: int, iters: int, adapter: int, json_out: Path) -> dict | None:
    """Run one benchmark iteration; return gpu_ms stats dict or None on failure."""
    cmd = [
        str(EXE),
        "--model", str(model_dir),
        "--shader-dir", str(shader_dir),
        "--benchmark",
        "--input", str(input_npy),
        "--output-format", output_format,
        "--warmup", str(warmup),
        "--iterations", str(iters),
        "--adapter-index", str(adapter),
        "--mode", "raw", "--weights", "fp32",
        "--json", str(json_out),
    ]
    if shader_file:
        cmd += ["--shader-file", shader_file]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if p.returncode != 0 or not json_out.exists():
        return None
    return json.loads(json_out.read_text(encoding="utf-8")).get("gpu_ms")


def benchmark_model(model_id: str, imgs: dict, tmp: Path, warmup: int, iters: int,
                    reps: int, adapter: int) -> list[dict]:
    model_dir = MODELS_ROOT / model_id
    model_sdir = model_dir / "shader_built"
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    is_single_hash = meta["hash_count"] == 1
    rows = []

    variants = BASE_VARIANTS[:]
    if is_single_hash:
        variants += SINGLE_HASH_EXTRAS

    for content_name, img in imgs.items():
        input_npy = tmp / f"input_{model_id}_{content_name}.npy"
        np.save(input_npy, img)
        json_out = tmp / "bench.json"

        for var_name, _sn, out_fmt, dxil_name in variants:
            dxil_path = model_sdir / dxil_name
            if not dxil_path.exists():
                continue
            sdir = model_sdir
            sf = dxil_name

            medians = []
            for _rep in range(reps):
                if json_out.exists():
                    json_out.unlink()
                g = bench_one(model_dir, sdir, sf, out_fmt, input_npy, warmup, iters, adapter, json_out)
                if g is None:
                    break
                medians.append(g["median"])

            if len(medians) < reps:
                continue

            med = statistics.median(medians)
            spread = 100 * (max(medians) - min(medians)) / med if med > 0 else 0
            rows.append({
                "model_id": model_id,
                "model_fingerprint": meta["model_fingerprint"][:16],
                "hash_count": meta["hash_count"],
                "taps": meta["weights_shape"][1],
                "filter_size": meta["filter_size"],
                "variant": var_name,
                "output_format": out_fmt,
                "content": content_name,
                "median_ms": round(med, 4),
                "spread_pct": round(spread, 2),
                "stable": spread <= 10.0,
                "reps": reps,
                "warmup": warmup,
                "iterations": iters,
            })
            print(f"  {model_id}/{var_name}/{content_name}: {med:.3f}ms  spread={spread:.1f}%")

    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--repetitions", type=int, default=3)
    ap.add_argument("--adapter-index", type=int, default=0)
    ap.add_argument("--contents", default="smooth_noise,white_noise")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase8_5/benchmarks")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    tmp = a.out / "tmp"
    tmp.mkdir(exist_ok=True)
    w, h = map(int, a.size.split("x"))
    all_imgs = g7.make_workloads(w, h)
    imgs = {k: all_imgs[k] for k in a.contents.split(",") if k in all_imgs}

    all_rows = []
    for mid in a.models:
        if not (MODELS_ROOT / mid).exists():
            print(f"[SKIP] {mid}: model directory not found")
            continue
        print(f"\n=== {mid} ===")
        rows = benchmark_model(mid, imgs, tmp, a.warmup, a.iterations, a.repetitions, a.adapter_index)
        all_rows.extend(rows)

    if all_rows:
        csv_path = a.out / "per_model_benchmarks.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w_ = csv.DictWriter(f, all_rows[0].keys())
            w_.writeheader()
            w_.writerows(all_rows)
        print(f"\nCSV: {csv_path}")

        # Summary table: model vs variant (median across contents)
        from collections import defaultdict
        by_mv = defaultdict(list)
        for row in all_rows:
            by_mv[(row["model_id"], row["variant"])].append(row["median_ms"])
        summary = {}
        for (mid, var), vals in sorted(by_mv.items()):
            summary.setdefault(mid, {})[var] = round(statistics.median(vals), 4)
        (a.out / "per_model_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Summary: {a.out / 'per_model_summary.json'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
