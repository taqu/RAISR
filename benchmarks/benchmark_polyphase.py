"""CPU benchmark of V0 (Phase 0) vs V1/V2/V3 polyphase inference. Image decode/encode excluded.

    uv run python benchmarks/benchmark_polyphase.py --iterations 3 --warmup 1 \
        --resolutions 640x360 960x540 1920x1080 --output outputs/phase1/benchmarks

All numbers are MEASURED on this machine (NumPy/BLAS vectorized CPU code, not an optimized kernel);
theoretical MAC counts are reported in separate, clearly labelled fields.
"""
import argparse
import csv
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from raisr.inference import InferenceOptions, upscale_rgb as p0_upscale_rgb
from raisr.polyphase import inference as I
from raisr.polyphase.diagnostics import FeatureCounter, StageTimer, macs_per_frame, peak_process_memory_bytes
from raisr.polyphase.model import load_any_model
from raisr.synthetic import generate_suite

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS = {"V0": "raisr_original_x2.npz", "V1": "raisr_exact_lr_x2.npz",
                  "V2": "raisr_polyphase_hr_hash.npz", "V3": "raisr_polyphase_lr_hash.npz"}


def test_image(w, h):
    s = generate_suite(max(w, h) // 2 + 1, max(w, h) // 2 + 1, 3, scenes=1)["scene_00"]
    reps = (h // s.shape[0] + 1, w // s.shape[1] + 1, 1)
    return np.ascontiguousarray(np.tile(s, reps)[:h, :w]).astype(np.float32)


def stats(v):
    a = np.asarray(v)
    return dict(min=float(a.min()), median=float(np.median(a)), p95=float(np.percentile(a, 95)))


def run_one(name, model, rgb, iters, warmup, tile_rows):
    h, w = rgb.shape[:2]
    totals, stage_runs, evals = [], [], 0
    if name == "V0":
        fn = lambda t, c: p0_upscale_rgb(rgb, model, InferenceOptions())
    else:
        opts = I.PolyphaseOptions(tile_rows=tile_rows)
        fn = lambda t, c: I.upscale_rgb(rgb, model, opts, c, t)
    for _ in range(warmup):
        fn(StageTimer(), FeatureCounter())
    for _ in range(iters):
        t, c = StageTimer(), FeatureCounter()
        t0 = time.perf_counter()
        fn(t, c)
        totals.append(time.perf_counter() - t0)
        stage_runs.append(t.times)
        evals = c.evaluations
    tracemalloc.start()
    fn(StageTimer(), FeatureCounter())
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    stages = {k: stats([r.get(k, 0.0) for r in stage_runs]) for k in sorted({k for r in stage_runs for k in r})}
    fs = getattr(model, "filter_size", None)
    domain = "hr" if name in ("V0", "V2") else "lr"
    f = model.filter_size if name != "V0" else model.metadata["filter_size"]
    return dict(variant=name, lr_size=[w, h], hr_size=[2 * w, 2 * h], total_s=stats(totals),
                megapixels_per_s_output=(4 * w * h / 1e6) / float(np.median(totals)),
                megapixels_per_s_input=(w * h / 1e6) / float(np.median(totals)),
                stages_s=stages, tracemalloc_peak_bytes=int(peak), process_peak_bytes_cumulative=peak_process_memory_bytes(),
                coefficient_bytes_fp64=int(model.weights.size * 8), coefficient_bytes_fp32=int(model.weights.size * 4),
                filter_size=int(f),
                feature_evaluations_measured=int(evals) if name != "V0" else None,
                theoretical=dict(label="THEORETICAL (derived, not measured)", **macs_per_frame(int(f), w, h, domain)))


def blas_info():
    try:
        cfg = np.show_config(mode="dicts")
        b = cfg.get("Build Dependencies", {}).get("blas", {})
        return dict(name=b.get("name"), version=b.get("version"))
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--variants", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--resolutions", nargs="+", default=["640x360", "960x540", "1920x1080"])
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tile-rows", type=int, default=32)
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "phase1" / "benchmarks")
    a = ap.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    models = {v: load_any_model(a.models_dir / DEFAULT_MODELS[v]) for v in a.variants}
    results = []
    for res in a.resolutions:
        w, h = map(int, res.split("x"))
        rgb = test_image(w, h)
        for v in a.variants:
            r = run_one(v, models[v], rgb, a.iterations, a.warmup, a.tile_rows)
            results.append(r)
            print(f"{res:>10} {v}: median {r['total_s']['median']:.3f}s  "
                  f"{r['megapixels_per_s_output']:.2f} MP/s out  tracemalloc peak {r['tracemalloc_peak_bytes']/2**20:.1f} MiB")
    env = dict(platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__,
               cpu=platform.processor(), logical_cpus=os.cpu_count(), blas=blas_info(),
               iterations=a.iterations, warmup=a.warmup, tile_rows=a.tile_rows,
               note="Process peak is cumulative over the whole run (high-water mark); tracemalloc peak is per variant/size.")
    json.dump(dict(environment=env, results=results), open(a.output / "results.json", "w"), indent=2)
    with open(a.output / "results.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variant", "lr_w", "lr_h", "min_s", "median_s", "p95_s", "mp_s_out", "tracemalloc_peak_MiB",
                     "coef_KiB_fp64", "filter_size", "feature_evals", "theory_macs_per_frame"])
        for r in results:
            wr.writerow([r["variant"], *r["lr_size"], *(round(r["total_s"][k], 4) for k in ("min", "median", "p95")),
                         round(r["megapixels_per_s_output"], 3), round(r["tracemalloc_peak_bytes"] / 2**20, 2),
                         round(r["coefficient_bytes_fp64"] / 1024, 2), r["filter_size"],
                         r["feature_evaluations_measured"], r["theoretical"]["macs_per_frame"]])
    mem = []
    for r in results:  # analytic buffer accounting for materialized full-frame arrays (float64 luma buffers)
        w, h = r["lr_size"]
        lr_f64, hr_f64 = w * h * 8, 4 * w * h * 8
        v = r["variant"]
        mem.append(dict(variant=v, lr_size=r["lr_size"], label="ANALYTIC (derived from array shapes)",
                        lr_luma_bytes=lr_f64,
                        initial_hr_luma_bytes=0 if v == "V3" else hr_f64,   # HR-domain features need it
                        hash_map_bytes=(w * h * 8 if v == "V3" else hr_f64),   # int64 maps: 1 per LR px (V3) vs 1 per HR px-equivalent
                        output_hr_luma_bytes=hr_f64, output_rgb_fp32_bytes=4 * w * h * 3 * 4,
                        measured_tracemalloc_peak_bytes=r["tracemalloc_peak_bytes"]))
    json.dump(mem, open(a.output / "memory_analysis.json", "w"), indent=2)
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
