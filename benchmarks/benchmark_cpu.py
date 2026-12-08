"""CPU stage benchmark (image decode/encode excluded).

    uv run python benchmarks/benchmark_cpu.py --iterations 3 --warmup 1 \
        --resolutions 640x360 960x540 1920x1080 --output outputs/benchmark.json
"""
import argparse
import json
import os
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from raisr import census as cen
from raisr.back_projection import back_project
from raisr.color import rgb_to_ycbcr, ycbcr_to_rgb
from raisr.config import RaisrConfig, load_config
from raisr.gradients import gradients
from raisr.hashing import filter_id, hash_id, quantize_features
from raisr.interpolation import upscale
from raisr.model import RaisrModel, build_metadata, load_model
from raisr.pixel_type import pixel_type_map
from raisr.structure_tensor import eigen_analysis, structure_tensor

STAGES = ["interpolation", "color_conversion", "gradients", "structure_tensor", "hash_quantization",
          "patch_extraction", "adaptive_filtering", "census_blending", "back_projection",
          "color_reconstruction"]


def identity_model(cfg: RaisrConfig) -> RaisrModel:
    f = cfg.features
    shape = (f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types, cfg.filter_size, cfg.filter_size)
    w = np.zeros(shape)
    w[..., cfg.radius, cfg.radius] = 1.0
    return RaisrModel(w, build_metadata(cfg, "identity-benchmark-model", 0))


def run_once(lr_rgb, model, cfg, tile_rows):
    t = {}
    tick = time.perf_counter

    def timed(name, fn):
        s = tick()
        r = fn()
        t[name] = tick() - s
        return r

    ycc = timed("color_conversion", lambda: rgb_to_ycbcr(lr_rgb))
    y = ycc[..., 0]
    init = timed("interpolation", lambda: upscale(y, cfg.scale, "bilinear"))
    chroma = upscale(ycc[..., 1:], cfg.scale, "bilinear")
    gx, gy = timed("gradients", lambda: gradients(init))
    A, B, C = timed("structure_tensor", lambda: structure_tensor(gx, gy, cfg.features))

    def hashing():
        _, _, th, st, co = eigen_analysis(A, B, C, cfg.features)
        a, s, c = quantize_features(th, st, co, cfg.features)
        return filter_id(hash_id(a, s, c, cfg.features), pixel_type_map(*init.shape, cfg.scale), cfg.pixel_types)
    fid = timed("hash_quantization", hashing)

    h, w = init.shape
    r, fs = cfg.radius, cfg.filter_size
    win = sliding_window_view(np.pad(init, r, mode="edge"), (fs, fs))
    wf = model.flat_weights
    raw = np.empty_like(init)
    t["patch_extraction"] = t["adaptive_filtering"] = 0.0
    for y0 in range(0, h, tile_rows):
        y1 = min(h, y0 + tile_rows)
        s = tick()
        patches = np.ascontiguousarray(win[y0:y1].reshape(y1 - y0, w, -1))
        kern = wf[fid[y0:y1]]
        t["patch_extraction"] += tick() - s
        s = tick()
        raw[y0:y1] = np.einsum("yxk,yxk->yx", patches, kern)
        t["adaptive_filtering"] += tick() - s

    def blending():
        wt = cen.hamming_weight(init, raw, 0.0, 4)
        return cen.blend(init, raw, wt)
    fin = timed("census_blending", blending)
    fin = timed("back_projection", lambda: back_project(fin, y, cfg.scale, 1, 1.0, cfg.degradation))
    timed("color_reconstruction", lambda: np.clip(ycbcr_to_rgb(np.concatenate([fin[..., None], chroma], -1)), 0, 1))
    return t


def blas_info():
    try:
        d = np.show_config(mode="dicts")
        b = d.get("Build Dependencies", {}).get("blas", {})
        return dict(name=b.get("name"), version=b.get("version"), openblas=b.get("openblas configuration"))
    except Exception as e:  # pragma: no cover
        return dict(error=str(e))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resolutions", nargs="+", default=["640x360", "960x540", "1920x1080"], help="LR WxH")
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--tile-rows", type=int, default=32)
    ap.add_argument("--config", default="configs/original_x2.toml")
    ap.add_argument("--model", default=None, help="trained model; default = canonical identity-filter model")
    ap.add_argument("--output", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    model = load_model(a.model) if a.model else identity_model(cfg)
    rng = np.random.default_rng(0)
    out = dict(cpu=platform.processor(), logical_cpus=os.cpu_count(), platform=platform.platform(),
               python=platform.python_version(), numpy=np.__version__, blas=blas_info(),
               thread_env={k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
               note="Single-process NumPy; the pipeline stages are elementwise/SIMD-free NumPy code and mostly "
                    "single-threaded. CPU timings make no GPU claim.",
               model=a.model or "identity filters (timing only)", iterations=a.iterations, warmup=a.warmup,
               results={})
    for res in a.resolutions:
        w, h = (int(v) for v in res.split("x"))
        lr = np.clip(0.5 + 0.2 * rng.standard_normal((h, w, 3)), 0, 1).astype(np.float32)
        for _ in range(a.warmup):
            run_once(lr, model, cfg, a.tile_rows)
        runs = [run_once(lr, model, cfg, a.tile_rows) for _ in range(a.iterations)]
        tracemalloc.start()
        run_once(lr, model, cfg, a.tile_rows)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        totals = np.array([sum(r.values()) for r in runs])
        stages = {}
        for s in STAGES:
            v = np.array([r[s] for r in runs])
            stages[s] = dict(min=v.min(), median=float(np.median(v)), p95=float(np.percentile(v, 95)), total=v.sum())
        mp = (2 * w) * (2 * h) / 1e6
        out["results"][f"{w}x{h}->{2*w}x{2*h}"] = dict(
            stages=stages, pipeline=dict(min=totals.min(), median=float(np.median(totals)),
                                         p95=float(np.percentile(totals, 95)), total=totals.sum()),
            output_megapixels_per_s=mp / float(np.median(totals)), peak_traced_bytes=peak)
        print(f"{w}x{h}: median {np.median(totals):.3f}s  {mp/np.median(totals):.2f} MP/s  peak {peak/2**20:.0f} MiB")
        for s in STAGES:
            print(f"   {s:22s} median {stages[s]['median']*1000:9.1f} ms")
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        with open(a.output, "w") as fh:
            json.dump(out, fh, indent=2, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
