"""Preliminary GPU benchmark of the Phase 3 reference shader (raw, single dispatch, FP32 in / FP32 out).

    uv run python benchmarks/benchmark_gpu_reference.py --gpu-exe build/tests/gpu/Release/raisr_gpu_test.exe --shader-dir build/shaders \
        --export outputs/phase2/export/V3_red_c_prior1e-3 --output outputs/phase3/benchmarks [--resolutions 640x360,1920x1080] [--warmup 100 --iterations 500]

Timing = Direct3D 12 GPU timestamps around each Dispatch (exe-side). Excluded: model load, pipeline creation, texture creation, upload, readback,
image generation, metrics. UAV barriers between dispatches are outside the timed region. This is a REFERENCE baseline, not a performance
certification; no pass/fail threshold is applied. Every result carries the adapter, driver and resource formats (RGBA32F in/out inflates
bandwidth relative to a production format). WARP/software adapters are flagged and never reported as GPU performance.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from raisr.synthetic import random_scene

RESOLUTIONS = ["640x360", "960x540", "1280x720", "1920x1080", "2560x1440", "3840x2160"]   # last two are optional stress tests
TAPS, PHASES = 25, 4


def make_image(kind: str, w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(1234)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    if kind == "flat":
        img = np.full((h, w, 3), 0.5, np.float32)
    elif kind == "smooth_gradient":
        img = np.stack([x / w, y / h, (x + y) / (w + h)], -1)
    elif kind == "noise":
        img = rng.random((h, w, 3), dtype=np.float32)
    elif kind == "high_frequency_texture":
        img = np.stack([0.5 + 0.5 * np.sin(0.9 * x + 0.3 * y), 0.5 + 0.5 * np.sin(0.4 * x - 1.1 * y), 0.5 + 0.5 * np.cos(0.05 * (x * y) ** 0.5 * 20)], -1)
    elif kind == "synthetic_geometry":
        tile = random_scene(min(h, 270), min(w, 480), np.random.default_rng(7), shapes=40)
        img = np.tile(tile, (-(-h // tile.shape[0]), -(-w // tile.shape[1]), 1))[:h, :w]
    elif kind == "mixed_features":
        tile = random_scene(min(h, 270), min(w, 480), np.random.default_rng(11), shapes=25)
        base = np.tile(tile, (-(-h // tile.shape[0]), -(-w // tile.shape[1]), 1))[:h, :w]
        img = 0.7 * base + 0.2 * (0.5 + 0.5 * np.sin(0.15 * x))[..., None] + 0.1 * rng.random((h, w, 3), dtype=np.float32)
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(np.clip(img, 0, 1), dtype=np.float32)


def cost_model(w: int, h: int) -> dict:
    lr, hr = w * h, 4 * w * h
    macs = lr * TAPS * PHASES
    return dict(kind="THEORETICAL", lr_pixels=lr, hr_pixels=hr, filter_macs=macs, filter_flops=2 * macs, filter_coeff_logical_read_bytes=lr * TAPS * 16,
                output_write_bytes_rgba32f=hr * 16, output_write_mib_rgba32f=hr * 16 / 2 ** 20, input_bytes_rgba32f=lr * 16,
                note="logical shader loads are not external memory traffic (18.75 KiB coefficient table is cache resident); excludes gradient/tensor/eigen/color work")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu-exe", required=True)
    ap.add_argument("--shader-dir", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--resolutions", default=",".join(RESOLUTIONS))
    ap.add_argument("--kinds", default="flat,smooth_gradient,high_frequency_texture,synthetic_geometry,noise,mixed_features")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--adapter-index", default=None)
    a = ap.parse_args(argv)
    out = Path(a.output)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    exe = str(Path(a.gpu_exe).resolve())
    tmp = out / "_input.npy"
    rows, cost, adapter = [], {}, None
    for res in a.resolutions.split(","):
        w, h = (int(v) for v in res.split("x"))
        cost[res] = cost_model(w, h)
        for kind in a.kinds.split(","):
            np.save(tmp, make_image(kind, w, h))
            js = out / "raw" / f"{res}_{kind}.json"
            cmd = [exe, "--model", a.export, "--shader-dir", a.shader_dir, "--benchmark", "--input", str(tmp), "--warmup", str(a.warmup),
                   "--iterations", str(a.iterations), "--json", str(js), "--label", kind]
            if a.adapter_index is not None:
                cmd += ["--adapter-index", a.adapter_index]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(f"SKIP {res} {kind}: exit {r.returncode}: {r.stdout.strip()[-200:]} {r.stderr.strip()[-200:]}", file=sys.stderr)
                rows.append(dict(resolution=res, kind=kind, status="NOT_EXECUTED", detail=(r.stdout + r.stderr).strip()[-300:]))
                continue
            d = json.loads(js.read_text())
            adapter = adapter or d["adapter"]
            g = d["gpu_ms"]
            rows.append(dict(resolution=res, kind=kind, status="MEASURED", lr_w=w, lr_h=h, hr_w=2 * w, hr_h=2 * h, warmup=a.warmup, iterations=a.iterations,
                             min_ms=g["min"], median_ms=g["median"], mean_ms=g["mean"], p95_ms=g["p95"], p99_ms=g["p99"], max_ms=g["max"],
                             out_mpix_per_s_median=d["output_megapixels_per_second_at_median"], software_adapter=d["adapter"]["software"]))
            print(f"{res:>10s} {kind:24s} median {g['median']:.4f} ms  p99 {g['p99']:.4f} ms  {d['output_megapixels_per_second_at_median']:.0f} MPix/s", flush=True)
    tmp.unlink(missing_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "gpu_times.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.DictWriter(fh, fieldnames=keys); w_.writeheader(); w_.writerows(rows)
    (out / "adapter.json").write_text(json.dumps(adapter, indent=2), encoding="utf-8")
    (out / "cost_model.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    summary = dict(adapter=adapter, warmup=a.warmup, iterations=a.iterations, formats=dict(input="R32G32B32A32_FLOAT", output="R32G32B32A32_FLOAT", weights="FP32 StructuredBuffer<float4>"),
                   shader="raisr_raw.dxil (RAISR_MODE=0, DXC -O3, SM 6.2)", gpu_clock_power_state="not recorded (no vendor tooling used)",
                   natural_image_benchmark="NOT_EXECUTED (no natural-image data on this machine)",
                   results=[r for r in rows],
                   caveat="reference baseline; RGBA32F output volume dominates at 4K (126.6 MiB/frame); not a production performance claim")
    (out / "gpu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
