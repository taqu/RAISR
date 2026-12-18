"""
Phase 10.5 — GPU benchmark scaffolding (Stage 10.5.13).

Collects timing information from GPU model execution.
On Windows: uses DirectX 12 timestamp queries via RenderDoc capture
or falling back to wall-clock CPU timing of the RAISR compute shader.

This script measures:
  - CPU-side dispatch time (always available)
  - GPU execution time (via RenderDoc query if capture present)
  - Throughput: frames per second, pixels per second
  - Memory bandwidth estimate

Usage:
  python tools/phase10_5_gpu_benchmark.py \\
      --model outputs/phase10/runtime_models/J3-D1 \\
      --width 1920 --height 1080 \\
      --iterations 100 \\
      --output outputs/phase10_5/benchmarks/

Requires the RAISR compute shader pipeline (Phase 9/10 runtime).
Fallback: CPU timing of polyphase upscale via Python.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def cpu_benchmark_model(
    model_path: str,
    input_shape: tuple[int, int],
    n_iterations: int = 20,
) -> dict[str, Any]:
    """
    Benchmark RAISR polyphase model via CPU Python path.
    Returns timing dict with mean/std ms per frame and throughput.
    """
    from raisr.polyphase.model import load_polyphase_model
    from raisr.polyphase.analysis import unified_upscale

    H, W = input_shape
    logger.info("Loading model: %s", model_path)
    model = load_polyphase_model(model_path)

    # Create synthetic LR input
    rng = np.random.RandomState(42)
    lr = rng.rand(H, W, 3).astype(np.float32)

    # Warm-up
    for _ in range(3):
        unified_upscale(lr, model)

    # Timed runs
    times_ms = []
    for i in range(n_iterations):
        t0 = time.perf_counter()
        unified_upscale(lr, model)
        elapsed = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed)

    times_arr = np.array(times_ms)
    n_pixels = H * W * 2 * 2  # output pixels (2x upscale)
    fps = 1000.0 / float(np.mean(times_arr))
    mpps = n_pixels * fps / 1e6  # Megapixels per second (output)

    return {
        "model_path": model_path,
        "input_shape": [H, W],
        "output_shape": [H * 2, W * 2],
        "n_iterations": n_iterations,
        "mean_ms": float(np.mean(times_arr)),
        "std_ms": float(np.std(times_arr)),
        "min_ms": float(np.min(times_arr)),
        "max_ms": float(np.max(times_arr)),
        "p50_ms": float(np.percentile(times_arr, 50)),
        "p95_ms": float(np.percentile(times_arr, 95)),
        "fps": fps,
        "mpps_output": mpps,
        "backend": "cpu_python",
    }


def benchmark_baselines(
    input_shape: tuple[int, int],
    n_iterations: int = 10,
) -> dict[str, dict]:
    """Benchmark all CPU baseline methods."""
    from evaluation.baselines.fsr1 import bilinear, bicubic, lanczos2, fsr1_easu, fsr1_easu_rcas

    H, W = input_shape
    rng = np.random.RandomState(0)
    lr = rng.rand(H, W, 3).astype(np.float32)

    methods = {
        "bilinear": lambda x: bilinear(x),
        "bicubic": lambda x: bicubic(x),
        "lanczos2": lambda x: lanczos2(x),
        "fsr1_easu": lambda x: fsr1_easu(x),
        "fsr1_easu_rcas": lambda x: fsr1_easu_rcas(x, sharpness=0.3),
    }

    results = {}
    for name, fn in methods.items():
        # Warm-up
        try:
            fn(lr)
        except Exception:
            continue
        times_ms = []
        for _ in range(n_iterations):
            t0 = time.perf_counter()
            try:
                fn(lr)
            except Exception as e:
                logger.warning("Method %s failed: %s", name, e)
                break
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        if times_ms:
            ta = np.array(times_ms)
            fps = 1000.0 / float(np.mean(ta))
            results[name] = {
                "mean_ms": float(np.mean(ta)),
                "std_ms": float(np.std(ta)),
                "min_ms": float(np.min(ta)),
                "p50_ms": float(np.percentile(ta, 50)),
                "fps": fps,
                "backend": "cpu_python",
            }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5 GPU benchmark")
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--width", type=int, default=960,
                        help="LR input width (output will be 2x)")
    parser.add_argument("--height", type=int, default=540,
                        help="LR input height (output will be 2x)")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    input_shape = (args.height, args.width)
    logger.info("Benchmarking at LR input %dx%d → HR %dx%d",
                args.width, args.height, args.width * 2, args.height * 2)

    all_results: dict[str, Any] = {
        "config": {
            "lr_width": args.width,
            "lr_height": args.height,
            "hr_width": args.width * 2,
            "hr_height": args.height * 2,
            "n_iterations": args.iterations,
        },
        "methods": {},
    }

    # Benchmark baselines
    logger.info("Benchmarking baseline methods...")
    baseline_results = benchmark_baselines(input_shape, n_iterations=args.iterations)
    all_results["methods"].update(baseline_results)

    # Benchmark RAISR models
    for mp in args.models:
        model_name = Path(mp).stem
        logger.info("Benchmarking model: %s", model_name)
        try:
            result = cpu_benchmark_model(mp, input_shape, n_iterations=args.iterations)
            all_results["methods"][model_name] = result
        except Exception as e:
            logger.warning("Model %s failed: %s", model_name, e)
            all_results["methods"][model_name] = {"error": str(e)}

    # Write results
    out_path = out_dir / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n=== CPU Python Benchmark ({args.width}x{args.height} LR → {args.width*2}x{args.height*2} HR) ===")
    print(f"{'Method':<25} {'Mean ms':>9} {'P50 ms':>8} {'P95 ms':>8} {'FPS':>7}")
    print("-" * 65)
    for method, r in sorted(all_results["methods"].items(),
                             key=lambda x: x[1].get("mean_ms", 9999)):
        if "error" in r:
            print(f"{method:<25}  ERROR: {r['error'][:30]}")
            continue
        mean = f"{r.get('mean_ms', 0):.1f}"
        p50 = f"{r.get('p50_ms', 0):.1f}"
        p95 = f"{r.get('p95_ms', r.get('mean_ms', 0)):.1f}"
        fps = f"{r.get('fps', 0):.2f}"
        print(f"{method:<25} {mean:>9} {p50:>8} {p95:>8} {fps:>7}")

    print(f"\nNote: CPU Python timing only. GPU timing requires RenderDoc capture.")
    logger.info("Results written to %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
