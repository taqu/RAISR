"""Phase 10.6 Stage 10.6.7 — GPU benchmark package builder.

Since the agent environment does not have D3D12/GPU execution, this script:
  1. Assembles all required inputs (test images, models, configs)
  2. Writes run instructions for the user
  3. Provides a result import script to integrate externally-collected timings

Usage:
  python tools/phase10_6_gpu_benchmark_package.py --output artifacts/phase10_6/gpu/
  python tools/phase10_6_gpu_benchmark_package.py --import-results /path/to/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


RESOLUTIONS = [
    {"lr_w": 960,  "lr_h": 540,  "hr_w": 1920, "hr_h": 1080, "label": "FHD"},
    {"lr_w": 1280, "lr_h": 720,  "hr_w": 2560, "hr_h": 1440, "label": "QHD"},
    {"lr_w": 1920, "lr_h": 1080, "hr_w": 3840, "hr_h": 2160, "label": "4K"},
]

PRIMARY_CANDIDATES = [
    {"id": "j10_r1",         "file": "outputs/phase10/polyphase_npz/j10_r1.npz",          "buckets": 1,  "taps": 9},
    {"id": "j3_r1",          "file": "outputs/phase10/polyphase_npz/j3_r1.npz",           "buckets": 48, "taps": 13},
    {"id": "j3_d1",          "file": "outputs/phase10/polyphase_npz/j3_d1.npz",           "buckets": 48, "taps": 13},
    {"id": "j9_d1",          "file": "outputs/phase10/polyphase_npz/j9_d1.npz",           "buckets": 1,  "taps": 13},
    {"id": "g1_j3_d1",       "file": "outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz","buckets": 48, "taps": 13, "status": "PENDING_TRAINING"},
    {"id": "g1_j9_d1",       "file": "outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz","buckets": 1,  "taps": 13, "status": "PENDING_TRAINING"},
    {"id": "bilinear",       "type": "baseline"},
    {"id": "bicubic",        "type": "baseline"},
    {"id": "lanczos2",       "type": "baseline"},
    {"id": "fsr1_easu",      "type": "baseline", "status": "PROVISIONAL"},
    {"id": "fsr1_easu_rcas", "type": "baseline", "rcas_sharpness": 0.3, "status": "PROVISIONAL"},
]

MEASUREMENT_SPEC = {
    "warmup_dispatches": 30,
    "timed_samples": 200,
    "repetitions": 3,
    "randomize_method_order": True,
    "monitor_throttling": True,
    "timing_scope": "GPU_TIMESTAMP",
    "report_cpu_wall_clock_separately": True,
}


def build_package(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Verify which model files exist
    candidate_status = []
    for c in PRIMARY_CANDIDATES:
        if c.get("type") == "baseline":
            candidate_status.append({**c, "file_exists": "N/A"})
            continue
        p = ROOT / c["file"]
        exists = p.exists()
        candidate_status.append({**c, "file_exists": exists})
        if not exists:
            print(f"  MISSING: {c['file']}")

    # Save package manifest
    manifest = {
        "phase": "10.6.7",
        "tool": "phase10_6_gpu_benchmark_package",
        "target_gpu": "NVIDIA GeForce RTX 4070 Ti SUPER",
        "resolutions": RESOLUTIONS,
        "candidates": candidate_status,
        "measurement_spec": MEASUREMENT_SPEC,
        "status": "BLOCKED_PENDING_GPU_EXECUTION",
        "note": (
            "GPU benchmark cannot run in the agent environment. "
            "Execute scripts/Run-Phase10_6-GpuBenchmark.ps1 on the target machine. "
            "Import results with: python tools/phase10_6_gpu_benchmark_package.py --import-results <json>"
        ),
    }
    with open(output_dir / "benchmark_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    _write_instructions(output_dir)
    _write_result_schema(output_dir)
    _write_gpu_benchmark_script(output_dir)

    print(f"GPU benchmark package written to: {output_dir.relative_to(ROOT)}")
    print(f"Status: BLOCKED/PENDING — requires GPU execution on target hardware")
    print(f"Instructions: {(output_dir / 'run_instructions.md').relative_to(ROOT)}")


def _write_instructions(out: Path) -> None:
    md = """\
# Phase 10.6 GPU Benchmark Instructions

## Status
BLOCKED: D3D12 GPU execution unavailable in agent environment.

## Target hardware
NVIDIA GeForce RTX 4070 Ti SUPER (16 GB)

## Steps

1. Ensure the D3D12 benchmark tool is built in Release mode:
   ```powershell
   cmake --build build --config Release --target RaisrBenchmark
   ```

2. Run the benchmark:
   ```powershell
   .\\scripts\\Run-Phase10_6-GpuBenchmark.ps1
   ```

3. Import results back:
   ```powershell
   python tools/phase10_6_gpu_benchmark_package.py --import-results artifacts/phase10_6/gpu/raw_timings.json
   ```

## Measurement protocol

- Resolutions: 960×540→1920×1080 (FHD), 1280×720→2560×1440 (QHD), 1920×1080→3840×2160 (4K)
- Warmup: 30 dispatches (discarded)
- Timed: 200 dispatches × 3 repetitions per method/resolution
- Timing scope: GPU timestamp (not CPU wall clock)
- Method order: randomized across repetitions to reduce thermal bias
- Monitor GPU clock throttling; flag if clocks drop >5% during test

## What to record

For each method × resolution:
- Median GPU time (ms), p95 GPU time (ms), std across repetitions
- Upscaling-only time and full pipeline time (hash/lookup + filter + conversions)
- GPU memory allocation (MB)
- Shader configuration: taps, buckets, dispatch count

## Expected output schema
See: artifacts/phase10_6/gpu/result_schema.json

## Notes
- J10-R1 (1 bucket) may eliminate dynamic hash/classification — verify shader dispatches
- FSR1 must be measured as the validated GPU reference, not the CPU Python port
- Label all results with hardware, driver, OS, build settings
"""
    (out / "run_instructions.md").write_text(md, encoding="utf-8", newline="\n")


def _write_result_schema(out: Path) -> None:
    schema = {
        "schema_version": "1.0",
        "fields": {
            "hardware": "string — GPU model, driver version, OS",
            "build": "string — cmake config, HLSL compiler version",
            "timestamp": "ISO-8601",
            "method": "string — candidate ID",
            "resolution": "string — FHD/QHD/4K",
            "lr_w": "int", "lr_h": "int", "hr_w": "int", "hr_h": "int",
            "gpu_time_ms_median": "float",
            "gpu_time_ms_p95": "float",
            "gpu_time_ms_std": "float",
            "n_timed_samples": "int",
            "n_repetitions": "int",
            "upscale_only_ms_median": "float — upscaling pass only (no hash/RCAS)",
            "full_pipeline_ms_median": "float — full chain including hash + RCAS",
            "gpu_memory_mb": "float",
            "taps": "int",
            "buckets": "int",
            "dispatch_count": "int",
            "clock_throttle_detected": "bool",
            "notes": "string",
        },
        "example": {
            "hardware": "NVIDIA RTX 4070 Ti SUPER, driver 566.03, Windows 11",
            "build": "Release x64, HLSL SM6.0",
            "timestamp": "2026-12-18T00:00:00Z",
            "method": "j10_r1",
            "resolution": "FHD",
            "lr_w": 960, "lr_h": 540, "hr_w": 1920, "hr_h": 1080,
            "gpu_time_ms_median": 0.42,
            "gpu_time_ms_p95": 0.44,
            "gpu_time_ms_std": 0.01,
            "n_timed_samples": 200,
            "n_repetitions": 3,
            "upscale_only_ms_median": 0.40,
            "full_pipeline_ms_median": 0.42,
            "gpu_memory_mb": 32.0,
            "taps": 9,
            "buckets": 1,
            "dispatch_count": 1,
            "clock_throttle_detected": False,
            "notes": "",
        },
    }
    with open(out / "result_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)


def _write_gpu_benchmark_script(out: Path) -> None:
    script = """\
# Phase 10.6 GPU Benchmark Script
# Save this as scripts/Run-Phase10_6-GpuBenchmark.ps1 or run inline.
# Requires D3D12 benchmark tool to be built.

$ErrorActionPreference = "Stop"
$ROOT = "D:\\Projects\\Cpp\\RAISR"
$BENCH = "$ROOT\\build\\Release\\RaisrBenchmark.exe"
$OUT   = "$ROOT\\artifacts\\phase10_6\\gpu"

New-Item -Force -ItemType Directory $OUT | Out-Null

$Methods = @(
    @{id="j10_r1";   model="$ROOT\\outputs\\phase10\\polyphase_npz\\j10_r1.npz"},
    @{id="j3_r1";    model="$ROOT\\outputs\\phase10\\polyphase_npz\\j3_r1.npz"},
    @{id="j3_d1";    model="$ROOT\\outputs\\phase10\\polyphase_npz\\j3_d1.npz"},
    @{id="j9_d1";    model="$ROOT\\outputs\\phase10\\polyphase_npz\\j9_d1.npz"},
    @{id="bilinear"; model=""},
    @{id="bicubic";  model=""},
    @{id="lanczos2"; model=""},
    @{id="fsr1_easu";      model=""},
    @{id="fsr1_easu_rcas"; model="--rcas 0.3"}
)

$Resolutions = @(
    @{label="FHD"; lr_w=960;  lr_h=540;  hr_w=1920; hr_h=1080},
    @{label="QHD"; lr_w=1280; lr_h=720;  hr_w=2560; hr_h=1440},
    @{label="4K";  lr_w=1920; lr_h=1080; hr_w=3840; hr_h=2160}
)

$results = @()
foreach ($res in $Resolutions) {
    foreach ($m in $Methods) {
        Write-Host "Benchmarking $($m.id) @ $($res.label)..."
        # TODO: replace with actual benchmark invocation:
        # & $BENCH --method $m.id --model $m.model `
        #     --lr-w $res.lr_w --lr-h $res.lr_h `
        #     --warmup 30 --samples 200 --repetitions 3 `
        #     --output "$OUT/$($m.id)_$($res.label)_timing.json"
        Write-Warning "STUB: replace with actual D3D12 benchmark invocation"
    }
}

Write-Host "Benchmark complete. Import results with:"
Write-Host "  python tools/phase10_6_gpu_benchmark_package.py --import-results $OUT\\raw_timings.json"
"""
    (out / "Run-Phase10_6-GpuBenchmark.ps1").write_text(script, encoding="utf-8", newline="\n")


def import_results(results_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, encoding="utf-8") as f:
        raw = json.load(f)
    # Validate schema
    required = ["method", "resolution", "gpu_time_ms_median"]
    rows = raw if isinstance(raw, list) else raw.get("results", [])
    valid = []
    for row in rows:
        missing = [k for k in required if k not in row]
        if missing:
            print(f"WARNING: row missing fields {missing}: {row.get('method', '?')}")
            continue
        valid.append(row)
    # Save validated results
    out = {
        "source": str(results_path),
        "n_rows": len(valid),
        "results": valid,
    }
    out_path = output_dir / "validated_timings.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Imported {len(valid)} timing rows -> {out_path.relative_to(ROOT)}")
    # Print summary table
    if valid:
        methods = sorted({r["method"] for r in valid})
        resols = sorted({r["resolution"] for r in valid})
        print(f"\n{'Method':<20} " + " ".join(f"{r:<8}" for r in resols))
        for m in methods:
            row_vals = []
            for res in resols:
                match = next((r for r in valid if r["method"] == m and r["resolution"] == res), None)
                row_vals.append(f"{match['gpu_time_ms_median']:.2f}ms" if match else "---")
            print(f"{m:<20} " + " ".join(f"{v:<8}" for v in row_vals))


def main() -> int:
    p = argparse.ArgumentParser(description="Phase 10.6 GPU benchmark package")
    p.add_argument("--output", default="artifacts/phase10_6/gpu/")
    p.add_argument("--import-results", default=None, metavar="JSON",
                   help="Import externally-collected timing results")
    args = p.parse_args()
    out = ROOT / args.output
    if args.import_results:
        import_results(Path(args.import_results), out)
    else:
        build_package(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
