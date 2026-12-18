# Phase 10.6 GPU Benchmark Script
# Save this as scripts/Run-Phase10_6-GpuBenchmark.ps1 or run inline.
# Requires D3D12 benchmark tool to be built.

$ErrorActionPreference = "Stop"
$ROOT = "D:\Projects\Cpp\RAISR"
$BENCH = "$ROOT\build\Release\RaisrBenchmark.exe"
$OUT   = "$ROOT\artifacts\phase10_6\gpu"

New-Item -Force -ItemType Directory $OUT | Out-Null

$Methods = @(
    @{id="j10_r1";   model="$ROOT\outputs\phase10\polyphase_npz\j10_r1.npz"},
    @{id="j3_r1";    model="$ROOT\outputs\phase10\polyphase_npz\j3_r1.npz"},
    @{id="j3_d1";    model="$ROOT\outputs\phase10\polyphase_npz\j3_d1.npz"},
    @{id="j9_d1";    model="$ROOT\outputs\phase10\polyphase_npz\j9_d1.npz"},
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
Write-Host "  python tools/phase10_6_gpu_benchmark_package.py --import-results $OUT\raw_timings.json"
