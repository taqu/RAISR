#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10 solve and export pipeline.

.DESCRIPTION
Waits for accumulator files produced by background accumulation jobs, then
solves and exports all five R1 models.

Accumulator files expected:
  outputs/phase10/training/smoke/j10_r1_smoke_acc.npz  (J10-R1 S9  A1_S1_C1)
  outputs/phase10/training/j0_r1_acc.npz               (J0-R1 S25 A8_S3_C2)
  outputs/phase10/training/j7_r1_acc.npz               (J7-R1 S25 A8_S1_C1)
  outputs/phase10/training/j9_r1_acc.npz               (J9-R1 S25 A1_S1_C1)

J3-R1 reuses the J0-R1 S25 accumulator then projects to D13.
#>
$ErrorActionPreference = "Stop"
$PY   = "D:\Projects\Cpp\RAISR\.venv\Scripts\python.exe"
$ROOT = "D:\Projects\Cpp\RAISR"
Set-Location $ROOT

function Wait-File([string]$path, [string]$label) {
    Write-Host "Waiting for $label : $path"
    while (-not (Test-Path $path)) { Start-Sleep 30 }
    Write-Host "  Ready: $path"
}

function Run-Raisr([string[]]$argv) {
    & $PY -c "from raisr.cli import main; import sys; sys.exit(main(sys.argv[1:]))" @argv
    if ($LASTEXITCODE -ne 0) { throw "raisr failed (exit $LASTEXITCODE): $($argv -join ' ')" }
}

function Export-Model([string]$modelNpz, [string]$modelId, [string]$outDir) {
    & $PY tools/export_phase10_models.py --model $modelNpz --id $modelId --output $outDir
    if ($LASTEXITCODE -ne 0) { throw "Export failed for $modelId" }
}

New-Item -ItemType Directory -Force outputs/phase10/models         | Out-Null
New-Item -ItemType Directory -Force outputs/phase10/runtime_models | Out-Null

function Gen-ShaderConfig([string]$modelId) {
    $modelDir = "outputs/phase10/runtime_models/$modelId"
    $genDir   = "$modelDir/shader_generated"
    & $PY tools/generate_shader_config.py --model $modelDir --out $genDir
    if ($LASTEXITCODE -ne 0) { throw "generate_shader_config failed for $modelId" }
}

function Compile-Shaders([string]$modelId) {
    & $PY tools/compile_model_shaders.py `
        --models-root outputs/phase10/runtime_models `
        --models $modelId `
        --out "outputs/phase10/runtime_models/compile_manifest.json"
    if ($LASTEXITCODE -ne 0) { throw "compile_model_shaders failed for $modelId" }
}

# ----------------------------------------------------------------
# J10-R1  (S9 dense, A1_S1_C1)
# Accumulation already running -> smoke/j10_r1_smoke_acc.npz
# ----------------------------------------------------------------
$j10acc = "outputs/phase10/training/smoke/j10_r1_smoke_acc.npz"
Wait-File $j10acc "J10-R1 accumulator"

Write-Host "`n=== J10-R1: Solve ===" -ForegroundColor Cyan
Run-Raisr solve, "--accumulator", $j10acc, "--output", "outputs/phase10/models/j10_r1.npz"

Write-Host "=== J10-R1: Export ===" -ForegroundColor Cyan
Export-Model "outputs/phase10/models/j10_r1.npz" "J10-R1" "outputs/phase10/runtime_models/J10-R1"
Gen-ShaderConfig "J10-R1"
Compile-Shaders "J10-R1"

# ----------------------------------------------------------------
# J0-R1  (S25 dense, A8_S3_C2)
# ----------------------------------------------------------------
$j0acc = "outputs/phase10/training/j0_r1_acc.npz"
Wait-File $j0acc "J0-R1 accumulator"

Write-Host "`n=== J0-R1: Solve ===" -ForegroundColor Cyan
Run-Raisr solve, "--accumulator", $j0acc, "--output", "outputs/phase10/models/j0_r1.npz"

Write-Host "=== J0-R1: Export ===" -ForegroundColor Cyan
Export-Model "outputs/phase10/models/j0_r1.npz" "J0-R1" "outputs/phase10/runtime_models/J0-R1"
Gen-ShaderConfig "J0-R1"
Compile-Shaders "J0-R1"

# ----------------------------------------------------------------
# J3-R1  (D13 sparse, A8_S3_C2) — projects from J0-R1 accumulator
# ----------------------------------------------------------------
Write-Host "`n=== J3-R1: Project S25->D13 ===" -ForegroundColor Cyan
Run-Raisr project-accumulator, "--accumulator", $j0acc, "--support", "d13", "--output", "outputs/phase10/training/j3_r1_d13_acc.npz"

Write-Host "=== J3-R1: Solve ===" -ForegroundColor Cyan
Run-Raisr solve, "--accumulator", "outputs/phase10/training/j3_r1_d13_acc.npz", "--output", "outputs/phase10/models/j3_r1.npz"

Write-Host "=== J3-R1: Export ===" -ForegroundColor Cyan
Export-Model "outputs/phase10/models/j3_r1.npz" "J3-R1" "outputs/phase10/runtime_models/J3-R1"
Gen-ShaderConfig "J3-R1"
Compile-Shaders "J3-R1"

# ----------------------------------------------------------------
# J7-R1  (D13 sparse, A8_S1_C1)
# ----------------------------------------------------------------
$j7acc = "outputs/phase10/training/j7_r1_acc.npz"
Wait-File $j7acc "J7-R1 accumulator"

Write-Host "`n=== J7-R1: Project S25->D13 ===" -ForegroundColor Cyan
Run-Raisr project-accumulator, "--accumulator", $j7acc, "--support", "d13", "--output", "outputs/phase10/training/j7_r1_d13_acc.npz"

Write-Host "=== J7-R1: Solve ===" -ForegroundColor Cyan
Run-Raisr solve, "--accumulator", "outputs/phase10/training/j7_r1_d13_acc.npz", "--output", "outputs/phase10/models/j7_r1.npz"

Write-Host "=== J7-R1: Export ===" -ForegroundColor Cyan
Export-Model "outputs/phase10/models/j7_r1.npz" "J7-R1" "outputs/phase10/runtime_models/J7-R1"
Gen-ShaderConfig "J7-R1"
Compile-Shaders "J7-R1"

# ----------------------------------------------------------------
# J9-R1  (D13 sparse, A1_S1_C1)
# ----------------------------------------------------------------
$j9acc = "outputs/phase10/training/j9_r1_acc.npz"
Wait-File $j9acc "J9-R1 accumulator"

Write-Host "`n=== J9-R1: Project S25->D13 ===" -ForegroundColor Cyan
Run-Raisr project-accumulator, "--accumulator", $j9acc, "--support", "d13", "--output", "outputs/phase10/training/j9_r1_d13_acc.npz"

Write-Host "=== J9-R1: Solve ===" -ForegroundColor Cyan
Run-Raisr solve, "--accumulator", "outputs/phase10/training/j9_r1_d13_acc.npz", "--output", "outputs/phase10/models/j9_r1.npz"

Write-Host "=== J9-R1: Export ===" -ForegroundColor Cyan
Export-Model "outputs/phase10/models/j9_r1.npz" "J9-R1" "outputs/phase10/runtime_models/J9-R1"
Gen-ShaderConfig "J9-R1"
Compile-Shaders "J9-R1"

# ----------------------------------------------------------------
Write-Host "`n=== Phase 10 training pipeline complete ===" -ForegroundColor Green
Write-Host "Runtime models:"
Get-ChildItem outputs/phase10/runtime_models -Directory | ForEach-Object {
    $meta = Get-Content "$($_.FullName)/metadata.json" | ConvertFrom-Json
    Write-Host "  $($_.Name): filter_size=$($meta.filter_size) taps=$($meta.weights_shape[1]) hashes=$($meta.weights_shape[0])"
}
