#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10.5 — Train G1 (town-disjoint Track B) D1 model family.

.DESCRIPTION
Trains RAISR polyphase D1 models on town-disjoint data (towns 01-06).
Uses explicit_pair degradation (GameIR native LR/HR pairs).

Models trained:
  J3-D1-G1  (D13 sparse, A8_S3_C2, 48 buckets)  — primary
  J9-D1-G1  (D13 sparse, A1_S1_C1,  1 bucket)   — ablation
  J0-D1-G1  (S25 dense,  A8_S3_C2, 48 buckets)  — comparison
  J7-D1-G1  (S25 dense,  A8_S1_C1,  8 buckets)  — comparison
  J10-D1-G1 (S9  dense,  A1_S1_C1,  1 bucket)   — ablation

Output: outputs/phase10_5/models/polyphase_npz/

.NOTES
Requires GameIR dataset at datasets/gameir/hr/ and datasets/gameir/lr/
G1 manifests must exist: outputs/phase10_5/dataset/d1_g1_train_manifest.jsonl
Run tools/phase10_5_build_grouped_d1_manifests.py first if missing.
#>
$ErrorActionPreference = "Stop"

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv not found. Install from https://github.com/astral-sh/uv and ensure it is on PATH."
    exit 1
}

$ROOT = (Split-Path -Parent $PSScriptRoot)
Set-Location $ROOT

$TrainManifest = "$ROOT\outputs\phase10_5\dataset\d1_g1_train_v2.jsonl"
$AccDir        = "$ROOT\outputs\phase10_5\training\accumulators"
$ModelDir      = "$ROOT\outputs\phase10_5\models\polyphase_npz"

New-Item -ItemType Directory -Force $AccDir   | Out-Null
New-Item -ItemType Directory -Force $ModelDir | Out-Null

# Build v2 manifest if missing (raisr accumulate requires manifest_version=2 with split field)
if (-not (Test-Path $TrainManifest)) {
    Write-Host "Building v2 G1 train manifest..." -ForegroundColor Yellow
    uv run --locked python tools/phase10_6_build_g1_train_manifest.py
    if ($LASTEXITCODE -ne 0) { throw "Failed to build G1 v2 manifest" }
}

function Run-Raisr([string[]]$argv) {
    uv run --locked python -c "from raisr.cli import main; import sys; sys.exit(main(sys.argv[1:]))" @argv
    if ($LASTEXITCODE -ne 0) { throw "raisr failed (exit $LASTEXITCODE): $($argv -join ' ')" }
}

Write-Host "=== Phase 10.5 G1 D1 Model Training ===" -ForegroundColor Cyan
Write-Host "Train manifest : $TrainManifest"
Write-Host "Accumulator dir: $AccDir"
Write-Host "Model dir      : $ModelDir"
Write-Host ""

if (-not (Test-Path $TrainManifest)) {
    Write-Error "G1 v2 train manifest missing: $TrainManifest"
    Write-Error "Run: python tools/phase10_6_build_g1_train_manifest.py"
    exit 1
}

# ----------------------------------------------------------------
# J10-D1-G1  (S9 dense, A1_S1_C1 = 1 bucket)  — fastest, run first
# ----------------------------------------------------------------
if (Test-Path "$ModelDir\j10_d1_g1.npz") {
    Write-Host "  j10_d1_g1.npz already exists — skipping" -ForegroundColor Cyan
} else {
    Write-Host "--- J10-D1-G1 accumulate (S9, A1S1C1) ---" -ForegroundColor Yellow
    Run-Raisr @(
        "accumulate",
        "--dataset", $TrainManifest,
        "--config", "configs/phase10_5_j10_d1_g1.toml",
        "--output", "$AccDir\j10_d1_g1_acc.npz",
        "--workers", "8"
    )

    Write-Host "--- J10-D1-G1 solve ---" -ForegroundColor Yellow
    Run-Raisr @(
        "solve",
        "--accumulator", "$AccDir\j10_d1_g1_acc.npz",
        "--output", "$ModelDir\j10_d1_g1.npz"
    )
    Write-Host "  j10_d1_g1.npz written" -ForegroundColor Green
}

# ----------------------------------------------------------------
# J9-D1-G1  (S25→D13 sparse, A1_S1_C1 = 1 bucket)
# ----------------------------------------------------------------
if (Test-Path "$ModelDir\j9_d1_g1.npz") {
    Write-Host "  j9_d1_g1.npz already exists — skipping" -ForegroundColor Cyan
} else {
    Write-Host "--- J9-D1-G1 accumulate (S25, A1S1C1) ---" -ForegroundColor Yellow
    Run-Raisr @(
        "accumulate",
        "--dataset", $TrainManifest,
        "--config", "configs/phase10_5_j9_d1_g1.toml",
        "--output", "$AccDir\j9_d1_g1_s25_acc.npz",
        "--workers", "8"
    )

    Write-Host "--- J9-D1-G1 project S25->D13 ---" -ForegroundColor Yellow
    Run-Raisr @(
        "project-accumulator",
        "--accumulator", "$AccDir\j9_d1_g1_s25_acc.npz",
        "--support", "d13",
        "--output", "$AccDir\j9_d1_g1_d13_acc.npz"
    )

    Write-Host "--- J9-D1-G1 solve ---" -ForegroundColor Yellow
    Run-Raisr @(
        "solve",
        "--accumulator", "$AccDir\j9_d1_g1_d13_acc.npz",
        "--output", "$ModelDir\j9_d1_g1.npz"
    )
    Write-Host "  j9_d1_g1.npz written" -ForegroundColor Green
}

# ----------------------------------------------------------------
# J7-D1-G1  (S25 dense, A8_S1_C1 = 8 buckets)
# ----------------------------------------------------------------
if (Test-Path "$ModelDir\j7_d1_g1.npz") {
    Write-Host "  j7_d1_g1.npz already exists — skipping" -ForegroundColor Cyan
} else {
    Write-Host "--- J7-D1-G1 accumulate (S25, A8S1C1) ---" -ForegroundColor Yellow
    Run-Raisr @(
        "accumulate",
        "--dataset", $TrainManifest,
        "--config", "configs/phase10_5_j7_d1_g1.toml",
        "--output", "$AccDir\j7_d1_g1_acc.npz",
        "--workers", "8"
    )

    Write-Host "--- J7-D1-G1 solve ---" -ForegroundColor Yellow
    Run-Raisr @(
        "solve",
        "--accumulator", "$AccDir\j7_d1_g1_acc.npz",
        "--output", "$ModelDir\j7_d1_g1.npz"
    )
    Write-Host "  j7_d1_g1.npz written" -ForegroundColor Green
}

# ----------------------------------------------------------------
# J0-D1-G1  (S25 dense, A8_S3_C2 = 48 buckets)
# This accumulator is reused by J3-D1-G1 (project to D13)
# ----------------------------------------------------------------
if ((Test-Path "$ModelDir\j0_d1_g1.npz") -and (Test-Path "$AccDir\j0_d1_g1_acc.npz")) {
    Write-Host "  j0_d1_g1.npz already exists — skipping accumulate/solve" -ForegroundColor Cyan
} else {
    Write-Host "--- J0-D1-G1 accumulate (S25, A8S3C2) ---" -ForegroundColor Yellow
    Run-Raisr @(
        "accumulate",
        "--dataset", $TrainManifest,
        "--config", "configs/phase10_5_j0_d1_g1.toml",
        "--output", "$AccDir\j0_d1_g1_acc.npz",
        "--workers", "8"
    )

    Write-Host "--- J0-D1-G1 solve ---" -ForegroundColor Yellow
    Run-Raisr @(
        "solve",
        "--accumulator", "$AccDir\j0_d1_g1_acc.npz",
        "--output", "$ModelDir\j0_d1_g1.npz"
    )
    Write-Host "  j0_d1_g1.npz written" -ForegroundColor Green
}

# ----------------------------------------------------------------
# J3-D1-G1  (D13 sparse, A8_S3_C2 = 48 buckets) — projects from J0
# ----------------------------------------------------------------
if (Test-Path "$ModelDir\j3_d1_g1.npz") {
    Write-Host "  j3_d1_g1.npz already exists — skipping" -ForegroundColor Cyan
} else {
    Write-Host "--- J3-D1-G1 project S25->D13 ---" -ForegroundColor Yellow
    Run-Raisr @(
        "project-accumulator",
        "--accumulator", "$AccDir\j0_d1_g1_acc.npz",
        "--support", "d13",
        "--output", "$AccDir\j3_d1_g1_d13_acc.npz"
    )

    Write-Host "--- J3-D1-G1 solve ---" -ForegroundColor Yellow
    Run-Raisr @(
        "solve",
        "--accumulator", "$AccDir\j3_d1_g1_d13_acc.npz",
        "--output", "$ModelDir\j3_d1_g1.npz"
    )
    Write-Host "  j3_d1_g1.npz written" -ForegroundColor Green
}

# ----------------------------------------------------------------
# Summary
# ----------------------------------------------------------------
Write-Host ""
Write-Host "=== G1 D1 Training Complete ===" -ForegroundColor Green
Write-Host "Models:"
Get-ChildItem "$ModelDir\*g1*.npz" | ForEach-Object {
    $m = $_.Name
    Write-Host "  $m"
}
