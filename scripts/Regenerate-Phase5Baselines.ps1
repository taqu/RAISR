#!/usr/bin/env pwsh
<#
.SYNOPSIS
Regenerate Phase 5 frozen baseline models on synthetic data.

.DESCRIPTION
Produces the five Phase 5 reference models (J0, J3, J7, J9, J10) from scratch
using synthetic HR images so that Run-Phase10Evaluation.ps1 can compare Phase 10
R1 models against them.

Models produced:
  J0  - S25 dense, 8x3x2 = 48 hashes
  J3  - D13 sparse (projected from J0 S25-A8S3C2), 48 hashes
  J7  - D13 sparse (projected from S25-A8S1C1), 8 hashes (angle only)
  J9  - D13 sparse (projected from S25-A1S1C1), 1 hash  (non-adaptive)
  J10 - S9  dense 3x3, 1 hash (non-adaptive)

After this script completes, run Run-Phase10Evaluation.ps1.
#>
$ErrorActionPreference = "Stop"
$PY   = "D:\Projects\Cpp\RAISR\.venv\Scripts\python.exe"
$ROOT = "D:\Projects\Cpp\RAISR"
Set-Location $ROOT

function Run-Raisr([string[]]$argv) {
    & $PY -c "from raisr.cli import main; import sys; sys.exit(main(sys.argv[1:]))" @argv
    if ($LASTEXITCODE -ne 0) { throw "raisr failed (exit $LASTEXITCODE): $($argv -join ' ')" }
}

# ----------------------------------------------------------------
# 1. Generate synthetic HR images (200 x 128x128)
# ----------------------------------------------------------------
Write-Host "`n=== Step 1: Generating synthetic HR images ===" -ForegroundColor Cyan
& $PY -c @"
from raisr.synthetic import generate_suite
from raisr.image_io import save_image
import numpy as np
from pathlib import Path

out = Path('outputs/phase5_synth_hr')
out.mkdir(parents=True, exist_ok=True)
imgs = generate_suite(128, 128, seed=123, scenes=200)
# generate_suite returns a dict[str, ndarray]
for name, img in imgs.items():
    safe_name = name.replace('/', '_').replace('\\', '_')
    save_image(out / f'{safe_name}.png', img)
print(f'Generated {len(imgs)} images -> {out}')
"@
if ($LASTEXITCODE -ne 0) { throw "Synthetic image generation failed (exit $LASTEXITCODE)" }

# ----------------------------------------------------------------
# 2. Prepare dataset
# ----------------------------------------------------------------
Write-Host "`n=== Step 2: Preparing dataset ===" -ForegroundColor Cyan
Run-Raisr @(
    "prepare",
    "--input",           "outputs/phase5_synth_hr",
    "--output",          "outputs/phase5_synth_data",
    "--dataset-type",    "folder",
    "--category",        "synthetic",
    "--degradation",     "bicubic_aa",
    "--val-fraction",    "0.1",
    "--test-fraction",   "0.1",
    "--seed",            "42"
)

# ----------------------------------------------------------------
# 3. Train models
# ----------------------------------------------------------------
New-Item -ItemType Directory -Force "outputs/phase5/training" | Out-Null
New-Item -ItemType Directory -Force "outputs/phase5/models"   | Out-Null

# --- J0: S25 dense, 8x3x2 = 48 hashes ---
Write-Host "`n=== Step 3a: J0 — S25 dense, 8x3x2 ===" -ForegroundColor Cyan
Run-Raisr @(
    "accumulate",
    "--dataset",   "outputs/phase5_synth_data",
    "--config",    "configs/phase10_j0_r1.toml",
    "--output",    "outputs/phase5/training/j0_acc.npz",
    "--split",     "train"
)
Run-Raisr @(
    "solve",
    "--accumulator", "outputs/phase5/training/j0_acc.npz",
    "--output",      "outputs/phase5/models/j0.npz"
)

# --- J10: S9 dense 3x3, 1x1x1 = 1 hash ---
Write-Host "`n=== Step 3b: J10 — S9 dense 3x3, 1x1x1 ===" -ForegroundColor Cyan
Run-Raisr @(
    "accumulate",
    "--dataset",   "outputs/phase5_synth_data",
    "--config",    "configs/phase10_j10_r1.toml",
    "--output",    "outputs/phase5/training/j10_acc.npz",
    "--split",     "train"
)
Run-Raisr @(
    "solve",
    "--accumulator", "outputs/phase5/training/j10_acc.npz",
    "--output",      "outputs/phase5/models/j10.npz"
)

# --- J7: D13 sparse projected from S25-A8S1C1, 8x1x1 = 8 hashes ---
Write-Host "`n=== Step 3c: J7 — D13 sparse (S25-A8S1C1 -> project D13), 8x1x1 ===" -ForegroundColor Cyan
Run-Raisr @(
    "accumulate",
    "--dataset",   "outputs/phase5_synth_data",
    "--config",    "configs/phase10_j7_r1.toml",
    "--output",    "outputs/phase5/training/j7_s25_acc.npz",
    "--split",     "train"
)
Run-Raisr @(
    "project-accumulator",
    "--accumulator", "outputs/phase5/training/j7_s25_acc.npz",
    "--support",     "d13",
    "--output",      "outputs/phase5/training/j7_d13_acc.npz"
)
Run-Raisr @(
    "solve",
    "--accumulator", "outputs/phase5/training/j7_d13_acc.npz",
    "--output",      "outputs/phase5/models/j7.npz"
)

# --- J9: D13 sparse projected from S25-A1S1C1, 1x1x1 = 1 hash ---
Write-Host "`n=== Step 3d: J9 — D13 sparse (S25-A1S1C1 -> project D13), 1x1x1 ===" -ForegroundColor Cyan
Run-Raisr @(
    "accumulate",
    "--dataset",   "outputs/phase5_synth_data",
    "--config",    "configs/phase10_j9_r1.toml",
    "--output",    "outputs/phase5/training/j9_s25_acc.npz",
    "--split",     "train"
)
Run-Raisr @(
    "project-accumulator",
    "--accumulator", "outputs/phase5/training/j9_s25_acc.npz",
    "--support",     "d13",
    "--output",      "outputs/phase5/training/j9_d13_acc.npz"
)
Run-Raisr @(
    "solve",
    "--accumulator", "outputs/phase5/training/j9_d13_acc.npz",
    "--output",      "outputs/phase5/models/j9.npz"
)

# --- J3: D13 sparse projected from J0 S25-A8S3C2, 8x3x2 = 48 hashes (reuse j0_acc) ---
Write-Host "`n=== Step 3e: J3 — D13 sparse (J0 S25-A8S3C2 -> project D13), 8x3x2 ===" -ForegroundColor Cyan
Run-Raisr @(
    "project-accumulator",
    "--accumulator", "outputs/phase5/training/j0_acc.npz",
    "--support",     "d13",
    "--output",      "outputs/phase5/training/j3_d13_acc.npz"
)
Run-Raisr @(
    "solve",
    "--accumulator", "outputs/phase5/training/j3_d13_acc.npz",
    "--output",      "outputs/phase5/models/j3.npz"
)

# ----------------------------------------------------------------
# 4. Export runtime models
# ----------------------------------------------------------------
Write-Host "`n=== Step 4: Exporting runtime models ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force "outputs/phase5/runtime_models" | Out-Null

foreach ($job in @(
    @{ Model="outputs/phase5/models/j0.npz";  Id="J0";  Out="outputs/phase5/runtime_models/J0"  },
    @{ Model="outputs/phase5/models/j3.npz";  Id="J3";  Out="outputs/phase5/runtime_models/J3"  },
    @{ Model="outputs/phase5/models/j7.npz";  Id="J7";  Out="outputs/phase5/runtime_models/J7"  },
    @{ Model="outputs/phase5/models/j9.npz";  Id="J9";  Out="outputs/phase5/runtime_models/J9"  },
    @{ Model="outputs/phase5/models/j10.npz"; Id="J10"; Out="outputs/phase5/runtime_models/J10" }
)) {
    Write-Host "  Exporting $($job.Id) ..."
    & $PY tools/export_phase10_models.py `
        --model  $job.Model `
        --id     $job.Id `
        --output $job.Out
    if ($LASTEXITCODE -ne 0) { throw "export failed for $($job.Id) (exit $LASTEXITCODE)" }
}

# ----------------------------------------------------------------
# 5. Wrap as polyphase .npz
# ----------------------------------------------------------------
Write-Host "`n=== Step 5: Wrapping as polyphase .npz ===" -ForegroundColor Cyan
& $PY tools/wrap_runtime_as_polyphase.py --all-phase5
if ($LASTEXITCODE -ne 0) { throw "wrap phase5 failed (exit $LASTEXITCODE)" }

# ----------------------------------------------------------------
Write-Host "`n=== Phase 5 Baseline Regeneration Complete ===" -ForegroundColor Green
Write-Host "Runtime models : outputs/phase5/runtime_models/"
Write-Host "Polyphase .npz : outputs/phase5/polyphase_npz/"
Write-Host ""
Write-Host "You can now run scripts/Run-Phase10Evaluation.ps1"
