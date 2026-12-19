#!/usr/bin/env pwsh
<#
.SYNOPSIS
Phase 10.6 — Perceptual Validation and Final Candidate Selection

.DESCRIPTION
Orchestrates all Phase 10.6 stages:
  EnvironmentCheck    — uv preflight: imports, weights, metric smoke test (run first)
  Audit               — Evidence audit and protocol freeze (10.6.1)
  TrainG1             — G1 town-disjoint model training (10.6.2)
  EvalTrackB          — Track B evaluation on held-out town08 (10.6.2)
  VerifyFsr1          — FSR1 implementation validation (10.6.3)
  Evaluate            — Full metric evaluation with bootstrap CIs (10.6.4)
  PrepareHumanReview  — Human preference trial manifest and viewer package (10.6.5)
  GenerateTrialImages — Generate upscaled images for all trial source frames (10.6.5)
  Temporal            — Motion-aware temporal and artifact analysis (10.6.6)
  SyntheticTemporal   — Synthetic subpixel motion tests (10.6.6 gap closure)
  BenchmarkGpu        — D3D12 GPU benchmark package (10.6.7)
  ImportGpu           — Import externally-collected GPU timing results
  Report              — Generate final report and completion gate

.PARAMETER Stage
Stage to run. Use 'All' to run all feasible stages in order.

.PARAMETER MaxImages
Limit evaluation to N images (smoke test). 0 = all.

.PARAMETER Workers
Number of parallel accumulation workers for training.

.EXAMPLE
.\scripts\Run-Phase10_6.ps1 -Stage EnvironmentCheck
.\scripts\Run-Phase10_6.ps1 -Stage Audit
.\scripts\Run-Phase10_6.ps1 -Stage TrainG1 -Workers 4
.\scripts\Run-Phase10_6.ps1 -Stage EvalTrackB
.\scripts\Run-Phase10_6.ps1 -Stage VerifyFsr1
.\scripts\Run-Phase10_6.ps1 -Stage Evaluate
.\scripts\Run-Phase10_6.ps1 -Stage PrepareHumanReview
.\scripts\Run-Phase10_6.ps1 -Stage GenerateTrialImages
.\scripts\Run-Phase10_6.ps1 -Stage Temporal
.\scripts\Run-Phase10_6.ps1 -Stage SyntheticTemporal
.\scripts\Run-Phase10_6.ps1 -Stage BenchmarkGpu
.\scripts\Run-Phase10_6.ps1 -Stage Report
.\scripts\Run-Phase10_6.ps1 -Stage All
.\scripts\Run-Phase10_6.ps1 -Stage SmokeTest

.NOTES
Requires:
  - uv (https://github.com/astral-sh/uv) — Python environment management
  - GameIR dataset at datasets/gameir/hr/ and datasets/gameir/lr/
  - Phase 10 models at outputs/phase10/polyphase_npz/
  - Phase 10.5 manifests at outputs/phase10_5/dataset/
  - Evaluation dependencies (flip-evaluator, lpips, DISTS-pytorch) installed via:
      uv sync --locked --group evaluation
  - GPU: D3D12 environment required for Stage BenchmarkGpu (BLOCKED without it)
#>
param(
    [ValidateSet("EnvironmentCheck", "Audit", "TrainG1", "EvalTrackB", "VerifyFsr1",
                 "Evaluate", "PrepareHumanReview", "GenerateTrialImages",
                 "Temporal", "SyntheticTemporal", "BenchmarkGpu",
                 "ImportGpu", "Report", "All", "SmokeTest")]
    [string]$Stage = "All",

    [int]$MaxImages = 0,
    [int]$Workers   = 2,
    [string]$ImportGpuResults = "",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

# Resolve root from script location so the script works from any working directory
$ROOT = (Split-Path -Parent $PSScriptRoot)
Set-Location $ROOT

# Verify uv is available
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Error "uv not found. Install from https://github.com/astral-sh/uv and ensure it is on PATH."
    exit 1
}

$ARTIFACTS  = "$ROOT\artifacts\phase10_6"
$OUTPUTS    = "$ROOT\outputs\phase10_6"
$MODELS_P10 = "$ROOT\outputs\phase10\polyphase_npz"
$MODELS_G1  = "$ROOT\outputs\phase10_5\models\polyphase_npz"
$MANIFEST_B = "$ROOT\outputs\phase10_5\dataset\d1_g1_test_manifest.jsonl"

function Step([string]$msg) { Write-Host "`n--- $msg ---" -ForegroundColor Cyan }
function OK([string]$msg)   { Write-Host "  OK: $msg"   -ForegroundColor Green }
function WARN([string]$msg) { Write-Host "  WARN: $msg" -ForegroundColor Yellow }
function BLOCKED([string]$msg) { Write-Host "  BLOCKED: $msg" -ForegroundColor Magenta }

function Py([string[]]$argv) {
    uv run --locked --group evaluation python @argv
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE): $($argv[0])" }
}

New-Item -ItemType Directory -Force $ARTIFACTS | Out-Null
New-Item -ItemType Directory -Force $OUTPUTS   | Out-Null

# ============================================================
# Environment Check / Preflight
# ============================================================
function Stage-EnvironmentCheck {
    Step "Environment preflight — imports, weights, metric smoke test"

    $preflight_script = @'
import sys, json, datetime, pathlib, tempfile, numpy as np

ROOT = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])

results = {
    "generated_at": datetime.datetime.utcnow().isoformat() + "Z",
    "python": sys.version,
    "executable": sys.executable,
    "checks": []
}

def chk(name, ok, detail=""):
    results["checks"].append({"name": name, "ok": ok, "detail": detail})
    status = "OK  " if ok else "FAIL"
    print(f"  [{status}] {name}: {detail}")

# --- core dependencies ---
try:
    import numpy; chk("numpy", True, numpy.__version__)
except Exception as e: chk("numpy", False, str(e))

try:
    import scipy; chk("scipy", True, scipy.__version__)
except Exception as e: chk("scipy", False, str(e))

try:
    import PIL; chk("pillow", True, PIL.__version__)
except Exception as e: chk("pillow", False, str(e))

try:
    import skimage; chk("scikit-image", True, skimage.__version__)
except Exception as e: chk("scikit-image", False, str(e))

# --- evaluation dependencies ---
try:
    import flip_evaluator; chk("flip-evaluator", True, "imported")
except Exception as e: chk("flip-evaluator", False, str(e))

try:
    import torch; chk("torch", True, torch.__version__)
except Exception as e: chk("torch", False, str(e))

try:
    import lpips; chk("lpips", True, "imported")
except Exception as e: chk("lpips", False, str(e))

try:
    from DISTS_pytorch import DISTS; chk("DISTS-pytorch", True, "imported")
except Exception as e: chk("DISTS-pytorch", False, str(e))

# --- raisr package ---
try:
    sys.path.insert(0, str(ROOT))
    from raisr.polyphase.model import load_polyphase_model
    chk("raisr.polyphase.model", True, "imported")
except Exception as e: chk("raisr.polyphase.model", False, str(e))

try:
    sys.path.insert(0, str(ROOT / "tools"))
    from evaluation.perceptual.metrics import metric_availability
    avail = metric_availability()
    chk("metrics.metric_availability", True, str(avail))
except Exception as e: chk("metrics.metric_availability", False, str(e))

# --- smoke test: metrics on deterministic image pairs ---
print("\n  Metric smoke test on synthetic 64x64 images...")
try:
    rng = np.random.default_rng(42)
    ref = rng.random((64, 64, 3), dtype=np.float32)
    pred_identical = ref.copy()
    pred_perturbed = np.clip(ref + rng.normal(0, 0.05, ref.shape).astype(np.float32), 0, 1)

    from evaluation.perceptual.metrics import psnr_luma, ssim, flip_ldr, lpips_distance, dists_distance, edge_rmse

    psnr_id = psnr_luma(ref, pred_identical, border=0)
    psnr_pt = psnr_luma(ref, pred_perturbed, border=0)
    chk("psnr_identical_is_inf", psnr_id == float("inf"), f"got {psnr_id}")
    chk("psnr_perturbed_finite", np.isfinite(psnr_pt) and psnr_pt > 0, f"got {psnr_pt:.2f} dB")

    ssim_id = ssim(ref, pred_identical, border=0)
    ssim_pt = ssim(ref, pred_perturbed, border=0)
    chk("ssim_identical_near_1", ssim_id is not None and ssim_id > 0.99, f"got {ssim_id:.4f}")
    chk("ssim_perturbed_lt_identical", ssim_pt is not None and ssim_pt < ssim_id, f"got {ssim_pt:.4f}")

    flip_id = flip_ldr(ref, pred_identical, border=0)
    flip_pt = flip_ldr(ref, pred_perturbed, border=0)
    chk("flip_identical_near_0", flip_id is not None and flip_id < 0.01, f"got {flip_id}")
    chk("flip_perturbed_gt_identical", flip_pt is not None and flip_pt > flip_id, f"got {flip_pt}")

    lp_id = lpips_distance(ref, pred_identical, border=0)
    lp_pt = lpips_distance(ref, pred_perturbed, border=0)
    chk("lpips_identical_near_0", lp_id is not None and lp_id < 0.05, f"got {lp_id}")
    chk("lpips_perturbed_gt_identical", lp_pt is not None and lp_pt > lp_id, f"got {lp_pt}")

    di_id = dists_distance(ref, pred_identical, border=0)
    di_pt = dists_distance(ref, pred_perturbed, border=0)
    chk("dists_identical_near_0", di_id is not None and di_id < 0.05, f"got {di_id}")
    chk("dists_perturbed_gt_identical", di_pt is not None and di_pt > di_id, f"got {di_pt}")

except Exception as e:
    chk("metric_smoke_test", False, str(e))

# --- dataset path check ---
hr_dir = ROOT / "datasets" / "gameir" / "hr"
lr_dir = ROOT / "datasets" / "gameir" / "lr"
chk("gameir_hr_dir", hr_dir.exists(), str(hr_dir))
chk("gameir_lr_dir", lr_dir.exists(), str(lr_dir))

manifest = ROOT / "outputs" / "phase10_5" / "dataset" / "d1_g1_test_manifest.jsonl"
chk("track_b_manifest", manifest.exists(), str(manifest))

# --- summary ---
n_ok = sum(1 for c in results["checks"] if c["ok"])
n_fail = sum(1 for c in results["checks"] if not c["ok"])
results["summary"] = {"ok": n_ok, "fail": n_fail, "pass": n_fail == 0}
print(f"\n  Result: {n_ok} OK, {n_fail} FAIL")

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(results, indent=2))
print(f"  Preflight report: {out_path}")

sys.exit(0 if n_fail == 0 else 1)
'@

    $tmpScript = [System.IO.Path]::GetTempFileName() + ".py"
    $preflight_script | Set-Content $tmpScript -Encoding UTF8

    $preflightOut = "$ARTIFACTS\preflight_report.json"
    uv run --locked --group evaluation python $tmpScript $ROOT $preflightOut
    $exitCode = $LASTEXITCODE
    Remove-Item $tmpScript -ErrorAction SilentlyContinue

    if ($exitCode -ne 0) {
        WARN "Preflight had failures — check $preflightOut"
    } else {
        OK "Preflight PASS — all checks passed"
    }
}

# ============================================================
# Audit (10.6.1)
# ============================================================
function Stage-Audit {
    Step "10.6.1 — Evidence audit and protocol freeze"
    if (Test-Path "$ARTIFACTS\audit.csv") {
        OK "audit.csv already exists"
    } else {
        WARN "audit.csv missing — run tools/phase10_6_build_g1_train_manifest.py and audit manually"
    }
    if (Test-Path "$ARTIFACTS\protocol.json") {
        OK "protocol.json frozen"
    } else {
        WARN "protocol.json missing"
    }
}

# ============================================================
# G1 Training (10.6.2a)
# ============================================================
function Stage-TrainG1 {
    Step "10.6.2 — G1 town-disjoint model training"

    # Build v2 manifest if needed
    if (-not (Test-Path "$ROOT\outputs\phase10_5\dataset\d1_g1_train_v2.jsonl")) {
        Step "Building v2 G1 manifest..."
        Py @("tools/phase10_6_build_g1_train_manifest.py")
    }

    if ((Test-Path "$MODELS_G1\j3_d1_g1.npz") -and (Test-Path "$MODELS_G1\j9_d1_g1.npz") -and -not $Force) {
        OK "G1 models already exist (j3_d1_g1.npz + j9_d1_g1.npz). Use -Force to retrain."
        return
    }

    Write-Host "Launching G1 training (this may take 30-120 min)..." -ForegroundColor Yellow
    & "$ROOT\scripts\Run-Phase10_5-G1Training.ps1"
    if ($LASTEXITCODE -ne 0) { throw "G1 training failed" }

    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { OK "j3_d1_g1.npz written" } else { WARN "j3_d1_g1.npz missing" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { OK "j9_d1_g1.npz written" } else { WARN "j9_d1_g1.npz missing" }
}

# ============================================================
# Track B Evaluation (10.6.2b)
# ============================================================
function Stage-EvalTrackB {
    Step "10.6.2 — Track B evaluation (town08 held-out)"
    New-Item -ItemType Directory -Force "$OUTPUTS\metrics\track_b" | Out-Null

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_r1:$MODELS_P10\j3_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz",
        "j9_d1:$MODELS_P10\j9_d1.npz"
    )
    # Add G1 models if they exist
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { $models += "g1_j9_d1:$MODELS_G1\j9_d1_g1.npz" }

    $trackBOut = "$OUTPUTS\metrics\track_b"
    $argv = @(
        "tools/phase10_6_track_b_eval.py",
        "--manifest", $MANIFEST_B,
        "--models"
    ) + $models + @(
        "--output-dir", $trackBOut
    )
    if ($MaxImages -gt 0) { $argv += @("--max-images", "$MaxImages") }

    Py $argv
    OK "Track B evaluation complete"
}

# ============================================================
# FSR1 Validation (10.6.3)
# ============================================================
function Stage-VerifyFsr1 {
    Step "10.6.3 — FSR1 implementation validation"
    Py @(
        "tools/phase10_6_fsr1_validation.py",
        "--output", "$ARTIFACTS\fsr1_reference"
    )
    BLOCKED "GPU reference not available — results remain PROVISIONAL"
    OK "Synthetic fixture validation complete; see artifacts/phase10_6/fsr1_reference/"
}

# ============================================================
# Full Evaluation with Bootstrap CIs (10.6.4)
# ============================================================
function Stage-Evaluate {
    Step "10.6.4 — Full metrics and paired bootstrap statistics"

    $trackbCsv = "$OUTPUTS\metrics\track_b\per_frame.csv"
    if (-not (Test-Path $trackbCsv)) {
        WARN "Track B per_frame.csv missing — run Stage EvalTrackB first"
        return
    }

    New-Item -ItemType Directory -Force "$OUTPUTS\metrics\bootstrap" | Out-Null
    Py @(
        "tools/phase10_6_bootstrap_stats.py",
        "--per-frame", $trackbCsv,
        "--output-dir", "$OUTPUTS\metrics\bootstrap"
    )
    OK "Bootstrap statistics written to outputs/phase10_6/metrics/bootstrap/"
}

# ============================================================
# Human Review Package (10.6.5)
# ============================================================
function Stage-PrepareHumanReview {
    Step "10.6.5 — Human preference evaluation package"
    Py @(
        "tools/phase10_6_human_review_package.py",
        "--output", "$ARTIFACTS\human_review"
    )
    BLOCKED "No trials collected. Launch viewer per artifacts/phase10_6/human_review/viewer_instructions.md"
}

# ============================================================
# Temporal Analysis (10.6.6)
# ============================================================
function Stage-Temporal {
    Step "10.6.6 — Motion-aware temporal and artifact analysis"
    New-Item -ItemType Directory -Force "$ARTIFACTS\temporal" | Out-Null

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_r1:$MODELS_P10\j3_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz",
        "j9_d1:$MODELS_P10\j9_d1.npz"
    )
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { $models += "g1_j9_d1:$MODELS_G1\j9_d1_g1.npz" }

    $argv = @(
        "tools/phase10_6_temporal_eval.py",
        "--manifest", $MANIFEST_B,
        "--models"
    ) + $models + @(
        "--output-dir", "$ARTIFACTS\temporal"
    )
    if ($MaxImages -gt 0) { $argv += @("--max-sequences", "$MaxImages") }

    Py $argv
    OK "Temporal analysis written to artifacts/phase10_6/temporal/"
}

# ============================================================
# Generate Trial Images (10.6.5 — image generation for viewer)
# ============================================================
function Stage-GenerateTrialImages {
    Step "10.6.5 — Generate trial images for human preference viewer"

    $manifestPath = "$ARTIFACTS\human_review\trial_manifest_internal.json"
    if (-not (Test-Path $manifestPath)) {
        WARN "trial_manifest_internal.json not found — run Stage PrepareHumanReview first"
        return
    }

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz",
        "j9_d1:$MODELS_P10\j9_d1.npz"
    )
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { $models += "g1_j9_d1:$MODELS_G1\j9_d1_g1.npz" }

    $argv = @(
        "tools/phase10_6_generate_trial_images.py",
        "--manifest",   $manifestPath,
        "--output-dir", "$ARTIFACTS\human_review\images",
        "--test-manifest", $MANIFEST_B,
        "--models"
    ) + $models

    Py $argv
    OK "Trial images written to artifacts/phase10_6/human_review/images/"
}

# ============================================================
# Synthetic Temporal Tests (10.6.6 gap closure)
# ============================================================
function Stage-SyntheticTemporal {
    Step "10.6.6 — Synthetic subpixel motion temporal tests"

    $models = @(
        "j10_r1:$MODELS_P10\j10_r1.npz",
        "j3_r1:$MODELS_P10\j3_r1.npz",
        "j3_d1:$MODELS_P10\j3_d1.npz"
    )
    if (Test-Path "$MODELS_G1\j3_d1_g1.npz") { $models += "g1_j3_d1:$MODELS_G1\j3_d1_g1.npz" }
    if (Test-Path "$MODELS_G1\j9_d1_g1.npz") { $models += "g1_j9_d1:$MODELS_G1\j9_d1_g1.npz" }

    $argv = @(
        "tools/phase10_6_synthetic_temporal.py",
        "--output-dir", "$ARTIFACTS\temporal_synthetic",
        "--models"
    ) + $models

    Py $argv
    OK "Synthetic temporal results written to artifacts/phase10_6/temporal_synthetic/"
}

# ============================================================
# GPU Benchmark Package (10.6.7)
# ============================================================
function Stage-BenchmarkGpu {
    Step "10.6.7 — D3D12 GPU benchmark package"
    Py @(
        "tools/phase10_6_gpu_benchmark_package.py",
        "--output", "$ARTIFACTS\gpu"
    )
    BLOCKED "GPU benchmark requires D3D12 environment. See artifacts/phase10_6/gpu/run_instructions.md"
}

function Stage-ImportGpu {
    Step "10.6.7 — Import GPU benchmark results"
    if (-not $ImportGpuResults) {
        Write-Error "Specify -ImportGpuResults <path_to_results.json>"
        return
    }
    Py @(
        "tools/phase10_6_gpu_benchmark_package.py",
        "--import-results", $ImportGpuResults,
        "--output", "$ARTIFACTS\gpu"
    )
    OK "GPU results imported"
}

# ============================================================
# Report and Completion Gate (10.6.8)
# ============================================================
function Stage-Report {
    Step "10.6.8 — Final report and completion gate"
    Py @(
        "tools/phase10_6_completion_gate.py",
        "--output", "$ARTIFACTS\completion.json"
    )
    Py @(
        "tools/phase10_6_report.py",
        "--output", "docs/phase10_6_report.md"
    )
    OK "Report written to docs/phase10_6_report.md"
}

# ============================================================
# Smoke test
# ============================================================
function Stage-SmokeTest {
    Step "Smoke test (n=2 images)"
    $MaxImages = 2
    Stage-VerifyFsr1
    Stage-EvalTrackB
    OK "Smoke test complete"
}

# ============================================================
# Dispatch
# ============================================================
switch ($Stage) {
    "EnvironmentCheck"    { Stage-EnvironmentCheck }
    "Audit"               { Stage-Audit }
    "TrainG1"             { Stage-TrainG1 }
    "EvalTrackB"          { Stage-EvalTrackB }
    "VerifyFsr1"          { Stage-VerifyFsr1 }
    "Evaluate"            { Stage-Evaluate }
    "PrepareHumanReview"  { Stage-PrepareHumanReview }
    "GenerateTrialImages" { Stage-GenerateTrialImages }
    "Temporal"            { Stage-Temporal }
    "SyntheticTemporal"   { Stage-SyntheticTemporal }
    "BenchmarkGpu"        { Stage-BenchmarkGpu }
    "ImportGpu"           { Stage-ImportGpu }
    "Report"              { Stage-Report }
    "SmokeTest"           { Stage-SmokeTest }
    "All" {
        Stage-EnvironmentCheck
        Stage-Audit
        Stage-TrainG1
        Stage-EvalTrackB
        Stage-VerifyFsr1
        Stage-Evaluate
        Stage-PrepareHumanReview
        Stage-GenerateTrialImages
        Stage-Temporal
        Stage-SyntheticTemporal
        Stage-BenchmarkGpu
        Stage-Report
    }
}
Write-Host ""
Write-Host "Phase 10.6 stage '$Stage' complete." -ForegroundColor Green
