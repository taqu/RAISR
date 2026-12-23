<#
Phase 10.6.1 - GPU benchmark integrity and numerical validation. Run from anywhere; paths are resolved from this script.

  .\scripts\Run-Phase10_6_1.ps1 -Mode Preflight                  # build 4 specializations, probe, shader audit
  .\scripts\Run-Phase10_6_1.ps1 -Mode Validate   -RunDir <dir>   # numerical comparisons (+ debug-layer pass)
  .\scripts\Run-Phase10_6_1.ps1 -Mode Benchmark  -Seed 1061      # original-order protocol once, then audited protocol
  .\scripts\Run-Phase10_6_1.ps1 -Mode Investigate -Seed 1061     # 4K blocks, controls, PIX capture
  .\scripts\Run-Phase10_6_1.ps1 -Mode All        -Seed 1061

-RunDir   artifacts\phase10_6_1\<run-id>; a new timestamped one by default. A protocol is never appended to.
-CpuOnly  unit tests and, with -RunDir, regeneration of all tables from saved evidence (no GPU).
-Probe    with -Mode Preflight, one model only: -Probe j3_d1
#>
[CmdletBinding()]
param(
    [ValidateSet('Preflight','Validate','Benchmark','Investigate','All')][string]$Mode = 'All',
    [int]$Seed = 1061,
    [string]$RunDir,
    [ValidateRange(0,64)][int]$AdapterIndex,
    [ValidateSet('j10_r1','j3_r1','j3_d1','j9_d1')][string]$Probe,
    [switch]$SkipBuild,
    [switch]$CpuOnly
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
if (!$RunDir) { $RunDir = Join-Path $Root ('artifacts\phase10_6_1\' + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
$RunDir = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RunDir)
$Logs = Join-Path $RunDir 'logs'
New-Item -ItemType Directory -Force $Logs | Out-Null
$Models = [ordered]@{ j10_r1 = 'J10-R1'; j3_r1 = 'J3-R1'; j3_d1 = 'J3-D1'; j9_d1 = 'J9-D1' }
$Failed = @()

# Runs a command, persisting the exact arguments, stdout and stderr. A nonzero exit stops unless -Keep.
function Invoke-Step {
    param([string]$Name, [string]$Program, [string[]]$ArgList, [switch]$Keep)
    $log = Join-Path $Logs ("{0}-{1}.log" -f (Get-Date -Format 'HHmmssfff'), $Name)
    "$Program $($ArgList -join ' ')" | Set-Content $log
    Write-Host "== $Name`: $Program $($ArgList -join ' ')"
    $ErrorActionPreference = 'Continue'
    $PSNativeCommandUseErrorActionPreference = $false
    & $Program @ArgList 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Out-Host
    $code = $LASTEXITCODE
    "exit=$code" | Add-Content $log
    if ($code -ne 0) {
        if (!$Keep) { throw "$Name failed with exit $code. Log: $log" }
        $script:Failed += "$Name (exit $code, $log)"
    }
}
function Invoke-Py { param([string]$Name, [string[]]$ArgList, [switch]$Keep) Invoke-Step $Name 'uv' (@('run','python') + $ArgList) -Keep:$Keep }

if ($CpuOnly) {
    Invoke-Py 'tests' @('-m','pytest','tests/unit/phase10_6_1','-q')
    if (Test-Path (Join-Path $RunDir 'audited\plan.json')) { Invoke-Py 'analyze' @('-m','tools.phase10_6_1.analyze','--run',$RunDir) }
    return
}
$adapter = @()
if ($PSBoundParameters.ContainsKey('AdapterIndex')) { $adapter = @('--adapter-index', "$AdapterIndex") }

function Invoke-Build {
    if ($SkipBuild) { return }
    foreach ($id in $Models.Keys) {
        $build = Join-Path $Root "build-p1061-$id"
        $model = Join-Path $Root "outputs\phase10\runtime_models\$($Models[$id])"
        foreach ($f in 'metadata.json','weights_fp32.bin') {
            if (!(Test-Path (Join-Path $model $f))) { throw "Missing model file: $(Join-Path $model $f)" }
        }
        Invoke-Step "configure-$id" 'cmake' @('-S',$Root,'-B',$build,"-DRAISR_MODEL_DIR:PATH=$model",'-DRAISR_BUILD_STUDIO=OFF','-DCMAKE_BUILD_TYPE=Release')
        Invoke-Step "build-$id" 'cmake' @('--build',$build,'--config','Release')
    }
}

if ($Mode -in 'Preflight','All') {
    Invoke-Build
    Invoke-Py 'tests' @('-m','pytest','tests/unit/phase10_6_1','-q')
    $probeArgs = @('-m','tools.phase10_6_1.bench','--run',(Join-Path $RunDir 'preflight'),'--protocol','probe') + $adapter
    if ($Probe) { $probeArgs += @('--models', $Probe) }
    Invoke-Py 'probe' $probeArgs
    Invoke-Py 'shader-audit' @('-m','tools.phase10_6_1.shader_audit','--run',$RunDir)
}
if ($Mode -in 'Validate','All') {
    # Exit 1 = recorded comparison failures; keep going so that timing evidence is still collected.
    Invoke-Py 'validate' (@('-m','tools.phase10_6_1.validate','--run',$RunDir) + $adapter) -Keep
    Invoke-Py 'validate-debuglayer' (@('-m','tools.phase10_6_1.validate','--run',$RunDir,'--debug-layer') + $adapter) -Keep
}
if ($Mode -in 'Benchmark','All') {
    foreach ($p in 'legacy','audited') {
        Invoke-Py "bench-$p" (@('-m','tools.phase10_6_1.bench','--run',$RunDir,'--protocol',$p,'--seed',"$Seed") + $adapter)
    }
}
if ($Mode -in 'Investigate','All') {
    Invoke-Py 'bench-investigation' (@('-m','tools.phase10_6_1.bench','--run',$RunDir,'--protocol','investigation','--seed',"$Seed") + $adapter)
    Invoke-Py 'pix' @('-m','tools.phase10_6_1.pix','--run',$RunDir)
}
if ($Mode -in 'Benchmark','Investigate','All') { Invoke-Py 'analyze' @('-m','tools.phase10_6_1.analyze','--run',$RunDir) }
Invoke-Py 'manifest' @('-m','tools.phase10_6_1.manifest','--run',$RunDir)

Write-Host "Run directory: $RunDir"
if ($Failed) { Write-Host "FAILED steps:`n  $($Failed -join "`n  ")"; exit 1 }
