# Phase 9 User Actions

Actions required to adopt Phase 9 results in a production or integration environment.

---

## 1. Required Shaders

Build suppression-enabled DXIL for each model you intend to deploy.

The Phase 9 HLSL implementation is in `shaders/RAISRArtifactSuppression.hlsli`,
included by `shaders/RAISR.hlsl` unconditionally. The active suppression mode is
selected at compile time via the `RAISR_SUPPRESSION_MODE` define.

| Define | Mode | Shader variant |
|--------|------|----------------|
| `RAISR_SUPPRESSION_MODE=0` | P0 — identity (no suppression) | `raisr_raw.dxil` |
| `RAISR_SUPPRESSION_MODE=1` | P1 — hard clamp | `raisr_raw_p1.dxil` |
| `RAISR_SUPPRESSION_MODE=4` | P4 — adaptive gradient blend | `raisr_raw_p4.dxil` |
| `RAISR_SUPPRESSION_MODE=5` | P5 — chroma-preserving P1 | `raisr_raw_p5.dxil` |

**Production default**: `RAISR_SUPPRESSION_MODE=0` (P0, identity). No quality
trade-off; retains full RAISR sharpness.

**Artifact-reduction option**: `RAISR_SUPPRESSION_MODE=4` (P4_range). Best
artifact reduction with the smallest PSNR regression. Recommended if ringing
or overshoot near edges is visible in real content.

Compile the shaders using the existing DXC pipeline. The non-adaptive bypass
(`raisr_raw_nomad.dxil`) is unmodified for J9 and J10 and does not require
recompilation.

---

## 2. Selecting an Output Format

Three output formats are validated for production use:

| Format | Bytes/px | Quality vs RGBA32F | Use case |
|--------|----------|--------------------|----------|
| RGBA32F | 16 | Reference | Reference and HDR — numerically exact |
| RGBA16F | 8 | ~86.5 dB | Primary compact format — essentially lossless |
| RGBA8 | 4 | ~59.2 dB | LDR only; cannot represent values outside [0, 1] |
| R10G10B10A2 | 4 | ~73.0 dB | LDR compact 10-bit; UAV support required (confirmed on RTX 4070 Ti SUPER) |

**Recommended**: RGBA16F for all new integrations. It is 1.3–1.5× faster than
RGBA32F on bandwidth-limited hardware and is indistinguishable in practice.

**LDR-only integrations**: RGBA8 is acceptable if the downstream consumer
clips to [0, 1] anyway and minor quantization is tolerable.

**HDR or extended-range**: Use RGBA32F or RGBA16F. RGBA8 cannot represent
values outside [0, 1] and will silently clip HDR content.

Recompile the RAISR output shader with the appropriate `RAISR_OUTPUT_FORMAT`
define if your build system exposes it, or select the pre-compiled variant.

---

## 3. Recommended Runtime Profiles

Four validated runtime profiles are defined in
`outputs/phase9/final/runtime_profiles.json`:

| Profile | Model | Suppression | Format | When to use |
|---------|-------|-------------|--------|-------------|
| Reference | J9 | P0 | RGBA32F | Frozen numerical reference; regression baseline |
| Default | J9 | P0 | RGBA16F | Best reconstruction PSNR; compact lossless format |
| Experimental (opt-in) | J9 | P4_range | RGBA32F | Artifact reduction only — does not meet original acceptance budget |
| Performance | J9 | P0 | RGBA32F | Non-adaptive sparse model, lowest overhead |

**Note on P4_range**: P4_range does not meet the original ±0.05 dB acceptance budget
(ΔPSNR = -4.5 dB vs P0). It is not production-approved for the default configuration.
Use only where overshoot artifacts are explicitly unacceptable and the PSNR regression
is documented and accepted.

For a compact production format, replace RGBA32F with RGBA16F in any profile
above without measurable quality loss.

---

## 4. Cross-Workstation Validation (Deferred)

GPU numerical validation was completed on the LEMON workstation (RTX 4070 Ti SUPER).
All 5 models (J0, J3, J7, J9, J10), modes 0/1/4/5 — PASS, max_abs ≤ 3e-7.

Before deploying on additional GPUs, run:

```
uv run python tools/validate_phase9_suppression.py \
    --models J0 J3 J7 J9 J10 \
    --modes 0 1 4 5 \
    --adapter 0
```

Expected result: all cases PASS with max_abs ≤ 1e-3.

The RTX 4060 Ti and Intel UHD 770 were not available during Phase 9.
Cross-workstation coverage on those adapters is deferred.

---

## 5. Natural-Image Validation (Recommended before Production Approval)

Phase 9 quality evaluation used a 46-image synthetic suite only. For natural
images with real overshoot artifacts, the balance between suppression benefit
and PSNR regression may differ.

Before approving P4_range for production use on a specific content class, run
the quality evaluation on representative natural images from that class:

```
uv run python tools/run_phase9_quality.py \
    --image-dir <your-image-dir> \
    --models J9 J10 \
    --candidates p0 p4_range \
    --output-dir outputs/phase9/quality_natural
```

Compare the PSNR delta (P4_range vs P0) and artifact metrics against the
synthetic-suite results in `outputs/phase9/quality/quality_summary.json`.

---

## 6. Regression Suite

After any shader or coefficient change, run the full regression suite:

```
uv run pytest tests/ -v
```

All existing phase tests (phase5, phase6, phase7, phase8, phase8_5, phase9)
must pass. GPU tests require the built `raisr_gpu_test.exe`.

---

## 7. Summary of Production-Default Decisions

| Decision | Value | Rationale |
|----------|-------|-----------|
| Suppression mode | P0 (none) | No PSNR trade-off; suppression not justified by synthetic evaluation |
| Output format | RGBA16F | Essentially lossless; 1.3–1.5× bandwidth saving |
| Reference model | J9 | Best PSNR among non-adaptive sparse models |
| Suppression option | P4_range (opt-in) | Best artifact reduction if overshoot is visible in content |

See `docs/phase9_report.md` for the full evaluation results and
`outputs/phase9/final/runtime_profiles.json` for machine-readable profiles.
