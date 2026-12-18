# Phase 10 Recommendation — Production Integration and Deployment

Based on Phase 9 findings.

---

## 1. Summary

Phase 9b completed the following additional validation on the LEMON workstation
(RTX 4070 Ti SUPER):
- GPU numerical validation extended to all 5 models, modes 0/1/4/5 — all PASS
- R10G10B10A2 D3D12 capability confirmed; DXIL compiled for all 5 models
- Format quality evaluated (CPU simulation): RGBA16F ~86.5 dB, RGBA8 ~59.2 dB, R10G10B10A2 ~73.0 dB
- A9 gradient metric corrected: RAISR is over-sharpened vs HR GT (J9=1.306×, J10=1.457×)
- Gradient detail retention for P4_range: 68–74% of P0 (not 73–85% as previously claimed)
- Original ±0.05 dB acceptance budget preserved; bicubic-relative budget is exploratory only
- Performance benchmarks completed for all 5 models at 1080p/1440p/4K

**Production-ready decision**: Retain P0 (no suppression) as the production
default. Expose P4_range as an opt-in mode. RGBA16F is the recommended compact
output format.

Phase 10 scope: integrate these decisions into the production build, complete
deferred cross-workstation validation, and perform natural-image evaluation.

---

## 2. Priorities

### Priority 1 — RGBA16F Output Format

**Status**: Validated, production candidate.

RGBA16F is essentially lossless (quantization error ~6×10⁻⁵ at 0.5; ~86 dB
PSNR vs RGBA32F) and reduces output bandwidth by 2×. On bandwidth-limited
hardware (RTX 4070 Ti SUPER) this translates to a 1.3–1.5× speedup.

**Action**: Make RGBA16F the default output format in the production build.
Retain RGBA32F as an explicit override for numerical reference and HDR
applications requiring values outside [0, 1].

RGBA8 remains available for LDR-only pipelines where downstream consumers clip
anyway and the additional bandwidth saving is worthwhile.

### Priority 2 — P4_range Suppression as Opt-In Mode

**Status**: Best suppression candidate; not justified as default.

P4_range fails the original ±0.05 dB acceptance budget (ΔPSNR = -4.5 dB vs P0).
Under an exploratory bicubic-relative criterion, it passes for J9 (36.73 dB vs
bicubic 36.63 dB) but fails for J10 (36.28 dB vs bicubic 36.63 dB). It retains
68–74% of P0 gradient detail (vs bilinear). When compared against HR GT, RAISR
P0 is over-sharpened (J9=1.306×, J10=1.457×); P4_range reduces this sharpening.

No suppression candidate passes the original ±0.05 dB PSNR budget vs P0
because suppression blends RAISR output toward bilinear, and RAISR substantially
outperforms bilinear in PSNR. The PSNR trade-off is inherent to suppression.

**Action**: Expose P4_range as an opt-in runtime flag (e.g., `--suppression p4`).
Keep P0 (no suppression) as the default. Document the trade-off.

P1 and P5 are rejected — worst PSNR regression (−5.8 dB) and worst detail loss
with no benefit over P4_range.

### Priority 3 — Cross-Workstation GPU Validation

**Status**: RTX 4070 Ti SUPER validated (Phase 9b). RTX 4060 Ti and Intel UHD 770 not available.

**Action**: Run `tools/validate_phase9_suppression.py --models J0 J3 J7 J9 J10 --modes 0 1 4 5`
on the RTX 4060 Ti and Intel UHD 770 when available. Expected: all cases PASS
with max_abs ≤ 1e-3.

Intel UHD 770 integrated GPU behavior has not been measured for suppression
overhead. Run the benchmark script on the iGPU to confirm the ≤5% overhead
target holds.

### Priority 4 — Natural-Image Evaluation

**Status**: Phase 9 used a 46-image synthetic suite only.

The synthetic suite covers standard artifact categories (ringing, overshoot,
noise, texture, edges). Real content may have different overshoot distributions
and artifact visibility.

**Action**: Obtain a licensed natural-image dataset, run
`tools/run_phase9_quality.py` on representative images, and confirm that the
recommendation (P0 default, P4_range opt-in) holds for real content.

If natural images show stronger overshoot than the synthetic suite, the PSNR
trade-off for P4_range may be more justified, and the production default
recommendation should be revisited.

### Priority 5 — R10G10B10A2 Format (Low Priority)

**Status**: D3D12 capability confirmed on RTX 4070 Ti SUPER. DXIL compiled for all
5 models. CPU quantization simulation: ~73 dB PSNR vs RGBA32F. GPU end-to-end
validation deferred (test harness does not support NPY output for format-specific
runs).

**Action**: For Phase 10, add NPY output support to the test harness to enable
GPU end-to-end validation. R10G10B10A2 is a viable LDR compact option between
RGBA8 (59 dB) and RGBA16F (86 dB) in quality, at the same 4 bytes/pixel cost as RGBA8.

---

## 3. Implementation Checklist

```
[x] GPU validation: all 5 models modes 0/1/4/5 PASS (RTX 4070 Ti SUPER)
[x] R10G10B10A2 D3D12 capability confirmed; DXIL compiled for all 5 models
[x] Format quality: RGBA16F ~86.5 dB, RGBA8 ~59.2 dB, R10G10B10A2 ~73.0 dB
[x] Performance benchmarks: all 5 models at 1080p/1440p/4K
[x] A9 gradient metric corrected (vs GT added); 68-74% detail retention confirmed
[ ] Set RGBA16F as default output format in production build
[ ] Add --suppression flag to production binary
[ ] Update runtime_profiles.json with RGBA16F as default
[ ] Add NPY output support to test harness (enables R10G10B10A2 GPU e2e validation)
[ ] Run validate_phase9_suppression.py on RTX 4060 Ti (if available)
[ ] Run validate_phase9_suppression.py on Intel UHD 770 (if available)
[ ] Run GPU benchmark on iGPU to confirm ≤5% suppression overhead
[ ] Obtain natural-image dataset and run phase9 quality evaluation
[ ] Update phase9_report.md with natural-image results
[ ] Run full regression suite on all target GPUs
[ ] Update production approval status once cross-workstation validation passes
```

---

## 4. What Does Not Need to Change

- Frozen model coefficients (J0, J3, J7, J9, J10) — do not retrain.
- Hash classifier (H0) — no change.
- Thread group size (8×8) — no change.
- Non-adaptive bypass for J9, J10 — already implemented and validated.
- P0 numerical behavior — frozen reference; suppression mode=0 is verified
  identity (`|gpu_suppressed − gpu_base|_max = 0.0`).

---

## 5. Deferred Items Not Required for Phase 10

- R10G10B10A2 format — not required unless a specific use case demands it.
- H1–H4 hash alternatives — no measurable speedup over H0; not worth revisiting.
- CBV coefficient storage for large models — 2.5–3.5× slower for J0; not viable.
- FixedHashRAISR benchmark — hash classifier cost remains unknown but Phase 9
  showed no occupancy gain from avoiding it.

---

## 6. Phase 10 Completion Criteria

Phase 10 is complete when:

1. RGBA16F is the production default output format and is validated on all
   target GPUs.
2. P4_range suppression is accessible as an opt-in mode for all five models.
3. GPU numerical validation passes on at least two distinct GPU architectures.
4. Natural-image evaluation confirms or updates the production recommendation.
5. The regression suite passes on all supported GPUs.
6. `PRODUCTION_APPROVAL_STATUS` can be set to YES.

See `outputs/phase9/final/runtime_profiles.json` for the Phase 9 baseline
configurations that Phase 10 starts from.
