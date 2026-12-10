# Phase 7 Coefficient Storage Investigation — Results

Generated: 2026-12-10
Frozen source models: `outputs/phase5/joint_search/J*/weights.npy`
FP16 conversion: IEEE binary16, round-to-nearest ties-to-even
No coefficient modification, no retraining, no normalization.

---

## 1. Identity status (corrected in Phase 7 completion)

The earlier version of this section labelled the models "CORROBORATED / PASS". That wording over-stated the evidence and is withdrawn.
The historical integers were produced with Python's process-randomised `hash()` and the seed was not recorded; shape, dtype and a DC
residual are not identity evidence. Corrected status (details: `docs/stable_identity.md`):

| Check | Status |
|---|---|
| Structural validation (shape, dtype, DC residual) | **PASS** (from the earlier run, section 2) |
| Historical fingerprint reproduction | **NOT_REPRODUCIBLE** |
| Historical model identity | **UNVERIFIED** |
| Stable SHA-256 identity (five identifiers) | **GENERATED** where the model file was present: golden stand-in only on this machine; J0/J3/J7/J9/J10 **BLOCKED_MODELS_MISSING** here |

Legacy labels, kept only as unverified labels: J0 10168611121400547321, J3 13290490751528607002, J7 5773766863261666396,
J9 12432258302916328872, J10 8322623299274739337.

SHA-256 prefixes printed by the earlier run (`e2e0f53ab5408f4c…` J0, `d8910e1683773c78…` J3, `687c3714caca4363…` J7, `6ec317a2e452c5f6…` J9,
`a11b6cb8a95b5594…` J10) are **not re-verified**: the frozen files are absent on this machine, the full digests were not retained, and the
hashed byte stream was not documented. Treat them as provisional. Regenerate full 64-hex manifests on the workstation with
`uv run python experiments/phase7/run_phase7_completion.py` (writes `outputs/phase7/completion/<id>.json`).

Identity manifest for the one model that was available here (golden stand-in, 8x3x2 dense 5x5, **not J0**):

| Identifier | SHA-256 |
|---|---|
| source coefficients | `7ad66efabedada4c39b2ae8f776d90133b65f777df9e280cdd6ce8df4b6830a3` |
| complete model | `9b1bda827777072a38a474a2840db2160dd47a1893dad4eda377c28742a1c87a` |
| packed FP16 payload | `c02825334b41f102ea04540fc622406c00b44e87e1640ab1171758579aeddb64` |
| shader config | per-variant, recorded in run `environment.json` (`852d8e1b462ced92f8e01c7d9d7ad6953e5d11f29c8353ab81cee9a70d50b901`) |
| shader bytecode | per-DXIL, recorded in `environment.json` (`shader_dxil_sha256`) |

Cross-process stability is covered by regression tests (`tests/unit/phase7`, different `PYTHONHASHSEED` values).

---

## 2. Coefficient Statistics

> Sections 2-8 below are results from the earlier Phase 7 run on the frozen J models (unchanged, quantisation not redone). They could not be re-executed on this machine (models absent). Sections 10+ are new.

| Model | Shape | Min | Max | MaxAbs | MeanAbs | FP16 MaxErr | FP16 Subnormals | FP16 Underflow→0 | DC MaxDev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| J0 | 48×25×4 | -0.6607 | 1.4216 | 1.4216 | 0.1213 | 4.86e-04 | 2 | 0 | 7.88e-08 |
| J3 | 48×13×4 | -0.8433 | 1.2573 | 1.2573 | 0.1817 | 4.77e-04 | 0 | 0 | 1.19e-07 |
| J7 | 8×13×4 | -0.2933 | 1.2047 | 1.2047 | 0.1630 | 4.85e-04 | 0 | 0 | 6.31e-08 |
| J9 | 1×13×4 | -0.2578 | 1.0738 | 1.0738 | 0.1772 | 4.51e-04 | 0 | 0 | 6.71e-08 |
| J10 | 1×9×4 | -0.2155 | 1.0441 | 1.0441 | 0.2115 | 3.91e-04 | 0 | 0 | 6.19e-08 |

---

## 3. Packed FP16 Packages

| Model | FP32 Bytes | FP16 Bytes | Ratio | FP16 Fingerprint |
|---|---:|---:|---:|---|
| J0 | 19200 | 9600 | 2.00× | `7c58921226e62870…` |
| J3 | 9984 | 4992 | 2.00× | `7b60093ef5bd2e46…` |
| J7 | 1664 | 832 | 2.00× | `40407c5a44eb2ffd…` |
| J9 | 208 | 104 | 2.00× | `198c402467a05e43…` |
| J10 | 144 | 72 | 2.00× | `9190fbae22cd5b3d…` |

---

## 4. Quality Comparison (CPU Inference, Validation Split)

| Model | FP32 PSNR | FP16 PSNR | Loss (dB) | Worst Image (dB) | SSIM Loss | Classification |
|---|---:|---:|---:|---:|---:|---|
| J0 | 27.3772 | 27.3771 | 0.0001 | 0.0022 | 0.000003 | **PREFERRED** |
| J3 | 27.0955 | 27.0955 | 0.0000 | 0.0018 | 0.000001 | **PREFERRED** |
| J7 | 26.9874 | 26.9876 | -0.0002 | 0.0010 | -0.000001 | **PREFERRED** |
| J9 | 26.8033 | 26.8033 | -0.0000 | 0.0008 | 0.000001 | **PREFERRED** |
| J10 | 26.3197 | 26.3198 | -0.0001 | 0.0027 | 0.000015 | **PREFERRED** |

Classification: PREFERRED ≤ 0.01 dB | CONDITIONAL 0.01–0.1 dB | REJECTED ≥ 0.1 dB

---

## 5. Per-Hash Sensitivity (J0, J3)

See `outputs/phase7/sensitivity/` for per-hash detail.
Summary: top 5 hashes by coefficient quantization error (L2):

### J0

| Hash | Pixels | CoeffErrL2 | QuantMSE | RefMSE | DC_fp32[0] | DC_fp16[0] |
|---:|---:|---:|---:|---:|---:|---:|
| 37 | 3020 | 8.6410e-04 | 1.9397e-08 | 5.3161e-02 | -2.42e-08 | 3.59e-04 |
| 34 | 8812 | 8.4492e-04 | 5.6739e-08 | 3.7917e-02 | -3.84e-09 | 2.45e-04 |
| 4 | 6012 | 7.3768e-04 | 4.6141e-08 | 4.5850e-02 | -1.05e-08 | -5.78e-04 |
| 44 | 6840 | 7.3148e-04 | 2.3214e-08 | 5.3195e-02 | 3.66e-08 | -3.41e-04 |
| 40 | 8956 | 7.2670e-04 | 5.8285e-08 | 4.2662e-02 | 4.89e-08 | 1.81e-04 |

### J3

| Hash | Pixels | CoeffErrL2 | QuantMSE | RefMSE | DC_fp32[0] | DC_fp16[0] |
|---:|---:|---:|---:|---:|---:|---:|
| 37 | 3020 | 7.8519e-04 | 2.8941e-08 | 5.3350e-02 | 3.73e-09 | 9.16e-05 |
| 22 | 5212 | 7.3956e-04 | 3.1957e-08 | 4.1878e-02 | 3.40e-08 | 1.41e-04 |
| 35 | 8536 | 7.0659e-04 | 2.3988e-08 | 3.3161e-02 | -2.05e-08 | -3.66e-04 |
| 4 | 6012 | 6.6988e-04 | 3.7466e-08 | 4.5754e-02 | -4.19e-09 | 2.99e-04 |
| 7 | 2904 | 6.6832e-04 | 1.7331e-09 | 6.8687e-02 | -3.73e-08 | -6.10e-05 |


---

## 6. DC Response Comparison

| Model | FP32 MaxDev | FP16 MaxDev | Delta |
|---|---:|---:|---:|
| J0 | 7.88e-08 | 7.51e-04 | 7.51e-04 |
| J3 | 1.19e-07 | 5.95e-04 | 5.95e-04 |
| J7 | 6.31e-08 | 6.71e-04 | 6.71e-04 |
| J9 | 6.71e-08 | 4.58e-04 | 4.58e-04 |
| J10 | 6.19e-08 | 3.15e-04 | 3.15e-04 |

---

## 7. Polyphase Symmetry (J9, J10)

| Model | Symmetry | FP32 MaxRes | FP32 RMS | FP16 MaxRes | FP16 RMS | ΔMax | ΔRMS |
|---|---|---:|---:|---:|---:|---:|---:|
| J9 | horizontal | 1.6456e-02 | 1.0331e-02 | 1.6479e-02 | 1.0330e-02 | 2.3022e-05 | 1.4997e-05 |
| J9 | vertical | 1.3421e-02 | 7.2556e-03 | 1.3412e-02 | 7.2450e-03 | 4.8071e-05 | 1.9504e-05 |
| J9 | 180 | 9.5040e-03 | 5.4135e-03 | 9.5215e-03 | 5.4221e-03 | 6.3136e-05 | 2.6866e-05 |
| J10 | horizontal | 1.9588e-02 | 1.3953e-02 | 1.9653e-02 | 1.3972e-02 | 6.5058e-05 | 2.8729e-05 |
| J10 | vertical | 1.3471e-02 | 8.2029e-03 | 1.3470e-02 | 8.2027e-03 | 8.6591e-05 | 3.6611e-05 |
| J10 | 180 | 9.2778e-03 | 5.8994e-03 | 9.2773e-03 | 5.8854e-03 | 6.6087e-05 | 2.7027e-05 |

---

## 8. Constant-Buffer Sizing

| Model | Hashes | Taps | Payload (B) | Spec Payload (B) | Match | CBV Aligned (B) |
|---|---:|---:|---:|---:|---|---:|
| J7 | 8 | 13 | 1664 | 1664 | OK | 1792 |
| J9 | 1 | 13 | 208 | 208 | OK | 256 |
| J10 | 1 | 9 | 144 | 144 | OK | 256 |

---

## 9. Embedded FP32 HLSL

| Model | Kernel | Taps | Output | Verified |
|---|---|---:|---|---|
| J9 | d13 | 13 | `outputs/phase7/hlsl/J9_embedded_fp32.hlsli` | OK |
| J10 | s9 | 9 | `outputs/phase7/hlsl/J10_embedded_fp32.hlsli` | OK |

---

## 10. CPU evaluation contract and accumulation precision

Recorded by `experiments/phase7/run_phase7_completion.py` (`evaluation_contract.json`):

* Dataset: the synthetic Phase 2/5 dataset (manifest fingerprint recorded per run), validation split, image-level split, luma-border PSNR/SSIM, border 4 px, BT.601 full-range YCbCr, RGB clipped to [0,1] before metrics.
* **The CPU reference accumulates in FP64** (`filter_polyphase`); binary16 coefficients are decoded exactly and widened. **No FP16 arithmetic or FP16 accumulation exists anywhere in the CPU path.**
* The shader-like path (`raisr.phase7.response`) uses FP32 samples/coefficients with sequential tap-order FP32 accumulation, no FMA.
* Results are validation-split results of a synthetic dataset used earlier for model selection: not independent, **not production approval**.

Status on this machine: the contract and the pipeline are implemented and tested (`test_completion_pipeline_on_standin_model_and_minimal_dataset`, 8 images, stand-in model, 300 bootstrap iterations in the test). The J-model evaluation with FP32-accumulation comparison and the **10,000-iteration paired bootstrap** (`paired_bootstrap`, image resampling, margin -0.01 dB) is **BLOCKED_MODELS_MISSING** here. The section 4 per-image data were not retained, so the bootstrap cannot be computed from existing per-image values on this machine either. Run the tool on the workstation:

```
uv run python experiments/phase7/run_phase7_completion.py --bootstrap 10000
```

## 11. Constant-image / phase-response (golden stand-in, worst over all 48 forced hashes)

Phase 7 does not normalise coefficients, so flat-image error is a property of the model. The golden model is not DC-constrained, hence its absolute level is not representative of J-models; the *difference between FP32 and decoded-binary16* is the quantity of interest. Natural flat hash is 0.

| Coefficients | Raw luma err | Max phase diff | 2x2 periodic residual energy | Final RGB err | Natural-hash raw luma err |
|---|---:|---:|---:|---:|---:|
| FP32 (FP64 acc) | 1.362e-3 | 1.969e-3 | 5.36e-7 | 1.226e-3 | 3.98e-4 |
| decoded binary16 (FP64 acc) | 1.709e-3 | 2.618e-3 | 8.74e-7 | 1.538e-3 | 4.43e-4 |
| FP32 (FP32 acc) | 1.362e-3 | 1.968e-3 | 5.36e-7 | 1.226e-3 | 3.98e-4 |
| decoded binary16 (FP32 acc) | 1.709e-3 | 2.618e-3 | 8.74e-7 | 1.538e-3 | 4.43e-4 |

FP64 vs FP32 accumulation changes these quantities by < 1e-6: accumulation precision is not a factor. J-model constant-image results: BLOCKED_MODELS_MISSING.

## 12. Runtime integration status (shader and harness)

Implemented: packed FP16 (`StructuredBuffer<uint2>`, stride 8, `f16tof32`, FP32 accumulation), FP32 root-CBV (`b1`, 256 B aligned), embedded FP32 (`static const float4`). See `docs/coefficient_storage_integration.md`. This is **GPU runtime integration in the test harness**, validated on hardware for the dense golden model only; the production application does not load packed weights.

### Shader compile status (DXC 1.9.0.5512, `tools/compile_phase7_variants.py`, 47/47 compile)

J0/J3/J7/J9/J10-shaped configurations: direct-load storage 0/1/2 (embedded 3 for J9/J10) and Phase 6 Groupshared variants 1/2/4 with storage 0/1. Embedded coefficients used **synthetic** values (labelled in the summary) because the frozen J9/J10 files are absent: the compile and load-elimination result is valid for shape, not for the real values. Findings: embedded J9 8,736 B -> 6,976 B, J10 8,384 B -> 6,324 B shader; external buffer loads eliminated (0) but weight reads remain as constants (2 cbuffer loads for parameters). No assumption is made that constants become immediates. CBV variants: 0 structured loads, weights read as cbuffer loads. Compile-only evidence for the sparse J models: **not executed on hardware** (the harness loads dense exports only).

## 13. Hardware validation (RTX 4060 Ti, driver 32.0.16.1088, SM 6.8; golden stand-in, **not J0**)

| Stage | Result |
|---|---|
| Exhaustive `f16tof32`, all 65,536 patterns | 0 mismatches (2,046 subnormal patterns decoded correctly, not flushed) |
| Model payload decode (4,800 values) | 0 mismatches |
| Fixed-hash cases (42) | PASS; packed output bit-identical to the decoded-model oracle; CBV bit-identical to FP32 |
| Raw complete reconstruction | PASS; max packed-vs-FP32 abs diff 6.69e-4 (the quantisation effect itself); gate used: packed bit-identical to the decoded-model oracle, CBV bit-identical to FP32 |
| GPU vs CPU per-pixel hash | 99.803 % agreement (58 / 29,485 mismatches: dramp 48, zoneplate 5, siemens 3, checker 2). Same atan-boundary effect as Phase 3, independent of storage |

Subnormals: the golden model has 1 (hash 12, tap 15, phase 2, FP32 -1.0262547e-05 `0xB72C2D4E` -> binary16 `0x80AC` -> decoded -1.0251999e-05), 0 flushed to zero. J0's two subnormals (section 2) were recorded by the earlier run; their per-element listing needs the J0 file (BLOCKED here) and is produced by `tools/generate_phase7_fixtures.py --frozen-root`.

### Benchmark (1920x1080 LR -> 4K, 100 warm-up + 500 timed dispatches, 5 repetitions, **debug layer off**, G0 8x8)

A first run was discarded: it had the D3D12 debug layer on (kept in `outputs/phase7/gpu_invalid_debuglayer/`, unused). In the valid run many cells exceed the 10 % run-to-run spread limit; those are marked unstable and are **not ranked**. The machine is a desktop with a second adapter and a display, not an isolated rig. Ratio = median / FP32 structured of the same format and workload; ranking only from stable cells.

| Workload (mean distinct hashes / 8x8) | Format | Packed FP16 / FP32 | CBV / FP32 | Notes |
|---|---|---:|---:|---|
| ramp (1.0) | rgba32f | 0.999 | 1.005 (unstable) | uniform hash: parity |
| ramp | rgba16f | 1.002 | 1.000 (unstable) | |
| zoneplate (2.2) | rgba32f | 1.001 | 1.004 | FP32 baseline unstable (spread 67 %) |
| zoneplate | rgba16f | 0.976 | 1.004 | all stable |
| smooth_noise (8.3) | rgba32f | 1.008 | **1.943** | baseline unstable |
| smooth_noise | rgba16f | 0.999 | **3.669** | all stable |
| smooth_noise | rgba8 | 0.988 | **3.986** | all stable |
| white_noise (7.9) | rgba8 | 0.947 | **2.707** | all stable |
| constant (1.0) | rgba32f | 0.966 (unstable) | 1.002 (unstable) | |

Findings, limited to what was measured: packed FP16 is within about +/-3 % of FP32 structured on stable cells (no measurable gain for a 19 KB table that fits in cache); the root-CBV path is 1.6-4x **slower** whenever neighbouring lanes use different hashes and at parity when the hash is uniform. The cause (divergent dynamic cbuffer indexing) is a hypothesis, not tested. Times are workload dependent and are not comparable to Phase 3's ~0.64 ms pattern workload. Per-run data: `outputs/phase7/gpu/rtx4060ti_golden/` (git-ignored). **J0/J3/J7/J9/J10 hardware rows: not executed (models absent; sparse loader missing). No embedded-vs-CBV hardware comparison exists.** Ranking for J-models is withheld.

Known pre-existing harness defect (not fixed): `UnpackRgba` reads back binary16 subnormal outputs imprecisely in the RGBA16F readback path; it does not affect the numerics above (RGBA32F paths).

## 14. Regression tests and fixtures

* `tests/unit/phase7`: 45 passed, 0 failed (identity cross-process, FP16 conversion, HLSL emit/parse, CBV layout, fixtures, subnormal/flush reporting, BLOCKED handling rc 12, DXC compile, completion pipeline).
* Full suite (`pytest` over the whole repository): **NOT COMPLETED**. The run was stopped by the system for low memory, so no pass/fail/skip totals exist for it. Only `tests/unit/phase7` (45 passed) was run to completion. The Phase 3/4 GPU integration tests were not re-run after the root-signature change, but the GPU validation stages above ran on the changed harness. Re-run on the workstation: `uv run pytest -q -rs`.
* Fixtures: per-model GPU fixtures are generated **without hardware** (`tools/generate_phase7_fixtures.py`); available: golden 42 cases + decoded-oracle export. J0/J3/J7/J9/J10 fixtures: BLOCKED_MODELS_MISSING (exit code 12, never silent).

## 15. Remaining blockers and workstation commands

Blockers: (1) frozen J models absent on the machine used; (2) harness cannot load sparse (d13/s9) models; (3) no Phase 6 selected-architecture hardware baseline; (4) the 10,000-iteration paired bootstrap and FP32-accumulation comparison need the J models and dataset; (5) benchmark stability (noisy desktop); (6) production approval remains BLOCKED.

```
powershell -File scripts/Run-Phase7GpuValidation.ps1 -AdapterName 4060
uv run python experiments/phase7/run_phase7_completion.py --bootstrap 10000
uv run python tools/compile_phase7_variants.py
```

Phase 7 GPU optimisation is **not** claimed complete: the numerical and benchmark evidence covers the golden stand-in only. See `docs/phase8_recommendation.md` for the handoff.

---

## Completion Status

- [~] Frozen model identity: structural PASS; historical NOT_REPRODUCIBLE / UNVERIFIED; stable SHA-256 generated for golden only (J models BLOCKED_MODELS_MISSING)
- [x] Five-identity implementation and cross-process regression tests
- [x] Actual coefficient statistics (earlier run)
- [x] Ordinary packed FP16 model packages (earlier run)
- [x] CPU quantized-weight reconstruction results (earlier run, FP64 accumulation, documented)
- [ ] FP32-accumulation comparison and 10,000-iteration paired bootstrap on J models (BLOCKED_MODELS_MISSING)
- [x] Constant-image / phase-response implementation; executed for golden stand-in
- [x] Packed FP16, CBV and embedded FP32 integrated in shaders and harness; 47/47 compile
- [x] Hardware numerical validation of packed and CBV paths (golden stand-in, RTX 4060 Ti)
- [~] Hardware benchmark: golden stand-in, mixed stability; J-model matrix NOT executed
- [x] Model-specific fixtures generated without hardware (golden); J models blocked
- [x] `scripts/Run-Phase7GpuValidation.ps1`, `docs/phase8_recommendation.md`
- [ ] Phase 7 GPU optimisation complete: **NOT claimed**

## Phase 8 note: stale J9/J10 shader sizes
The J9/J10 DXIL sizes and instruction counts above were measured before the Phase 8 non-adaptive bypass fix (664 -> 411 and 624 -> 327 instructions; atan/sqrt/fdiv now 0). Adaptive 48-hash shaders are unchanged (bit-identical DXIL).
