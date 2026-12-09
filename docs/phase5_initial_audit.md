# Phase 5 Initial Audit

**Date:** 2026-12-10
**Branch:** featrues/phase3
**Status:** AUDIT COMPLETE — benchmark contract corrected; GPU execution results pending.

---

## 1. Purpose

This document records the Phase 5.0 readiness audit required by §3 of
`docs/work/phase5.md`. It covers build/test readiness, benchmark contract
verification, missing model recovery, and deferred Phase 4 requirements.

---

## 2. Build and Test Readiness (§3.1)

### 2.1 Python Tests

| Suite | Status |
|---|---|
| Unit tests (Phase 0–2 baseline) — `tests/unit/` | **NOT EXECUTED** (requires GPU for gpu-marked tests; others should pass) |
| Polyphase unit tests — `tests/unit/polyphase/` | **NOT EXECUTED** |
| Integration tests — `tests/integration/` | **NOT EXECUTED** |
| Phase 4.5 format tests — `test_phase4_5_formats.py` | **NOT EXECUTED** (requires D3D12 GPU) |
| Phase 3 GPU tests — `test_phase3_gpu.py` | **NOT EXECUTED** (requires D3D12 GPU) |

Previously reported test results (Phase 3: 353 pytest, Phase 4: bitwise match, Phase 4.5: infrastructure complete) are **not treated as evidence** that the current revision passes. These results must be re-collected before GPU architecture ranking in Stage H.

**Blocking issue for Phase 5 Level B completion:** Phase 4.5 GPU hardware benchmark experiments (format matrix F0–F8, bandwidth diagnostics) have not been executed. The `docs/phase4_5_report.md` §6 and §15 document these as pending.

### 2.2 C++ Tests

| Suite | Status |
|---|---|
| `ctest model_loader` | **NOT EXECUTED** (should pass; `output_clamp` fixture fix applied in Phase 4.5) |
| `ctest studio_unit` | **NOT EXECUTED** |
| `ctest gpu_suite` (37 fixture cases) | **NOT EXECUTED** (requires D3D12 GPU) |

### 2.3 Shader Compilation

Shader compilation requires `RAISR_DXC` pointing to a DXC binary with DXIL signing. This has not been confirmed for the current revision.

### 2.4 Phase 4.5 Format Infrastructure

The following Phase 4.5 components are implemented in the current revision:

| Component | Implementation Status |
|---|---|
| `runtime/include/raisr/TextureFormat.h` | Implemented |
| `runtime/src/TextureFormat.cpp` | Implemented; added to `CMakeLists.txt` `raisr_runtime` sources |
| `shaders/RAISRCommon.hlsli` — `RAISR_OUTPUT_FMT` | Implemented |
| `shaders/baseline/Baseline.hlsl` — `RAISR_OUTPUT_FMT` | Implemented |
| `shaders/Diagnostic.hlsl` | Implemented |
| `cmake/RaisrShaders.cmake` — RGBA16F/RGBA8 variants | Implemented |
| `tests/gpu/GpuResources.{h,cpp}` — format-aware | Implemented |
| `tests/gpu/D3D12Context.{h,cpp}` — format support query | Implemented |
| `runtime/include/raisr/Upscaler.h` — `FormatConfig` | Implemented |
| `runtime/src/Upscaler.cpp` — format routing | Implemented |
| `samples/D3D12/Benchmark.cpp` — format matrix | Implemented |
| `samples/D3D12/main.cpp` — `--input-format`/`--output-format` | Implemented |
| `tools/dc_response_diagnostics.py` | Implemented |
| `tests/integration/test_phase4_5_formats.py` | Implemented; execution pending |
| `tools/export_candidate.py` — corrected `output_clamp` | Implemented |
| `runtime/src/ModelMetadata.cpp` — old `output_clamp` rejection | Implemented |
| Fixture `metadata.json` / `export_metadata.json` — corrected | Implemented |

**GPU execution results (pending):**

- Format matrix F0–F8 timings: not collected.
- Bandwidth diagnostics (WriteOnly, ReadAndReplicate): not collected.
- Numerical validation (PSNR for F1/F2, quantization bounds for F3/F4/F6–F8): not run.
- Bandwidth-limitation hypothesis: unconfirmed.

**Conclusion:** Phase 4.5 infrastructure is code-complete. GPU hardware execution is the remaining blocker for freezing the Phase 5 benchmark contract to v1.0. CPU-side training and Python infrastructure development may proceed independently.

---

## 3. Benchmark Contract Verification (§3.2)

**Contract document:** `docs/phase5_benchmark_contract.md`

The contract was provisional (v0.1) at the start of this audit. Two correctness issues were found and corrected in v0.2:

### 3.1 Dispatch Calculation Correction

**Before (v0.1 — incorrect):**

```
dispatch_x = ceil(hr_width  / 8)
dispatch_y = ceil(hr_height / 8)
```

**After (v0.2 — correct):**

```cpp
groupCountX = (inputWidth  + groupSizeX - 1) / groupSizeX;   // = 240 for 1920
groupCountY = (inputHeight + groupSizeY - 1) / groupSizeY;   // = 135 for 1080
```

The RAISR V3 architecture maps one shader thread to one LR input pixel. Using HR
output dimensions would over-dispatch by a factor of 4 and produce incorrect
results (§4.1 of `docs/work/phase5.md`).

### 3.2 Timing Mode Separation

v0.1 defined a single timing mode that included resource transitions. v0.2 defines
two separate modes:

- **DispatchOnly** — preserves the Phase 3 / Phase 4 historical boundary (dispatch
  only, no transitions). Use when comparing against historical results.
- **CompleteGpuWorkload** — includes resource transitions on the same command list.
  Use for total per-frame GPU budget estimation.

Results from these two modes must not be combined in the same ranking table.

### 3.3 Barrier Policy Correction

v0.1 transitioned the output resource to `COPY_SOURCE` after every measured dispatch.
v0.2 specifies that this transition occurs only on the designated readback pass, not
on every benchmark pass. This avoids artificially inflating `CompleteGpuWorkload` times.

### 3.4 Remaining Provisional Items

The contract remains **provisional (v0.2)** pending Phase 4.5 GPU hardware results.
The following items cannot be frozen until actual measurements are collected:

- Primary practical resource format (RGBA16F or RGBA8 or RGBA32F).
- Bandwidth-limitation confirmation.
- Independent repetition count (provisional: 3).

The contract will be promoted to **v1.0** after Phase 4.5 GPU execution.

**Fields verified as correctly specified in v0.2:**

| Field | Status |
|---|---|
| GPU and driver identification | Specified (DXGI adapter string) |
| Input/output texture format | Provisional |
| Historical reference format | Specified (RGBA32F) |
| Input workload | Specified (1920×1080 → 3840×2160) |
| Thread group dimensions | Specified (8×8) |
| LR-based dispatch calculation | **Corrected in v0.2** |
| Queue type | Specified (compute queue) |
| Timestamp boundaries | **Corrected in v0.2** (two modes) |
| Barrier policy | **Corrected in v0.2** |
| Resource reuse policy | Specified |
| Warm-up iterations | Specified (100) |
| Measured iterations | Specified (500) |
| Independent repetitions | Provisional (3) |
| Numerical acceptance criteria | Specified (N0–N5) |

---

## 4. Missing Model Policy (§3.3)

The following historical model configurations were identified as missing in the
Phase 3 / Phase 4 reports:

| Configuration | Hash Dims | Hashes | Status |
|---|---|---|---|
| 12 angle × 3 strength × 2 coherence | 12×3×2 | 72 | **MISSING** |
| 24 angle × 3 strength × 3 coherence | 24×3×3 | 216 | **MISSING** |

**Recovery attempt:** `models/` directory contains only `README.md`. No Phase 2
training artifacts are present in the working tree.

**Resolution:** Per §3.3, these models will be regenerated using the Phase 5
matched-training procedure once the R1 reference training environment is established
(Stage B). The 72-hash configuration corresponds to Phase 5 candidate P10 and the
216-hash to P12 in the mandatory candidate matrix.

This does not block Python infrastructure development or Phase 5 Stages A–C.

---

## 5. Existing Python Infrastructure (§5 — scope assessment)

The following modules are already implemented in `src/raisr/`:

| Component | Location | Phase 5 Usage |
|---|---|---|
| Polyphase accumulator | `src/raisr/polyphase/accumulator.py` | Accumulator storage, checkpoint v3 |
| DC-constrained solver | `src/raisr/polyphase/solver.py` | KKT system; sum=1 and first-moment constraints |
| 5-level fallback hierarchy | `src/raisr/polyphase/solver.py` | Sparse bucket fallback |
| Accumulator projection | `src/raisr/polyphase/accumulator.py` | Q/V submatrix extraction by tap index |
| Phase-aware filter conversion | `src/raisr/polyphase/filter_conversion.py` | HR→LR filter projection |
| LR support calculation | `src/raisr/polyphase/support.py` | Per-phase exact support radius |
| Streaming statistics | `src/raisr/training/calibration.py` | Feature threshold calibration |
| Parallel deterministic reduction | `src/raisr/training/parallel.py` | Multi-process accumulation |
| Solver with Tikhonov candidates | `src/raisr/training/solve.py` | 8-candidate regularization search |
| Phase diagnostics | `src/raisr/polyphase/diagnostics.py` | Phase metrics, block boundary ratio |
| Hash features / quantization | `src/raisr/polyphase/features.py`, `src/raisr/hashing.py` | LR-domain hash extraction |

**Notable gaps for Phase 5 (to be implemented):**

| Missing Component | Phase 5 Section | Priority |
|---|---|---|
| `tools/inspect_kernel_support.py` | §53.1 | High |
| `tools/analyze_dc_response.py` (enhanced) | §53.2 | High |
| `src/raisr/evaluation/pareto.py` | §49 | Medium |
| `src/raisr/evaluation/kernel_analysis.py` | §40–§43 | Medium |
| `src/raisr/evaluation/profile_selection.py` | §50 | Medium |
| `experiments/phase5/` scripts | §53.3–§53.10 | Medium |
| `configs/phase5/` experiment configs | §7 | Medium |
| Sparse model format extension | §31 | High |
| `src/raisr/polyphase/` sparse tap offset serialization | §31.3 | High |
| Phase 5 unit tests | §55 | High |

---

## 6. Deferred Phase 4 Requirements (§3.4)

The following interactive application features remain unimplemented from Phase 4.
They are **not Phase 5 prerequisites**.

| Feature | Status |
|---|---|
| Win32 window and swap chain | Not implemented |
| Dear ImGui integration | Not implemented |
| Interactive pan and zoom | Not implemented |
| Split comparison viewer | Not implemented |
| Interactive pixel inspection | Not implemented |
| Interactive filter visualization | Not implemented |
| Interactive feature visualization | Not implemented |
| Continuous reconstruction display | Not implemented |
| Shader hot reload | Not implemented |
| Rolling interactive GPU profiler | Not implemented |
| GUI screenshots | Not implemented |

Headless model evaluation, diagnostic export, and GPU benchmarking are confirmed
operational (or will be confirmed by Phase 4.5 GPU execution).

---

## 7. Phase 5 Readiness Summary

| Category | Status |
|---|---|
| Python training infrastructure | **READY** (polyphase module complete) |
| DC-constrained solver | **READY** |
| Accumulator projection | **READY** |
| Phase 4.5 code infrastructure | **READY** (pending GPU execution) |
| Benchmark contract | **CORRECTED (v0.2), provisional** |
| GPU hardware results (Phase 4.5) | **PENDING** |
| R1 matched-training reference | **PENDING** (depends on dataset availability) |
| Missing 72/216-hash models | **BLOCKED** (to regenerate in Stage B) |
| Natural-image dataset | **BLOCKED** (unchanged from Phase 4) |
| Phase 5 Level A (infrastructure) | **IN PROGRESS** |
| Phase 5 Level B (measured Pareto) | **BLOCKED** pending GPU results and R1 |
| Phase 5 Level C (production approval) | **BLOCKED** pending natural images |

**Permitted to begin:** Phase 5 Python infrastructure, sparse model format,
DC diagnostics, kernel support tooling, experiment configs, and unit tests.

**Must not begin:** Performance ranking on the Pareto frontier until Phase 4.5
GPU hardware results are collected and the benchmark contract is frozen to v1.0.
