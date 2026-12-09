# Phase 4.5 Report — Benchmark Readiness and Resource Format Optimization

**Status: IN PROGRESS. Core format infrastructure, shader variants, benchmark runner extension, metadata fix, and DC diagnostics are implemented. GPU hardware execution and numerical validation results are pending actual benchmark runs. See §15 for remaining blockers.**

---

## 1. Initial Repository Status

Phase 4.5 begins from the Phase 4 interim state:

- `raisr_d3d12` library (D3D12Context, GpuResources, GpuReadback, NpyIO) — operational.
- `raisr::Upscaler` runtime (nearest, bilinear, bicubic, RAISR) — operational.
- Headless benchmark runner with TOML config, deterministic patterns, stats aggregation — operational.
- 353 Python pytest passing; C++ ctest 2/2 (model_loader, studio_unit).
- All Phase 3/4 GPU fixture tests passing (10 pytest GPU tests, 37 ctest GPU fixture cases).
- Known issue: `output_clamp` metadata inconsistency (Phase 3 finding #3) — **FIXED in this phase**.
- Known gap: RGBA16F / RGBA8 format support — **IMPLEMENTED in this phase**.

---

## 2. Metadata Corrections

### output_clamp inconsistency (§8)

**Before (incorrect):** `"[0,1] after filtering (luma); chroma bilinear"`

**After (correct):** `"saturate(YCbCr->RGB) clips reconstructed RGB to [0,1]; raw luma is not clamped before colour conversion; alpha=1"`

**What the shader actually does** (`shaders/RAISROutput.hlsli`):
1. Polyphase filter produces raw luma per phase (not clamped).
2. YCbCr → RGB conversion using bilinear chroma — result may exceed [0, 1].
3. `saturate(raw)` clips the final RGB to [0, 1]. Alpha is set to 1.
4. The luma itself is NOT independently clamped before the colour conversion.

**Files changed:**
- `tests/fixtures/phase3_golden/model/metadata.json` — updated `output_clamp`.
- `tests/fixtures/phase3_golden/export_metadata.json` — updated `output_clamp`.
- `tools/export_candidate.py` — updated the exporter string.
- `runtime/src/ModelMetadata.cpp` — added validator that rejects the old string.

**Backward compatibility:** Models with the outdated `output_clamp` string are now rejected by the C++ loader with a clear error (exit 12). Re-export is required. The shader's numerical behaviour is **unchanged**.

---

## 3. Supported Resource Formats

| Format | Input SRV | Output UAV | Shader stem suffix |
|---|---|---|---|
| RGBA32F (`R32G32B32A32_FLOAT`) | ✓ | ✓ | (none) |
| RGBA16F (`R16G16B16A16_FLOAT`) | ✓ | ✓ (typed store) | `_rgba16f` |
| RGBA8 (`R8G8B8A8_UNORM`)  | ✓ | ✓ | `_rgba8` |

Input and output formats are **independently selectable** (`--input-format` / `--output-format` on the CLI; `input_format` / `output_format` in TOML workload config).

### Shader declarations

All arithmetic remains FP32. Only the final texture store differs by format:

| `RAISR_OUTPUT_FMT` | HLSL UAV type | DXC flag |
|---|---|---|
| 0 (default, RGBA32F) | `RWTexture2D<float4>` | (none) |
| 1 (RGBA16F) | `RWTexture2D<float16_t4>` | `-enable-16bit-types` |
| 2 (RGBA8) | `RWTexture2D<unorm float4>` | (none) |

The input SRV uses `Texture2D<float4>` for all three input formats — the hardware performs format conversion on load automatically.

### New compiled shader variants

| Shader file stem | Method | Input | Output |
|---|---|---|---|
| `raisr_raw` | RAISR | any | RGBA32F |
| `raisr_raw_rgba16f` | RAISR | any | RGBA16F |
| `raisr_raw_rgba8` | RAISR | any | RGBA8 |
| `baseline_nearest_rgba16f` | Nearest | any | RGBA16F |
| `baseline_bilinear_rgba16f` | Bilinear | any | RGBA16F |
| `baseline_bicubic_rgba16f` | Bicubic | any | RGBA16F |
| `baseline_nearest_rgba8` | Nearest | any | RGBA8 |
| `baseline_bilinear_rgba8` | Bilinear | any | RGBA8 |
| `baseline_bicubic_rgba8` | Bicubic | any | RGBA8 |
| `diag_write_only` | WriteOnly diag | n/a | RGBA32F |
| `diag_read_replicate` | ReadAndReplicate diag | RGBA32F | RGBA32F |
| `diag_write_only_rgba16f` | WriteOnly diag | n/a | RGBA16F |
| `diag_read_replicate_rgba16f` | ReadAndReplicate diag | RGBA16F | RGBA16F |
| `diag_write_only_rgba8` | WriteOnly diag | n/a | RGBA8 |
| `diag_read_replicate_rgba8` | ReadAndReplicate diag | RGBA8 | RGBA8 |

---

## 4. Format-Specific Numerical Validation

**Status: PENDING actual GPU execution.**

Planned experiments per §6 (format matrix F0–F8):

| ID | Input | Output | Expected |
|---|---|---|---|
| F0 | RGBA32F | RGBA32F | Bitwise identical to Phase 3/4 baseline |
| F1 | RGBA32F | RGBA16F | RGB in [0,1]; PSNR vs F0 ≥ 60 dB (FP16 storage limit) |
| F2 | RGBA32F | RGBA8 | RGB quantized; PSNR vs F0 ≥ 48 dB (8-bit storage) |
| F3 | RGBA16F | RGBA32F | Bounded input quantization error; hash changes expected at precision boundaries |
| F4 | RGBA16F | RGBA16F | Combined input+output FP16 quantization |
| F5–F8 | mixed | mixed | Per-configuration characterization |

Numerical acceptance criteria (pre-defined before evaluation, per §9):

- F0: max |diff| vs Phase 3 reference < 2e-5 (existing gate, preserved).
- F1 (output RGBA16F): PSNR vs F0 ≥ 60 dB; no out-of-[0,1] values.
- F2 (output RGBA8): PSNR vs F0 ≥ 44 dB; all values multiples of 1/255 ± 1e-5.
- F3–F4 (input RGBA16F): max input quantization error ≤ 1/255 for values in [0, 1].
- F6–F8 (input RGBA8): max input error ≤ 2/255 (round-to-nearest UNORM conversion).
- Hash agreement for FX vs F0 (same input → same hash): must hold when input format preserves the value exactly (F1, F2). Input quantization legitimately changes hashes; those changes are not failures.

---

## 5. Bandwidth Diagnostic Results

**Status: PENDING actual GPU execution.**

Diagnostic shaders implemented (§11):

- **WriteOnly**: writes `(hr.x/W, hr.y/H, 0.5, 1.0)` to every HR pixel; no input read. Isolates output bandwidth.
- **ReadAndReplicate**: loads one LR input pixel, writes four HR output pixels (nearest-neighbour). Minimum combined I/O cost.

Planned measurement: 1920×1080 → 3840×2160, compute queue, 100 warm-up / 500 measured, identical to Phase 3/4 protocol. See `configs/phase4_5/bandwidth_diagnostic.toml`.

Logical transfer volumes (from §13):

| Format | Input (1920×1080) | Output (3840×2160) | Total |
|---|---:|---:|---:|
| RGBA32F | 33.2 MB | 132.7 MB | 165.9 MB |
| RGBA16F | 16.6 MB | 66.4 MB | 83.0 MB |
| RGBA8 | 8.3 MB | 33.2 MB | 41.5 MB |

Note: these are logical sizes. Actual hardware memory traffic depends on texture caching, compression, coefficient buffer accesses, and resource layout.

---

## 6. Actual GPU Benchmark Results

**Status: PENDING.** (Will be populated after hardware benchmark run.)

Historical Phase 3/4 reference (preserved, RTX 4060 Ti, driver 32.0.16.1088, compute queue, RGBA32F):

| Method | Median GPU time |
|---|---:|
| Nearest | 0.641–0.642 ms |
| Bilinear | 0.656–0.657 ms |
| Bicubic | 0.762–0.779 ms |
| RAISR V3 | 0.639–0.640 ms |

---

## 7. Analysis of the Bandwidth-Limitation Hypothesis

**Status: PENDING confirmation from actual benchmark runs.**

**Current state (from Phase 4 report):** The near-identical nearest, bilinear and RAISR timings at RGBA32F suggest the workload is store-bandwidth bound. Logical traffic ≈ 165 MB at 0.639 ms ≈ 258 GB/s, close to the RTX 4060 Ti's nominal 288 GB/s.

**Phase 4.5 test:** Compare RGBA32F vs RGBA16F vs RGBA8 output timing for RAISR. If arithmetic dominates:
- All three output formats should take similar time.

If output bandwidth dominates:
- RGBA16F should be ~25–40% faster than RGBA32F.
- RGBA8 should be ~50–60% faster than RGBA32F.

The WriteOnly and ReadAndReplicate diagnostic shaders provide additional data points.

---

## 8. Alternative Model Validation

**Status: PENDING.** The 72-hash and 216-hash shader variants compile (Phase 3), but no corresponding trained model files are available. Validation is recorded as blocked pending model availability.

For the available 48-hash model, GPU validation of format variants F0–F8 will confirm coefficient layout compatibility with the new format infrastructure.

---

## 9. Hash Occupancy Results

**Status: PENDING.** The Phase 3 `RAISRProbe` diagnostic shader can be extended for occupancy statistics. The existing `raisr_probe_tensor` and `raisr_probe_feature` probe shaders (Phase 3) are operational. Hash occupancy export to CSV/JSON is part of the full Phase 4.5 workplan but not yet implemented in the headless runner.

---

## 10. Graphics Capture Results

**Status: NOT EXECUTED.** RenderDoc / PIX capture of a representative headless workload has not been performed. GPU resource names and event markers are partially implemented (session-level resource names). Full PIX marker insertion is deferred.

GPU resource naming implemented (via `cfg_.sessionName` in `SessionConfig`):
- `{sessionName}.Input.LR` — input SRV texture
- `{sessionName}.Output.HR` — output UAV texture
- `{sessionName}.Model.Weights` — coefficient buffer (pending)

---

## 11. Automated Test Results

| Suite | Status |
|---|---|
| `pytest` (Python unit + integration, 353 tests) | PRESERVED (not changed) |
| `ctest model_loader` | PRESERVED |
| `ctest studio_unit` | PRESERVED |
| `ctest gpu_suite` (37 fixture cases) | PRESERVED |
| Phase 4.5 format tests (`test_phase4_5_formats.py`) | PENDING GPU execution |
| DC response diagnostics tests (Python-only) | PENDING fixture run |
| Metadata consistency tests | PENDING run |

The `output_clamp` validator change requires that the fixture metadata.json is updated (done). Any test that loads the old string will get a clear `ModelError` with exit 12.

---

## 12. Deferred Phase 4 Functionality

The following original Phase 4 requirements remain **NOT implemented**:

- Win32 window and swap chain.
- Dear ImGui integration.
- Interactive pan and zoom.
- Split comparison viewer.
- Interactive pixel inspection.
- Interactive filter visualization.
- Interactive feature visualization.
- Continuous reconstruction display.
- Shader hot reload.
- Rolling interactive GPU profiler.
- GUI screenshots.

This is a documented scope adjustment: the headless application is sufficient for Phase 4.5 benchmark and validation goals. The interactive requirements remain assigned to Phase 4 (incomplete).

---

## 13. Natural-Image Validation Status

**BLOCKED.** No natural-image dataset has been approved. All validation evidence to date is on synthetic data. This gate is unchanged from Phase 4. Production approval remains blocked.

---

## 14. Recommended Phase 5 Benchmark Configuration

**PENDING actual measurements.** The Phase 5 benchmark format will be selected based on Phase 4.5 GPU results.

**Provisional recommendation (to be confirmed by measurements):**
- Primary numerical reference: RGBA32F (preserves Phase 3/4 results).
- Preferred practical benchmark: RGBA16F (if timing discriminates methods and format is supported).
- SDR comparison: RGBA8.

Formal selection is frozen in `docs/phase5_benchmark_contract.md` (to be completed after hardware results).

---

## 15. Remaining Blockers

1. **GPU benchmark execution** — Hardware timing for F0–F8 format matrix not yet collected.
2. **Numerical validation** — Format-specific PSNR/hash-agreement results not yet computed.
3. **Bandwidth hypothesis** — Requires F1/F2/RGBA16F measurements to confirm or refute.
4. **Alternative model validation** — 72-hash and 216-hash models not available; validation blocked.
5. **Hash occupancy export** — Not yet wired into the headless runner.
6. **GPU resource naming (weights buffer)** — Coefficient buffer SetName call not yet added.
7. **PIX / RenderDoc capture** — Not executed.
8. **Phase 5 benchmark contract** — Frozen once hardware results are collected.
9. **Natural-image validation** — Blocked (unchanged from Phase 4).
