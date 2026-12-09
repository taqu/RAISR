# Phase 5 Benchmark Contract

**Status: PROVISIONAL — to be frozen after Phase 4.5 GPU hardware results are collected.**

This document defines the conditions under which Phase 5 benchmark measurements are
collected, reported, and compared. All decisions below are locked once the Phase 4.5
hardware run is completed; deviations require an explicit revision with a rationale note.

---

## 1. Hardware Environment

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti (to be confirmed at run time) |
| Driver | 32.0.16.1088 or later (record exact version in result JSON) |
| OS | Windows 11 |
| CPU | Record make/model in result JSON |
| System RAM | Record in result JSON |
| Power mode | Performance; ensure no throttling (Furmark or equivalent pre-run warm-up) |

**GPU identity** is verified by recording the DXGI adapter description string
(`AdapterDesc.Description`) in `environment.json` at the start of every run.
Results collected on a different GPU are tagged with a different `gpu_name` and
are **not** directly comparable to the RTX 4060 Ti reference series.

---

## 2. Primary Resource Formats

**Selection rationale:** pending Phase 4.5 hardware measurements (§6 of
`docs/phase4_5_report.md`). Provisional assignments below; freeze after results.

| Role | Provisional format | Freeze condition |
|---|---|---|
| Numerical reference | RGBA32F (`R32G32B32A32_FLOAT`) | Phase 4.5 F0 passes; bitwise identical to Phase 3/4 baseline |
| Practical benchmark | RGBA16F (`R16G16B16A16_FLOAT`) | F1 PSNR ≥ 60 dB and timing shows ≥ 15 % speedup vs RGBA32F |
| SDR comparison | RGBA8 (`R8G8B8A8_UNORM`) | F2 PSNR ≥ 44 dB |
| Historical reference | RGBA32F | Preserved unconditionally to maintain Phase 3/4 continuity |

If Phase 4.5 results contradict the provisional choices the selection is updated
in §2 and the rationale appended below.

---

## 3. Input Workloads

| ID | Input resolution | Output resolution | Scale |
|---|---|---|---|
| W0 | 1920 × 1080 (1080p) | 3840 × 2160 (4K) | 2× |

Additional resolutions (W1 480p→960p, W2 1280×720→2560×1440) may be added in
Phase 5; they are not part of the frozen comparison set until this document is
updated.

---

## 4. Queue Type

**Compute queue** (`D3D12_COMMAND_LIST_TYPE_COMPUTE`) exclusively. Graphics-queue
measurements are excluded from the comparison set. If a comparison is ever needed,
it is reported in a separate result file tagged `queue_type=graphics`.

---

## 5. Thread Group Configuration

Thread groups are fixed at **8 × 8** for all compute shaders. This matches the
Phase 3/4 configuration and must not change without an explicit revision.

The RAISR V3 architecture maps one shader thread to one LR input pixel.
Dispatch dimensions are therefore derived from the **LR input** resolution, not
the HR output:

```cpp
const uint32_t groupCountX = (inputWidth  + groupSizeX - 1) / groupSizeX;
const uint32_t groupCountY = (inputHeight + groupSizeY - 1) / groupSizeY;
```

For the primary workload (1920 × 1080 LR → 3840 × 2160 HR, group 8 × 8):
```
dispatch_x = (1920 + 7) / 8 = 240
dispatch_y = (1080 + 7) / 8 = 135
dispatch_z = 1
```

Record the actual dispatch dimensions in every benchmark result JSON.

---

## 6. Timing Boundaries

Two distinct timing modes are defined and must **not** be mixed in the same
performance ranking table:

### DispatchOnly

Preserves the Phase 3 / Phase 4 historical measurement boundary.

| Field | Value |
|---|---|
| Timer | `ID3D12QueryHeap` (type `TIMESTAMP`) on the compute command list |
| Start marker | Immediately **before** `Dispatch()` |
| End marker | Immediately **after** `Dispatch()` |
| Resource transitions | **Excluded** from the timed region |
| CPU readback | Excluded |
| Timestamp frequency | From `GetTimestampFrequency()`; converts ticks → ms |

Use `DispatchOnly` when comparing against Phase 3 / Phase 4 historical results.

### CompleteGpuWorkload

Measures the full per-pass GPU cost including required barriers.

| Field | Value |
|---|---|
| Timer | `ID3D12QueryHeap` (type `TIMESTAMP`) on the compute command list |
| Start marker | Before the first resource transition of the measured pass |
| End marker | After the last resource transition of the measured pass |
| Resource transitions | **Included** in the timed region |
| CPU readback | Excluded (resolved after fence signal) |

Use `CompleteGpuWorkload` when profiling the total per-frame GPU budget impact.

Both modes must be collected in Phase 5 benchmark runs and reported separately.

---

## 7. Barrier Policy

Resource states per pass:

| Resource | Before dispatch | After dispatch |
|---|---|---|
| Input (LR) | `COPY_DEST` → `NON_PIXEL_SHADER_RESOURCE` | left in `NON_PIXEL_SHADER_RESOURCE` |
| Output (HR) — benchmark pass | `UNORDERED_ACCESS` | `UNORDERED_ACCESS` (no transition) |
| Output (HR) — readback pass | `UNORDERED_ACCESS` → `COPY_SOURCE` | readback, then `COPY_SOURCE` → `UNORDERED_ACCESS` |
| Coefficient buffer | `NON_PIXEL_SHADER_RESOURCE` throughout | (no transition) |

**Key rule:** do not transition the output resource to `COPY_SOURCE` after every
measured dispatch when no readback is required. The unnecessary barrier inflates
`CompleteGpuWorkload` timings and penalises back-to-back measurement passes.

Transition to `COPY_SOURCE` only on the designated readback pass (last pass of
each measured run). Record whether the readback pass is included in the timing
region.

Use identical resource reuse and barrier policies for all compared candidates.
Barriers are inserted with `ResourceBarrier()` on the same command list as the
dispatch. No `ExecuteIndirect` or split barriers are used.

---

## 8. Warm-up Policy

| Field | Value |
|---|---|
| Warm-up passes | 100 (identical dispatches, results discarded) |
| Measured passes | 500 |
| Reset between warm-up and measurement | GPU idle (`WaitForSingleObject` on fence) |
| Input data | Deterministic synthetic gradient (same seed for every run) |

Warm-up ensures the GPU is in steady thermal and cache state before measurement.
Passes are back-to-back on the same command list submission per pass (no batching).

---

## 9. Statistical Reporting

The following statistics are reported for the 500 measured passes:

| Statistic | Symbol | Description |
|---|---|---|
| Median | p50 | 50th percentile GPU time (ms) |
| p1 | p1 | 1st percentile (best-case floor) |
| p99 | p99 | 99th percentile (worst-case outlier bound) |
| Mean | μ | Arithmetic mean |
| Std dev | σ | Sample standard deviation |
| Min | min | Minimum observed time |
| Max | max | Maximum observed time |

The **primary comparison metric is the median (p50)**. Mean is reported but not
used for ranking due to outlier sensitivity.

Output formats: CSV (one row per pass + summary row), JSON (summary statistics),
console table.

---

## 10. Numerical Acceptance Criteria

These gates must pass before a Phase 5 result is considered valid:

| ID | Condition | Pass criterion |
|---|---|---|
| N0 | RGBA32F output vs Phase 3 reference | max \|diff\| < 2e-5 (preserves Phase 3/4 gate) |
| N1 | RGBA16F output PSNR vs RGBA32F (F0) | ≥ 60 dB; no out-of-\[0,1\] values |
| N2 | RGBA8 output PSNR vs RGBA32F (F0) | ≥ 44 dB; all values multiples of 1/255 ± 1e-5 |
| N3 | RGBA16F input quantization error | max error ≤ 1/255 for values in \[0, 1\] |
| N4 | RGBA8 input quantization error | max error ≤ 2/255 (round-to-nearest UNORM) |
| N5 | Hash agreement (same input, format-preserving) | F1/F2 must share hash distribution with F0 |

Failure of any numerical gate invalidates the benchmark result for the failing
format combination. The RGBA32F reference (N0) must always pass before any other
gate is evaluated.

---

## 11. Methods Benchmarked

| Method | Shader stem | Notes |
|---|---|---|
| Nearest | `baseline_nearest` | Baseline floor |
| Bilinear | `baseline_bilinear` | Baseline interpolation reference |
| Bicubic | `baseline_bicubic` | High-quality baseline |
| RAISR V3 | `raisr_raw` | Primary method |

All four methods are run for each format combination in the comparison set.

---

## 12. Result File Naming

```
outputs/phase5/{run_id}/
  environment.json        — hardware/driver/timestamp
  results.csv             — per-pass timing for all workloads
  results_summary.json    — statistics + acceptance gate outcomes
  dc_response.json        — model DC gain diagnostics (run once per model)
```

`run_id` is `{date}T{time}_{gpu_slug}`, e.g., `20260101T120000_rtx4060ti`.

---

## 13. Change Log

| Revision | Date | Change | Reason |
|---|---|---|---|
| 0.1 (provisional) | 2026-12-09 | Initial draft | Phase 4.5 implementation |
| 0.2 (provisional) | 2026-12-10 | Corrected dispatch to use LR dims (was HR); added DispatchOnly / CompleteGpuWorkload modes; clarified barrier policy (no COPY_SOURCE on every pass) | Phase 5.0 audit §4.1–§4.3 |
| (to be filled) | (after Phase 4.5 GPU run) | Freeze primary formats, record actual timings, promote to v1.0 | Phase 4.5 results |
