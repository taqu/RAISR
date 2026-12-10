# Phase 6 Initial Audit

**Generated:** 2026-12-10
**Required by:** phase6.md §3

---

## Section 1: Repository Revision

| Field | Value |
|---|---|
| Git revision | cb33a14d84ea233ab0a98e24d247817a85a7ef0b |
| Git branch | featrues/phase6 |
| Build status | CMake Release build requires Windows + DXC |
| DXC availability | PENDING — requires Windows SDK or manual installation |
| Shader model | cs_6_2 |

**Note:** The working branch is `featrues/phase6` (branch name contains a known typo carried forward from earlier phases; the typo is intentional to preserve branch continuity).

---

## Section 2: Available Trained Models

All five Phase 5 candidate models are present and frozen for Phase 6. Coefficient files are read-only references at `outputs/phase5/models/`.

### J0 — S25 Reference

| Field | Value |
|---|---|
| Path | `outputs/phase5/models/j0/` |
| Kernel | s25 |
| Hash config | 8×3×2 (angle × strength × coherence) |
| Hash count | 48 |
| Tap count | 25 |
| Coefficient bytes | 19,200 |
| Model fingerprint | 10168611121400547321 |
| Required halo | 2 |
| CPU validation | CPU_VALIDATED |
| GPU validation | PENDING_HARDWARE |

### J3 — D13 Full Hash

| Field | Value |
|---|---|
| Path | `outputs/phase5/models/j3/` |
| Kernel | d13 |
| Hash config | 8×3×2 (angle × strength × coherence) |
| Hash count | 48 |
| Tap count | 13 |
| Coefficient bytes | 9,984 |
| Model fingerprint | 13290490751528607002 |
| Required halo | 2 |
| CPU validation | CPU_VALIDATED |
| GPU validation | PENDING_HARDWARE |

### J7 — D13 Reduced Hash (Orientation Only)

| Field | Value |
|---|---|
| Path | `outputs/phase5/models/j7/` |
| Kernel | d13 |
| Hash config | 8×1×1 (angle only) |
| Hash count | 8 |
| Tap count | 13 |
| Coefficient bytes | 1,664 |
| Model fingerprint | 5773766863261666396 |
| Required halo | 2 |
| CPU validation | CPU_VALIDATED |
| GPU validation | PENDING_HARDWARE |

### J9 — Non-Adaptive D13

| Field | Value |
|---|---|
| Path | `outputs/phase5/models/j9/` |
| Kernel | d13 |
| Hash config | 1×1×1 (no adaptation) |
| Hash count | 1 |
| Tap count | 13 |
| Coefficient bytes | 208 |
| Model fingerprint | 12432258302916328872 |
| Required halo | 2 |
| CPU validation | CPU_VALIDATED |
| GPU validation | PENDING_HARDWARE |

### J10 — Non-Adaptive S9

| Field | Value |
|---|---|
| Path | `outputs/phase5/models/j10/` |
| Kernel | s9 |
| Hash config | 1×1×1 (no adaptation) |
| Hash count | 1 |
| Tap count | 9 |
| Coefficient bytes | 144 |
| Model fingerprint | 8322623299274739337 |
| Required halo | 1 |
| CPU validation | CPU_VALIDATED |
| GPU validation | PENDING_HARDWARE |

---

## Section 3: Phase 5 GPU Validation Status

| Item | Status |
|---|---|
| Phase 5 GPU numerical validation | PENDING_HARDWARE (no D3D12 adapter detected) |
| Phase 5 direct-load timings (G0 baseline) | NOT MEASURED |
| Phase 4.5 format validation | PENDING_HARDWARE |
| GPU fixtures | GENERATED at `outputs/phase5/gpu_validation/fixtures/` |

Phase 5 CPU evaluation is complete. All five candidate models have been validated on CPU. GPU execution requires a Direct3D 12 hardware adapter, which is not available in the current development environment (host: LEMON).

---

## Section 4: Shader Infrastructure

| Item | Status |
|---|---|
| Phase 3/5 direct-load shaders | PRESENT — `RAISR.hlsl`, `RAISRSparseFilter.hlsli`, and related includes |
| DXC availability | Requires Windows SDK or manual installation |
| Build system | CMake 3.21+, `RAISR_BUILD_SHADERS=ON` |
| Shader model target | cs_6_2 |
| Phase 6 shader flag | `RAISR_PHASE6_SHADERS=ON` |

Existing Phase 3 and Phase 5 direct-load (G0) shaders are present in the repository. Phase 6 shared-memory variants (G1–G6) require new HLSL source files. DXC must be on the system path or supplied via `-DxcPath` to compile.

---

## Section 5: Benchmark Contract

| Field | Value |
|---|---|
| Version | v0.2 (provisional) |
| Freeze condition | Pending Phase 4.5 GPU validation |
| Primary input resolution | 1920×1080 |
| Primary output resolution | 3840×2160 |
| Scale factor | 2× |
| Baseline thread group | 8×8 |
| Warmup iterations | 100 |
| Benchmark iterations | 500 |
| Repetitions | 3 |
| Primary format (numerical) | RGBA32F |
| Practical benchmark format | RGBA16F (provisional) |

Contract v0.2 is provisional. It will be frozen once Phase 4.5 GPU hardware results are collected. See `docs/phase5_benchmark_contract.md` for full terms.

---

## Section 6: Hardware Adapters

| Field | Value |
|---|---|
| Development host | LEMON |
| OS | Windows 11 (10.0.26200) |
| D3D12 adapter | NOT_DETECTED |
| D3D12 feature level target | 12_0 |
| Target platform | Windows workstation with discrete GPU (RTX 4060 Ti reference) |

No Direct3D 12 hardware adapter was detected during Phase 5 CPU evaluation. All GPU-dependent steps are blocked until hardware becomes available.

---

## Section 7: Remaining Blockers

| Blocker | Reason |
|---|---|
| Phase 5 GPU numerical validation | BLOCKED — no D3D12 hardware |
| Phase 5 direct-load baseline measurement | BLOCKED — no D3D12 hardware |
| Phase 6 GPU numerical validation | BLOCKED — no D3D12 hardware |
| Phase 6 performance benchmarks | BLOCKED — no D3D12 hardware |
| Phase 4.5 benchmark contract freeze | BLOCKED — no D3D12 hardware |
| Shader compilation | READY (requires DXC on Windows) — not blocked by hardware |

---

## Section 8: Available CPU-Side Work (§3.2)

Per phase6.md §3.2, the following may proceed without GPU hardware:

| Work Item | Status |
|---|---|
| Shared-memory HLSL implementation (G1–G6) | PROCEEDING |
| CPU tile indexing simulation | PROCEEDING |
| Cooperative loading validation | PROCEEDING |
| Boundary semantics tests | PROCEEDING |
| Shader configuration generation | PROCEEDING |
| Shader compilation (DXC on Windows) | READY |
| GPU fixture preparation | READY |
| Benchmark automation | PROCEEDING |

---

## Section 9: Model Freeze Confirmation

Per phase6.md §3.3: Phase 5 candidate coefficients are **frozen**. Files at `outputs/phase5/models/` are read-only references. No retraining will occur during Phase 6. The five candidates J0, J3, J7, J9, J10 are locked. Any modification to coefficient data would invalidate the model fingerprints recorded above and in `outputs/phase5/final/phase6_candidates.json`.
