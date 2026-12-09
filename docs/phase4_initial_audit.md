# Phase 4 initial audit

Actual repository state at the start of Phase 4 (branch `featrues/phase3`, Phase 3 work uncommitted).

| Check (brief §2) | Result |
|---|---|
| CPU reference tests | 313 pytest tests pass (re-run before Phase 4 work). |
| HLSL compilation tests | 12 compile tests pass (preferred 8×3×2, 12×3×2 compile-only, 24×3×3, all modes, probes, failure modes). |
| GPU numerical validation | Executed on RTX 4060 Ti only: 37/37 fixture cases clean, zero debug-layer errors. Hash agreement 99.80 % on adversarial fixtures (all "Angle boundary"), 99.997 % on the Phase 2 test split. |
| Supported model configs | Shader specialization is compile-time. Preferred 8×3×2 is GPU-validated; 12×3×2 (compile-only, no export) and 24×3×3 are compile-only. |
| Resource bindings | b0 `RAISRParameters`, t0 input `Texture2D<float4>`, t1 `StructuredBuffer<float4>` weights, u0 output `RWTexture2D<float4>`; t2/u1/u2 diagnostic modes only. |
| Coefficient layout | `[hash][tap][phase]`, one `float4` (4 phases) per `[hash][tap]`, 1200 elements, 18.75 KiB. |
| GPU timestamps | Implemented in `RaisrSession::Benchmark` (two timestamps around each Dispatch, UAV barrier outside the pair), **compute queue**. |
| D3D12 infrastructure | `tests/gpu`: adapter selection, device, compute queue, fence, root signature, upload/readback, debug-layer drain. No swap chain, no direct queue, no descriptor allocator, no resource naming, no event markers, no deferred destruction (every operation waits on the fence). |
| Diagnostic shader variants | Debug-output and fixed-hash modes and tensor/feature probe kernels exist (Phase 3); not yet exposed by any viewer. |
| Unresolved numerical issue | GPU `atan` flips the angle bin when orientation lies exactly on a bin boundary (adversarial content). Open; deferred to Phase 8. Documented in `docs/phase3_report.md`. |

## Consequences for Phase 4
* Phase 3 is sufficient to use `raisr_raw.dxil` as the reference; no Phase 3 correctness blocker had to be fixed first.
* The Phase 3 D3D12 code lives in `tests/gpu`. It was promoted to a reusable static library target `raisr_d3d12` (same sources, no behavioural change) and is reused by the Phase 4 runtime rather than duplicated.
* Direct queue, swap chain, ImGui, deferred resource destruction and capture-friendly naming are **new work**, not reuse.
* Only the compute queue exists today; Phase 3 and Phase 4 timings are therefore both compute-queue numbers.
* Natural-image validation remains blocked; no new model was trained.
