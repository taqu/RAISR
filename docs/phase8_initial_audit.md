# Phase 8.0 initial audit

Machine-readable form: `outputs/phase8/audit/readiness.json` (`experiments/phase8/run_readiness_audit.py`). Status vocabulary: implemented / verified / measured / unavailable / blocked.

| Item | Status | Detail |
|---|---|---|
| Reference hash (H0) | implemented | `shaders/RAISRHash.hlsli`; policy documented in `docs/algebraic_hash_classification.md` (snap before eigenvalues, tolerance isotropy, no coherence epsilon, flat tensors quantise zero features, threshold rule `bin = #{t <= v}`) |
| Phase 7 baseline | implemented | library, tests, harness; hardware evidence for the golden stand-in only |
| Frozen models J0/J3/J7/J9/J10 | **unavailable** | `BLOCKED_MISSING_MODEL`: not on this machine |
| Frozen thresholds (`outputs/phase5/reference/r1/thresholds.json`) | **unavailable** | `BLOCKED_MISSING_THRESHOLDS`; no threshold was guessed or recalibrated |
| Executable model | verified | Phase 3 golden export: dense, 8x3x2, 5x5. A **J0-shaped stand-in, not J0**; SHA-256 re-verified against its metadata |
| Sparse (D13/S9) GPU loader | **unavailable** | harness loads dense exports only. D13 variants are compile-only; J3/J7 GPU rows blocked |
| Phase 6 hardware baseline | unavailable | `BLOCKED_MISSING_GPU_BASELINE`; comparisons use H0 measured in the same run |
| GPU | measured | RTX 4060 Ti (driver 32.0.16.1088, SM 6.8); Intel UHD 770 also present, not used |
| Compiler | available | DXC 1.9.0.5512, `-O3`, cs_6_2 |

## Findings that changed the work

1. **Non-adaptive direct-load defect (fixed).** For one-hash models (J9/J10-shaped) `RAISR.hlsl` still computed gradients, tensor, eigen-analysis and `atan2` although the hash is fixed. It was bypassed: those shaders dropped from 664 to 411 and from 624 to 327 DXIL instructions, with no atan/sqrt/fdiv left. DXIL of the 48-hash H0 shader is **bit-identical** before and after the edit (hashes in `outputs/phase8/audit/`). Consequently the J9/J10 sizes in `docs/phase7_report.md` are stale.
2. **Reference wrap rounding.** `theta + pi` rounds to `pi` for a direction a hair below the +x axis and the reference wraps it to bin 0 (ideal bin 7). Only reachable for 0 < |y/x| < ~ulp(pi) because |B| <= 1e-12*tr is snapped first. Documented, not "fixed" in H0.
3. The debug record's per-feature bins always come from the reference path; only `hash` reflects the variant. The pipeline therefore decodes variant bins from the hash.
