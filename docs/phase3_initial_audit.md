# Phase 3 initial audit

Scope: what the Phase 2 export actually contains versus what the Phase 3 brief (`docs/work/phase3.md`) assumes. Findings that were recorded, not silently fixed.

| # | Finding | Handling |
|---|---|---|
| 1 | The export `metadata.json` says `output_clamp: "[0,1] after filtering (luma); chroma bilinear"`. The CPU reference does **not** clip luma; it clips the final RGB to [0,1]. | The shader follows the CPU reference (luma unclipped, RGB clipped, alpha 1). The metadata string is wrong/imprecise and is only recorded, not parsed. |
| 2 | Phase 2 reports quote 16-hex-char model fingerprints (`84817e5e99143217`); the export holds the full 64-char value. | Same value (prefix). Fixtures record the full fingerprint plus weights SHA-256 plus a separate *shader specialization fingerprint* (`ce2e5ec8…`). |
| 3 | Golden `tests/fixtures/phase2_golden/model.npz` rounds to exactly the exported FP32 table. | Verified; the FP64 master and FP32-coefficient references are therefore consistent. |
| 4 | Fixture arrays exist only for the reduced-hash (8×3×2) model. | Other layouts are compile-tested only. |
| 5 | No export exists for 12×3×2. | Compile-only specialization (same thresholds, flagged `compile_only`), never run on GPU. |
| 6 | A 24×3×3 export (`V3_g3_phase0_prior1e-3`) exists. | Shader config generated from it and compiled; not GPU-validated. |
| 7 | Phase 2 evidence is synthetic-only. | Production approval stays BLOCKED; no superiority claims. |
