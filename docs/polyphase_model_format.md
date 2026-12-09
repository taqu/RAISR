# Polyphase model format v2

`.npz` with `weights` (float64 or float32 on export), `metadata` (JSON), and `stat_*` arrays (count, coefficient sum/min/max, L1, L2, rank, cond, residual, solver, reg, fallback).
Dispatch is by explicit metadata: Phase 0 files carry `format_version = 1`, polyphase files
`model_format_version = 2` and `algorithm = "raisr_polyphase"`. `raisr.model.load_model` (Phase 0) rejects v2;
`load_any_model` dispatches. Phase 0 models load unchanged.

Layout: `weights[hash][tap][phase]`, shape `(hash_count, taps, 4)`; flattened index `((hash*taps + tap)*4 + phase)`.
Views: `flat_weights`, `as_hash_phase_tap()` → `(hash,4,taps)`, `as_6d()` → `(A,S,C,4,fy,fx)`.

Required metadata (validated on load, mismatches raise `ModelFormatError`): `filter_domain` (`lr`), `filter_size`,
`feature_domain` (`lr`|`hr`), `hash_granularity` (`lr_pixel` for V3, `hr_pixel` for V1/V2), `phase_count` 4,
`coefficient_layout`, `coordinate_convention`, `filter_generation_method` (`exact_conversion`|`direct_training`), bin
counts and **frozen thresholds**, `coefficient_precision`, dataset/training provenance; V1 also stores the source model
fingerprint, source filter size and derived support. VARIANT_RULES ties variant to allowed combinations.

Sizes (fp64): 3×3 → 60.75 KiB, 5×5 → 168.75 KiB, 7×7 → 330.75 KiB (216 hashes × 4 phases); Phase 0 11×11 → 816.75 KiB.
fp32 export halves these.
