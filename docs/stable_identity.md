# Stable artefact identity (Phase 7 completion)

## Why

Phase 5 recorded model "fingerprints" such as `10168611121400547321`. They were produced with Python's built-in `hash()`, which is
randomised per process (`PYTHONHASHSEED`). The seed was not recorded, so those values **cannot be reproduced**. The Phase 7 report
previously showed them as "CORROBORATED" because shape, dtype and the DC constraint matched. That is not identity evidence: any
model with the same shape and a DC-normalised filter bank would have passed. The status is corrected as follows.

| Item | Status |
|---|---|
| Structural validation (shape, dtype, DC residual) | **PASS** |
| Historical fingerprint reproduction | **NOT_REPRODUCIBLE** |
| Historical model identity | **UNVERIFIED** (no immutable historical package or recorded content digest was found) |
| Stable SHA-256 fingerprint | **GENERATED** for every model that was available when the generator ran (see the report for which) |

The current frozen files therefore become the **new SHA-256 reference baseline**. No historical digest is fabricated; the legacy
integer is carried in manifests only as an unverified label (`historical.recorded_label`).

## Five independent identifiers

Implemented in `src/raisr/phase7/identity.py`; every manifest stores the **full** 64-hex digest (truncate only for display).

| # | Key | Input bytes |
|---|---|---|
| 1 | `source_coefficients_sha256` | canonical FP32 coefficients |
| 2 | `complete_model_sha256` | canonical JSON binding (1), shape, dtype, layout and the model metadata (kernel, bins, thresholds, ...) |
| 3 | `packed_fp16_payload_sha256` | the derived `uint2`-per-element binary16 payload |
| 4 | `shader_config_sha256` | generated HLSL/JSON configuration text, CRLF/CR normalised to LF |
| 5 | `shader_bytecode_sha256` | the compiled DXIL container file |

### Canonical coefficient serialisation

* little-endian IEEE binary32, C-contiguous, logical layout `[hash][tap][phase]` with `phase == 4`;
* shape and dtype are validated, non-finite values rejected; FP64 input is rounded to nearest-even FP32 (stated, not hidden);
* the byte stream equals `weights_fp32.bin`, so identity 1 equals that file's SHA-256 (and the Phase 3 `weights_sha256`).

### Canonical JSON (identity 2)

`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`; schema tag `raisr.phase7.identity/1`.

## Regression tests

`tests/unit/phase7/test_identity_fp16_hlsl.py` runs the identity builder in separate Python processes with different
`PYTHONHASHSEED` values and asserts byte-identical manifests. The same test asserts that `hash()` really differs between those
processes, so the test cannot pass vacuously. `test_fixture_manifest_identical_across_processes` does the same for the full fixture
generator.

## What was not changed

Source coefficient files are never rewritten. Derived artefacts (packed payloads, decoded oracle exports) carry their own identities
and a note stating that they are derived.
