# Coefficient storage integration (Phase 7 completion)

All arithmetic stays FP32 (samples, filter accumulation, colour reconstruction). Only the **storage and decode** of the coefficient
table differs. Selected at compile time with `-D RAISR_WEIGHT_STORAGE=n` (default `0`, which is the unchanged Phase 3 behaviour).
Every weight read in the dense, sparse and Groupshared filter code goes through the single function `RAISRLoadWeights(hash, tap)` in
`shaders/RAISRCommon.hlsli`; element index = `hash * RAISR_FILTER_TAPS + tap`.

| n | Representation | HLSL binding | Resource | Status (see `docs/phase7_report.md` for evidence) |
|---|---|---|---|---|
| 0 | FP32 structured | `StructuredBuffer<float4> FilterWeights : t1`, stride 16 | DEFAULT heap buffer | reference |
| 1 | packed binary16 | `StructuredBuffer<uint2> PackedFilterWeights : t1`, **stride 8** | DEFAULT heap buffer, 8 B per (hash, tap) | implemented, GPU validated (dense model) |
| 2 | FP32 constant buffer | `cbuffer RAISRWeights : register(b1)`, `float4[hash*taps]` | root CBV `[3]`, UPLOAD heap, 256 B aligned | implemented, GPU validated (dense model) |
| 3 | embedded FP32 | `static const float4 RAISR_EMBEDDED_WEIGHTS[taps]` from `RAISREmbeddedWeights.hlsli` | none | compile-verified; single-hash models only |

Packed decode (portable `f16tof32`, no `-enable-16bit-types` needed):

```hlsl
StructuredBuffer<uint2> PackedFilterWeights : register(t1);
float4 LoadFilterWeights(uint index)
{
    uint2 p = PackedFilterWeights[index];
    return float4(f16tof32(p.x & 0xFFFFu), f16tof32(p.x >> 16u), f16tof32(p.y & 0xFFFFu), f16tof32(p.y >> 16u));
}
```

Layout: `x = phase0 | phase1 << 16`, `y = phase2 | phase3 << 16`, little endian.

## Host side (`tests/gpu`)

* `SessionConfig::weightStorage` (`Fp32Structured | PackedFp16 | Fp32Cbv`) must match the DXIL that is loaded; DXIL names carry a
  `_packed` / `_cbv` suffix (`raisr_raw_packed.dxil`, `raisr_fixed_hash_cbv.dxil`, `raisr_raw_packed_rgba16f.dxil`, ...).
* `RaisrSession::SetWeights` converts FP32 -> binary16 with `FloatToHalfBits` (round-to-nearest-even; subnormals preserved; overflow
  or non-finite is an error) or fills a 256-byte-aligned CBV (limit 64 KiB, enforced).
* The root signature gains a fourth parameter, a root CBV at `b1`. It is always bound (to the parameter buffer when unused) so that
  no root parameter is left unset. Existing shaders do not declare `b1`.
* `raisr_gpu_test --weights fp32|packed|cbv`, `--output-format`, `--packed-payload F.bin` (the harness's own conversion must equal
  the Python-generated payload byte for byte) and `--decode-test` (all 65,536 binary16 patterns decoded on the device by the
  production expression, compared bit-exactly with an independent host decode).

## Compatibility matrix

| Shader family | storage 0 | storage 1 | storage 2 | storage 3 |
|---|---|---|---|---|
| Phase 3/5 direct-load, dense | yes | yes | yes | single-hash only |
| Phase 5 direct-load, sparse (`RAISR_SPARSE=1`) | yes | yes | yes | single-hash only |
| Phase 6 Groupshared (`RAISRShared.hlsl`) | yes | yes | not compiled | not compiled |
| orientation-only (e.g. 8x1x1) | yes | yes | yes | n/a |
| non-adaptive (1 hash) | yes | yes | yes | yes |

"yes" means the source supports it; **what was actually compiled or executed is recorded in `docs/phase7_report.md`**, not here.

## Limits and caveats

* CBV: at most 4096 `float4` rows (64 KiB). J0 (1200 rows, 19,200 B) fits; the report states which sizes were exercised.
* A dynamically indexed constant buffer is subject to per-wave serialisation when lanes index different rows. That is a performance
  property to measure, not an assumption; see the benchmark section of the report.
* Embedded constants are not assumed to become immediate operands; the compile tool inspects the disassembly.
* The Phase 3 harness loads **dense** exports only. The sparse J models (d13, s9) need a sparse-aware model loader before they can
  execute; until then their rows are compile-only.
