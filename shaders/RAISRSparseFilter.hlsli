// RAISRSparseFilter.hlsli - polyphase filtering with explicit compile-time tap offsets.
//
// Used by Phase 5 sparse kernel variants (D13, K17, N21, etc.).
// The tap offset array RAISR_TAP_OFFSETS[RAISR_FILTER_TAPS] is emitted by
// tools/generate_shader_config.py from the sparse model's KernelSupport definition.
//
// All arithmetic is FP32.  The loaded LumaPatch must cover all tap offsets.
// The existing dense RAISRFilter.hlsli is NOT included; use one or the other.
//
// Compile-time constants required (from RAISRModelConfig.hlsli or generated header):
//   RAISR_FILTER_TAPS       — number of active taps (e.g. 13 for D13)
//   RAISR_TAP_OFFSETS       — static const int2 array of length RAISR_FILTER_TAPS
//   RAISR_PATCH_RADIUS      — LumaPatch bounding radius (must be >= filter and feature radii)
//   RAISR_PATCH_SIZE        — 2 * RAISR_PATCH_RADIUS + 1
//   RAISR_PATCH_INDEX(dx,dy)— macro from RAISRInput.hlsli
#ifndef RAISR_SPARSE_FILTER_HLSLI
#define RAISR_SPARSE_FILTER_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRInput.hlsli"

// RAISR_TAP_OFFSETS must be defined in the generated model config header.
// If the model is dense, RAISR_FILTER_TAPS == RAISR_FILTER_SIZE * RAISR_FILTER_SIZE
// and RAISR_TAP_OFFSETS enumerates all taps in canonical row-major order.
// If the model is sparse, RAISR_FILTER_TAPS < RAISR_FILTER_SIZE * RAISR_FILTER_SIZE
// and RAISR_TAP_OFFSETS lists only the active taps.
#ifndef RAISR_TAP_OFFSETS
#error "RAISR_TAP_OFFSETS must be defined in the generated model config header for sparse filters"
#endif

float4 LoadFilterWeightsSparse(uint hash, uint tap)
{
    return FilterWeights[hash * RAISR_FILTER_TAPS + tap];
}

// Apply the sparse polyphase filter using the compile-time offset table.
// result.x = phase 0, result.y = phase 1, result.z = phase 2, result.w = phase 3.
float4 ApplySparseFilter(LumaPatch patch, uint hash)
{
    float4 result = 0.0f;
    uint base = hash * RAISR_FILTER_TAPS;

    [unroll]
    for (uint tap = 0; tap < (uint)RAISR_FILTER_TAPS; ++tap)
    {
        int2 offset = RAISR_TAP_OFFSETS[tap];
        float sample = patch.values[RAISR_PATCH_INDEX(offset.x, offset.y)];
        float4 w = FilterWeights[base + tap];
#if RAISR_ACCUM_MAD
        result = mad(sample, w, result);
#else
        result += sample * w;
#endif
    }

    return result;
}

#endif // RAISR_SPARSE_FILTER_HLSLI
