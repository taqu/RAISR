// RAISRSharedFilter.hlsli - Polyphase filter reading LR luma samples from the groupshared tile.
//
// Provides shared-memory equivalents of ApplyPolyphaseFilter() (RAISRFilter.hlsli) and
// ApplySparseFilter() (RAISRSparseFilter.hlsli), reading pixel values from SharedLuma rather
// than directly from InputTexture.  This eliminates per-thread texture fetches for the filter
// kernel in G1-G6 variants.
//
// Active for RAISR_SHARED_VARIANT >= 1.
//
// The unified macro ApplySharedLumaFilter is defined to ApplySharedLumaFilterDense or
// ApplySharedLumaFilterSparse according to RAISR_SPARSE.
//
// localCenter is the tile-local coordinate of the current LR pixel.
// All tap offsets stay within the tile due to RAISR_INPUT_HALO >= RAISR_FILTER_RADIUS.
#ifndef RAISR_SHARED_FILTER_HLSLI
#define RAISR_SHARED_FILTER_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRSharedInput.hlsli"
#include "RAISRCommon.hlsli"

#if RAISR_SHARED_VARIANT >= 1

// ---- Dense 5x5 (or FILTER_SIZE x FILTER_SIZE) polyphase filter from shared tile ---------------------------
float4 ApplySharedLumaFilterDense(int2 localCenter, uint hash)
{
    float4 result = 0.0f;

    [unroll]
    for (int ky = 0; ky < RAISR_FILTER_SIZE; ++ky)
    {
        [unroll]
        for (int kx = 0; kx < RAISR_FILTER_SIZE; ++kx)
        {
            uint   tap    = (uint)(ky * RAISR_FILTER_SIZE + kx);
            int2   offset = int2(kx - RAISR_FILTER_RADIUS, ky - RAISR_FILTER_RADIUS);
            float  sample = LoadSharedLuma(localCenter + offset);
            float4 w      = FilterWeights[hash * RAISR_FILTER_TAPS + tap];
#if RAISR_ACCUM_MAD
            result = mad(sample, w, result);
#else
            result += sample * w;
#endif
        }
    }
    return result;
}

// ---- Sparse polyphase filter from shared tile (uses RAISR_TAP_OFFSETS compile-time table) -----------------
// Only available when RAISR_SPARSE is defined and RAISR_TAP_OFFSETS is provided by the model config.
#if RAISR_SPARSE
float4 ApplySharedLumaFilterSparse(int2 localCenter, uint hash)
{
    float4 result  = 0.0f;
    uint   base    = hash * RAISR_FILTER_TAPS;

    [unroll]
    for (uint tap = 0; tap < (uint)RAISR_FILTER_TAPS; ++tap)
    {
        int2   offset = RAISR_TAP_OFFSETS[tap];
        float  sample = LoadSharedLuma(localCenter + offset);
        float4 w      = FilterWeights[base + tap];
#if RAISR_ACCUM_MAD
        result = mad(sample, w, result);
#else
        result += sample * w;
#endif
    }
    return result;
}
#endif  // RAISR_SPARSE

// ---- Unified entry point macro -----------------------------------------------------------------------------
#if RAISR_SPARSE
#define ApplySharedLumaFilter ApplySharedLumaFilterSparse
#else
#define ApplySharedLumaFilter ApplySharedLumaFilterDense
#endif

#endif  // RAISR_SHARED_VARIANT >= 1

#endif  // RAISR_SHARED_FILTER_HLSLI
