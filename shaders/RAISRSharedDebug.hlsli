// RAISRSharedDebug.hlsli - Per-pixel diagnostic record writer for Phase 6 shared-memory variants.
//
// Active when RAISR_DEBUG_OUT && RAISR_SHARED_VARIANT >= 1.
//
// Writes the same layout as WriteDebugRecord() (RAISRDebug.hlsli) so that the existing host-side
// debug reader works unchanged.  An additional shared-tile dump is appended after the standard
// fields if RAISR_SHARED_DEBUG_TILE_DUMP is defined (non-zero) — that path is opt-in only.
//
// Record layout (matches RAISR_DEBUG_FLOAT_STRIDE = 32):
//   DebugFloat[pixel * stride + field]:
//     RAISR_DBG_LUMA         (0)  — luma at the LR pixel
//     RAISR_DBG_GX           (1)  — gradient x
//     RAISR_DBG_GY           (2)  — gradient y
//     RAISR_DBG_A..C         (3-5)— structure tensor A, B, C
//     RAISR_DBG_LAMBDA1..2   (6-7)— eigenvalues
//     RAISR_DBG_ORIENTATION  (8)  — orientation in [0, pi)
//     RAISR_DBG_STRENGTH     (9)  — dominant eigenvalue
//     RAISR_DBG_COHERENCE    (10) — coherence
//     RAISR_DBG_PHASE0..3    (11-14) — raw filtered luma per phase
//     RAISR_DBG_RGB0..11     (16-27) — 4 x float3 pre-clip RGB
//   DebugUint[pixel * stride + slot]:
//     slot 0 = angle bin, 1 = strength bin, 2 = coherence bin, 3 = hash
#ifndef RAISR_SHARED_DEBUG_HLSLI
#define RAISR_SHARED_DEBUG_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRCommon.hlsli"

#if RAISR_DEBUG_OUT && RAISR_SHARED_VARIANT >= 1

// WriteSharedDebugRecord mirrors the WriteDebugRecord signature but is compiled when
// RAISR_SHARED_VARIANT >= 1 to allow variant-specific additions in the future.
void WriteSharedDebugRecord(
    uint2         coordinate,
    int2          localCenter,
    float         luma,
    float2        gradient,
    StructureTensor tensor,
    FeatureValues features,
    FeatureBins   bins,
    uint          hash,
    float4        reconstructedLuma,
    float3        rawRgb[4])
{
    uint pixel = coordinate.y * InputSize.x + coordinate.x;

    // --- Float record ---
    uint fb = pixel * RAISR_DEBUG_FLOAT_STRIDE;
    DebugFloat[fb + RAISR_DBG_LUMA]        = luma;
    DebugFloat[fb + RAISR_DBG_GX]          = gradient.x;
    DebugFloat[fb + RAISR_DBG_GY]          = gradient.y;
    DebugFloat[fb + RAISR_DBG_A]           = tensor.A;
    DebugFloat[fb + RAISR_DBG_B]           = tensor.B;
    DebugFloat[fb + RAISR_DBG_C]           = tensor.C;
    DebugFloat[fb + RAISR_DBG_LAMBDA1]     = features.lambda1;
    DebugFloat[fb + RAISR_DBG_LAMBDA2]     = features.lambda2;
    DebugFloat[fb + RAISR_DBG_ORIENTATION] = features.orientation;
    DebugFloat[fb + RAISR_DBG_STRENGTH]    = features.strength;
    DebugFloat[fb + RAISR_DBG_COHERENCE]   = features.coherence;

    [unroll]
    for (uint p = 0u; p < 4u; ++p)
    {
        DebugFloat[fb + RAISR_DBG_PHASE0 + p]        = reconstructedLuma[p];
        DebugFloat[fb + RAISR_DBG_RGB0   + p * 3u + 0u] = rawRgb[p].x;
        DebugFloat[fb + RAISR_DBG_RGB0   + p * 3u + 1u] = rawRgb[p].y;
        DebugFloat[fb + RAISR_DBG_RGB0   + p * 3u + 2u] = rawRgb[p].z;
    }

    // --- Uint record ---
    uint ub = pixel * RAISR_DEBUG_UINT_STRIDE;
    DebugUint[ub + 0u] = bins.angle;
    DebugUint[ub + 1u] = bins.strength;
    DebugUint[ub + 2u] = bins.coherence;
    DebugUint[ub + 3u] = hash;
}

#endif  // RAISR_DEBUG_OUT && RAISR_SHARED_VARIANT >= 1

#endif  // RAISR_SHARED_DEBUG_HLSLI
