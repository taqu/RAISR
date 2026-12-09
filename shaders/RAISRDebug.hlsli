// RAISRDebug.hlsli - per-pixel diagnostic record writer (compiled in only when RAISR_DEBUG_OUT).
#ifndef RAISR_DEBUG_HLSLI
#define RAISR_DEBUG_HLSLI

#include "RAISRCommon.hlsli"

#if RAISR_DEBUG_OUT
void WriteDebugRecord(uint2 coordinate, float luma, float2 gradient, StructureTensor tensor, FeatureValues f,
                      FeatureBins bins, uint hash, float4 rawPhases, float3 rawRgb[4])
{
    uint pixel = coordinate.y * InputSize.x + coordinate.x;
    uint fb = pixel * RAISR_DEBUG_FLOAT_STRIDE;
    DebugFloat[fb + RAISR_DBG_LUMA]        = luma;
    DebugFloat[fb + RAISR_DBG_GX]          = gradient.x;
    DebugFloat[fb + RAISR_DBG_GY]          = gradient.y;
    DebugFloat[fb + RAISR_DBG_A]           = tensor.A;
    DebugFloat[fb + RAISR_DBG_B]           = tensor.B;
    DebugFloat[fb + RAISR_DBG_C]           = tensor.C;
    DebugFloat[fb + RAISR_DBG_LAMBDA1]     = f.lambda1;
    DebugFloat[fb + RAISR_DBG_LAMBDA2]     = f.lambda2;
    DebugFloat[fb + RAISR_DBG_ORIENTATION] = f.orientation;
    DebugFloat[fb + RAISR_DBG_STRENGTH]    = f.strength;
    DebugFloat[fb + RAISR_DBG_COHERENCE]   = f.coherence;
    [unroll]
    for (uint p = 0; p < 4; ++p)
    {
        DebugFloat[fb + RAISR_DBG_PHASE0 + p] = rawPhases[p];
        DebugFloat[fb + RAISR_DBG_RGB0 + p * 3 + 0] = rawRgb[p].x;
        DebugFloat[fb + RAISR_DBG_RGB0 + p * 3 + 1] = rawRgb[p].y;
        DebugFloat[fb + RAISR_DBG_RGB0 + p * 3 + 2] = rawRgb[p].z;
    }
    uint ub = pixel * RAISR_DEBUG_UINT_STRIDE;
    DebugUint[ub + 0] = bins.angle;
    DebugUint[ub + 1] = bins.strength;
    DebugUint[ub + 2] = bins.coherence;
    DebugUint[ub + 3] = hash;
}
#endif

#endif
