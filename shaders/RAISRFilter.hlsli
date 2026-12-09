// RAISRFilter.hlsli - 4-phase polyphase filtering of the LR luma patch with FP32 accumulation.
//   weights[hash][tap][phase]: StructuredBuffer<float4> element (hash * TAPS + tap) = float4(phase0, phase1, phase2, phase3)
//   result.x = sum_tap patch[tap] * w[hash][tap][0]  ...  result.w = phase 3
#ifndef RAISR_FILTER_HLSLI
#define RAISR_FILTER_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRInput.hlsli"

float4 LoadFilterWeights(uint hash, uint tap)
{
    return FilterWeights[hash * RAISR_FILTER_TAPS + tap];
}

float4 ApplyPolyphaseFilter(LumaPatch patch, uint hash)
{
    float4 result = 0.0f;
    const int offset = RAISR_PATCH_RADIUS - RAISR_FILTER_RADIUS;   // filter support is the central FILTER_SIZE^2 of the patch

    [unroll]
    for (int ky = 0; ky < RAISR_FILTER_SIZE; ++ky)
    {
        [unroll]
        for (int kx = 0; kx < RAISR_FILTER_SIZE; ++kx)
        {
            uint tap = (uint)(ky * RAISR_FILTER_SIZE + kx);                      // row-major, centre = TAPS / 2
            float sample = patch.values[(ky + offset) * RAISR_PATCH_SIZE + kx + offset];
            float4 w = LoadFilterWeights(hash, tap);
#if RAISR_ACCUM_MAD
            result = mad(sample, w, result);
#else
            result += sample * w;
#endif
        }
    }
    return result;
}

#endif
