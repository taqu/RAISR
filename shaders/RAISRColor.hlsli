// RAISRColor.hlsli - BT.601 full-range YCbCr on gamma-encoded RGB (constants generated from the model metadata).
//   Y  = KR R + KG G + KB B          Cb = 0.5 + (B - Y) / (2 (1 - KB))      Cr = 0.5 + (R - Y) / (2 (1 - KR))
//   R  = Y + 2 (1 - KR) (Cr - 0.5)   B  = Y + 2 (1 - KB) (Cb - 0.5)        G  = (Y - KR R - KB B) / KG
// No sRGB decode is applied anywhere: InputTexture must hold the same gamma-encoded values the model was trained on.
#ifndef RAISR_COLOR_HLSLI
#define RAISR_COLOR_HLSLI

#include "RAISRCommon.hlsli"

float ComputeLuma(float3 color)
{
    // explicit left-to-right order, same as the CPU reference (KR*r + KG*g + KB*b)
    return RAISR_LUMA_WEIGHTS.x * color.r + RAISR_LUMA_WEIGHTS.y * color.g + RAISR_LUMA_WEIGHTS.z * color.b;
}

// returns float2(Cb, Cr)
float2 ComputeChroma(float3 color, float luma)
{
    float kr = RAISR_LUMA_WEIGHTS.x;
    float kb = RAISR_LUMA_WEIGHTS.z;
    return float2(0.5f + (color.b - luma) / (2.0f * (1.0f - kb)),
                  0.5f + (color.r - luma) / (2.0f * (1.0f - kr)));
}

float3 YCbCrToRGB(float y, float cb, float cr)
{
    float kr = RAISR_LUMA_WEIGHTS.x;
    float kg = RAISR_LUMA_WEIGHTS.y;
    float kb = RAISR_LUMA_WEIGHTS.z;
    float r = y + 2.0f * (1.0f - kr) * (cr - 0.5f);
    float b = y + 2.0f * (1.0f - kb) * (cb - 0.5f);
    float g = (y - kr * r - kb * b) / kg;
    return float3(r, g, b);
}

#endif
