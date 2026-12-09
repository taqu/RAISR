// RAISRInput.hlsli - clamp-to-edge integer loads and LR luma patch extraction. All coordinates are SIGNED integer
// texel indices (no half-texel offset, no normalised coordinates); the pixel centre is implicit in Texture2D::Load.
#ifndef RAISR_INPUT_HLSLI
#define RAISR_INPUT_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"

int2 ClampInputCoordinate(int2 coordinate)
{
    int2 maximum = int2(InputSize) - 1;
    return clamp(coordinate, int2(0, 0), maximum);
}

float4 LoadInputColor(int2 coordinate)
{
    return InputTexture.Load(int3(ClampInputCoordinate(coordinate), 0));
}

float LoadInputLuma(int2 coordinate)
{
    return ComputeLuma(LoadInputColor(coordinate).rgb);
}

// Patch entry (dx, dy) in [-R, R]^2, row-major. Compile-time indices only.
#define RAISR_PATCH_INDEX(dx, dy) (((dy) + RAISR_PATCH_RADIUS) * RAISR_PATCH_SIZE + (dx) + RAISR_PATCH_RADIUS)

LumaPatch LoadLumaPatch(int2 center)
{
    LumaPatch patch;
    [unroll]
    for (int dy = -RAISR_PATCH_RADIUS; dy <= RAISR_PATCH_RADIUS; ++dy)
    {
        [unroll]
        for (int dx = -RAISR_PATCH_RADIUS; dx <= RAISR_PATCH_RADIUS; ++dx)
        {
            patch.values[RAISR_PATCH_INDEX(dx, dy)] = LoadInputLuma(center + int2(dx, dy));
        }
    }
    return patch;
}

#endif
