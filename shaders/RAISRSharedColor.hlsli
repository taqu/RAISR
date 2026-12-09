// RAISRSharedColor.hlsli - Shared color tile and chroma reconstruction for G2 / G6 variants.
//
// Active when RAISR_SHARED_VARIANT == 2 || RAISR_SHARED_VARIANT == 6.
//
// Stores Y, Cb, Cr in separate groupshared float arrays (SoA layout, RAISR_SHARED_COLOR_MODE == 0).
// The luma channel from SharedY duplicates SharedLuma — both are populated in LoadSharedColorTile so
// that SharedGradientAtLocal (which reads SharedLuma) continues to work for G6.
//
// Coordinate system: same tile-local space as RAISRSharedInput.hlsli.
//
// Output function StoreSharedOutputBlock replaces StoreOutputBlock (RAISROutput.hlsli):
//   - Uses SharedBilinearChroma instead of LoadChromaPatch + BilinearChroma.
//   - Same bilinear interpolation weights as the reference (px bit 0 -> 0.75/0.25; py bit 1 -> 0.25/0.75).
#ifndef RAISR_SHARED_COLOR_HLSLI
#define RAISR_SHARED_COLOR_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRSharedInput.hlsli"
#include "RAISRColor.hlsli"
#include "RAISRCommon.hlsli"

#if RAISR_SHARED_VARIANT == 2 || RAISR_SHARED_VARIANT == 6

// ---- Groupshared color arrays (SoA YCbCr, default mode) ----------------------------------------------------
groupshared float SharedY [SHARED_LUMA_STRIDE * TILE_HEIGHT];
groupshared float SharedCb[SHARED_LUMA_STRIDE * TILE_HEIGHT];
groupshared float SharedCr[SHARED_LUMA_STRIDE * TILE_HEIGHT];

// ---- Cooperative color tile load ---------------------------------------------------------------------------
// Loads Y, Cb, Cr for the full tile (including halo) from InputTexture.
// Also writes SharedLuma from the Y channel so that SharedGradientAtLocal works correctly for G6.
void LoadSharedColorTile(uint2 groupID, uint groupIndex)
{
    int2 groupOrigin = int2(groupID) * int2(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y);

    for (uint i = groupIndex; i < (uint)TILE_ELEMENTS; i += (uint)RAISR_GROUP_THREADS)
    {
        int tileX = (int)(i % (uint)TILE_WIDTH);
        int tileY = (int)(i / (uint)TILE_WIDTH);

        int2 srcCoord = groupOrigin + int2(tileX, tileY) - int2(RAISR_INPUT_HALO, RAISR_INPUT_HALO);
        srcCoord = clamp(srcCoord, int2(0, 0), int2(InputSize) - 1);

        float3 rgb  = InputTexture.Load(int3(srcCoord, 0)).rgb;
        float  y    = ComputeLuma(rgb);
        float2 cbcr = ComputeChroma(rgb, y);

        uint addr = (uint)(tileY * SHARED_LUMA_STRIDE + tileX);
        SharedY [addr] = y;
        SharedCb[addr] = cbcr.x;
        SharedCr[addr] = cbcr.y;
        // Keep SharedLuma in sync so gradient functions work for G6 adaptive features.
        SharedLuma[addr] = y;
    }
}

// ---- Per-thread shared color access ------------------------------------------------------------------------
float3 LoadSharedYCbCr(int2 tileCoord)
{
    uint addr = (uint)(tileCoord.y * SHARED_LUMA_STRIDE + tileCoord.x);
    return float3(SharedY[addr], SharedCb[addr], SharedCr[addr]);
}

// ---- Bilinear chroma interpolation from shared tile --------------------------------------------------------
// Replicates BilinearChroma() from RAISROutput.hlsli but reads from SharedCb / SharedCr.
// localCenter is the tile-local coordinate of the LR pixel (not halo-relative — the actual pixel tile pos).
// phase 0 = (px=0, py=0): top-left HR sub-pixel  -> bilinear weight toward (-1,  0) in x, (-1,  0) in y
// phase 1 = (px=1, py=0): top-right              -> bilinear weight toward ( 0, +1) in x, (-1,  0) in y
// phase 2 = (px=0, py=1): bottom-left            -> bilinear weight toward (-1,  0) in x, ( 0, +1) in y
// phase 3 = (px=1, py=1): bottom-right           -> bilinear weight toward ( 0, +1) in x, ( 0, +1) in y
// See RAISROutput.hlsli BilinearChroma for the exact weight derivation.
float2 SharedBilinearChroma(int2 localCenter, uint phase)
{
    uint px = phase & 1u;
    uint py = phase >> 1;

    // Along x: pair (x0, x0+1) with weight of x0+1 = fx.
    int   x0 = px ? 0  : -1;
    int   y0 = py ? 0  : -1;
    float fx = px ? 0.25f : 0.75f;
    float fy = py ? 0.25f : 0.75f;

    // Tile-local coordinates of the four bilinear neighbours.
    int2 p00 = localCenter + int2(x0,     y0    );
    int2 p10 = localCenter + int2(x0 + 1, y0    );
    int2 p01 = localCenter + int2(x0,     y0 + 1);
    int2 p11 = localCenter + int2(x0 + 1, y0 + 1);

    // Clamp to tile bounds to handle image edges (mirror of clamp-to-edge in LoadInputColor).
    int2 tileMin = int2(0, 0);
    int2 tileMax = int2(TILE_WIDTH - 1, TILE_HEIGHT - 1);
    p00 = clamp(p00, tileMin, tileMax);
    p10 = clamp(p10, tileMin, tileMax);
    p01 = clamp(p01, tileMin, tileMax);
    p11 = clamp(p11, tileMin, tileMax);

    uint a00 = (uint)(p00.y * SHARED_LUMA_STRIDE + p00.x);
    uint a10 = (uint)(p10.y * SHARED_LUMA_STRIDE + p10.x);
    uint a01 = (uint)(p01.y * SHARED_LUMA_STRIDE + p01.x);
    uint a11 = (uint)(p11.y * SHARED_LUMA_STRIDE + p11.x);

    float2 c00 = float2(SharedCb[a00], SharedCr[a00]);
    float2 c10 = float2(SharedCb[a10], SharedCr[a10]);
    float2 c01 = float2(SharedCb[a01], SharedCr[a01]);
    float2 c11 = float2(SharedCb[a11], SharedCr[a11]);

    float2 top = (1.0f - fx) * c00 + fx * c10;
    float2 bot = (1.0f - fx) * c01 + fx * c11;
    return (1.0f - fy) * top + fy * bot;
}

// ---- Output block store using shared chroma ----------------------------------------------------------------
// Replacement for StoreOutputBlock in RAISROutput.hlsli.
// coordinate  = absolute LR pixel coordinate (dispatchThreadID.xy).
// luma        = four reconstructed luma values (phase 0..3).
// localCenter = tile-local coordinate of the LR pixel.
// rawRgb      = output: unclipped reconstructed RGB for the four HR sub-pixels (for debug).
void StoreSharedOutputBlock(uint2 coordinate, float4 luma, int2 localCenter, out float3 rawRgb[4])
{
    uint2 baseHR       = coordinate * 2u;
    float lumaPhase[4] = { luma.x, luma.y, luma.z, luma.w };

    [unroll]
    for (uint p = 0; p < 4u; ++p)
    {
        float2 cbcr = SharedBilinearChroma(localCenter, p);
        float3 raw  = YCbCrToRGB(lumaPhase[p], cbcr.x, cbcr.y);
        rawRgb[p]   = raw;
        OutputTexture[baseHR + uint2(p & 1u, p >> 1)] = float4(saturate(raw), 1.0f);
    }
}

#endif  // RAISR_SHARED_VARIANT == 2 || RAISR_SHARED_VARIANT == 6

#endif  // RAISR_SHARED_COLOR_HLSLI
