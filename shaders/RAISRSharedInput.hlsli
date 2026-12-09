// RAISRSharedInput.hlsli - Cooperative groupshared luminance tile loading and per-thread shared reads.
//
// Provides:
//   - groupshared float SharedLuma[SHARED_LUMA_STRIDE * TILE_HEIGHT]  (variants G1+)
//   - LoadSharedLumaTile(groupID, groupIndex)  — all threads cooperate to fill the tile
//   - LoadSharedLuma(tileCoord)                — per-thread shared tile read
//   - SharedGradientAtLocal(lumaLocal)         — centred-difference gradient from SharedLuma
//   - ComputeStructureTensorFromSharedLuma(localCenter, coordinate)  — tensor using SharedLuma
//
// The "local" coordinate system has origin at the top-left of the TILE (including halo), so the
// first "active" thread column/row is at local offset (RAISR_INPUT_HALO, RAISR_INPUT_HALO).
#ifndef RAISR_SHARED_INPUT_HLSLI
#define RAISR_SHARED_INPUT_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"

// ---- Groupshared luma tile (active for G1 and above) -------------------------------------------------------
#if RAISR_SHARED_VARIANT >= 1
groupshared float SharedLuma[SHARED_LUMA_STRIDE * TILE_HEIGHT];
#endif

// ---- Cooperative tile load ---------------------------------------------------------------------------------
// Every thread participates; each thread loads ceil(TILE_ELEMENTS / GROUP_THREADS) texels.
// Linear stride over TILE_ELEMENTS ensures full coverage without branch divergence among groups.
#if RAISR_SHARED_VARIANT >= 1
void LoadSharedLumaTile(uint2 groupID, uint groupIndex)
{
    // Top-left corner of the input tile (may be negative if the group is at the image border).
    int2 groupOrigin = int2(groupID) * int2(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y);

    for (uint i = groupIndex; i < (uint)TILE_ELEMENTS; i += (uint)RAISR_GROUP_THREADS)
    {
        int tileX = (int)(i % (uint)TILE_WIDTH);
        int tileY = (int)(i / (uint)TILE_WIDTH);

        // Source coordinate in input image space; may be out of bounds — clamp to edge.
        int2 srcCoord = groupOrigin + int2(tileX, tileY) - int2(RAISR_INPUT_HALO, RAISR_INPUT_HALO);
        srcCoord = clamp(srcCoord, int2(0, 0), int2(InputSize) - 1);

        float3 rgb = InputTexture.Load(int3(srcCoord, 0)).rgb;
        SharedLuma[tileY * SHARED_LUMA_STRIDE + tileX] = ComputeLuma(rgb);
    }
}
#endif  // RAISR_SHARED_VARIANT >= 1

// ---- Per-thread shared luma access -------------------------------------------------------------------------
// tileCoord is in tile-local space: (0,0) = top-left of halo, (HALO, HALO) = first active thread.
#if RAISR_SHARED_VARIANT >= 1
float LoadSharedLuma(int2 tileCoord)
{
    return SharedLuma[tileCoord.y * SHARED_LUMA_STRIDE + tileCoord.x];
}
#endif

// ---- Per-pixel centred-difference gradient from SharedLuma -------------------------------------------------
// lumaLocal must be in tile-local coordinates.  The ±1 neighbours are always within the tile because:
//   - gradient tile region [TENSOR_RADIUS, TILE-TENSOR_RADIUS) has at least HALO-TENSOR_RADIUS ≥ 1 margin.
#if RAISR_SHARED_VARIANT >= 1
float2 SharedGradientAtLocal(int2 lumaLocal)
{
    float left   = LoadSharedLuma(lumaLocal + int2(-1,  0));
    float right  = LoadSharedLuma(lumaLocal + int2( 1,  0));
    float top    = LoadSharedLuma(lumaLocal + int2( 0, -1));
    float bottom = LoadSharedLuma(lumaLocal + int2( 0,  1));
    return float2((right - left) * 0.5f, (bottom - top) * 0.5f);
}
#endif

// ---- Structure tensor from SharedLuma (G1 / G2) ------------------------------------------------------------
// Replicates ComputeStructureTensorFromPatch() double-clamp semantics:
//   - For tensor offset (i,j), if the absolute coordinate is outside the image, the gradient is
//     evaluated at the clamped position (i or j zeroed) rather than clamped luma values.
// localCenter is the tile-local coordinate of the current LR pixel (= groupThreadID.xy + HALO).
// coordinate   is the absolute image coordinate of the current LR pixel.
#if RAISR_SHARED_VARIANT >= 1
StructureTensor ComputeStructureTensorFromSharedLuma(int2 localCenter, int2 coordinate)
{
    StructureTensor tensor;
    tensor.A = 0.0f;
    tensor.B = 0.0f;
    tensor.C = 0.0f;

    int2 imgSize = int2(InputSize);

    [unroll]
    for (int j = -RAISR_TENSOR_RADIUS; j <= RAISR_TENSOR_RADIUS; ++j)
    {
        bool clampY = (coordinate.y + j) < 0 || (coordinate.y + j) >= imgSize.y;
        [unroll]
        for (int i = -RAISR_TENSOR_RADIUS; i <= RAISR_TENSOR_RADIUS; ++i)
        {
            bool clampX = (coordinate.x + i) < 0 || (coordinate.x + i) >= imgSize.x;
            // Double-clamp: if coordinate is outside image, evaluate gradient at the clamped position.
            int2 effLocal = localCenter + int2(clampX ? 0 : i, clampY ? 0 : j);
            float2 g = SharedGradientAtLocal(effLocal);

            int gaussIdx = (j + RAISR_TENSOR_RADIUS) * RAISR_TENSOR_WINDOW + (i + RAISR_TENSOR_RADIUS);
            float w = RAISR_GAUSS_WEIGHTS[gaussIdx];
            tensor.A += w * g.x * g.x;
            tensor.B += w * g.x * g.y;
            tensor.C += w * g.y * g.y;
        }
    }
    return tensor;
}
#endif  // RAISR_SHARED_VARIANT >= 1

#endif  // RAISR_SHARED_INPUT_HLSLI
