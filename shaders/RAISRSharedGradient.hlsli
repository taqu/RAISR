// RAISRSharedGradient.hlsli - Cooperative groupshared gradient and gradient-product field for G3-G6.
//
// G3 (RAISR_SHARED_VARIANT == 3):
//   groupshared float SharedGx[GRADIENT_ELEMENTS]
//   groupshared float SharedGy[GRADIENT_ELEMENTS]
//   ComputeSharedGradientField(groupID, groupIndex)
//   AggregateFromGradientField(localGradCenter) -> StructureTensor
//
// G4/G5/G6 (RAISR_SHARED_VARIANT >= 4):
//   groupshared float SharedGxx[GRADIENT_ELEMENTS]
//   groupshared float SharedGxy[GRADIENT_ELEMENTS]
//   groupshared float SharedGyy[GRADIENT_ELEMENTS]
//   ComputeSharedGradientProducts(groupID, groupIndex)
//   LoadSharedGradientProducts(gradLocal) -> float3(Gxx, Gxy, Gyy)
//   AggregateStructureTensorFromShared(localGradCenter) -> StructureTensor
//
// All functions are compiled only when RAISR_HAS_ADAPTIVE_FEATURES is true (non-adaptive models
// have a single hash and skip the entire feature-extraction pipeline).
//
// Coordinate systems used in this file:
//   "gradient tile" — GRADIENT_WIDTH x GRADIENT_HEIGHT grid with origin at top-left.
//     Thread (tx,ty) -> gradient tile position (tx + TENSOR_RADIUS, ty + TENSOR_RADIUS).
//   "tile-local"    — TILE_WIDTH x TILE_HEIGHT grid with HALO-pixel border (see RAISRSharedInput.hlsli).
#ifndef RAISR_SHARED_GRADIENT_HLSLI
#define RAISR_SHARED_GRADIENT_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRSharedInput.hlsli"

// ============================================================================================================
// G3: Shared gradient vector field (Gx, Gy separately)
// ============================================================================================================
#if RAISR_SHARED_VARIANT == 3 && RAISR_HAS_ADAPTIVE_FEATURES

groupshared float SharedGx[GRADIENT_ELEMENTS];
groupshared float SharedGy[GRADIENT_ELEMENTS];

// Cooperatively fill the gradient tile from SharedLuma.
// MUST be called after LoadSharedLumaTile + GroupMemoryBarrierWithGroupSync.
void ComputeSharedGradientField(uint2 groupID, uint groupIndex)
{
    int2 groupOrigin = int2(groupID) * int2(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y);

    for (uint i = groupIndex; i < (uint)GRADIENT_ELEMENTS; i += (uint)RAISR_GROUP_THREADS)
    {
        int gx = (int)(i % (uint)GRADIENT_WIDTH);
        int gy = (int)(i / (uint)GRADIENT_WIDTH);

        // Absolute coordinate of this gradient sample.
        int2 gradAbs = groupOrigin + int2(gx, gy) - int2(RAISR_TENSOR_RADIUS, RAISR_TENSOR_RADIUS);

        // Clamp to image bounds and compute tile-local luma coordinate.
        int2 clamped     = clamp(gradAbs, int2(0, 0), int2(InputSize) - 1);
        int2 effLumaLocal = clamped - groupOrigin + int2(RAISR_INPUT_HALO, RAISR_INPUT_HALO);

        float2 grad = SharedGradientAtLocal(effLumaLocal);
        SharedGx[i] = grad.x;
        SharedGy[i] = grad.y;
    }
}

// Aggregate the structure tensor at localGradCenter in gradient-tile coordinates.
// localGradCenter = groupThreadID.xy + (TENSOR_RADIUS, TENSOR_RADIUS).
StructureTensor AggregateFromGradientField(int2 localGradCenter)
{
    StructureTensor tensor;
    tensor.A = 0.0f;
    tensor.B = 0.0f;
    tensor.C = 0.0f;

    [unroll]
    for (int j = -RAISR_TENSOR_RADIUS; j <= RAISR_TENSOR_RADIUS; ++j)
    {
        [unroll]
        for (int i = -RAISR_TENSOR_RADIUS; i <= RAISR_TENSOR_RADIUS; ++i)
        {
            int2 pos = localGradCenter + int2(i, j);
            uint idx = (uint)(pos.y * GRADIENT_WIDTH + pos.x);
            float gxv = SharedGx[idx];
            float gyv = SharedGy[idx];

            int gaussIdx = (j + RAISR_TENSOR_RADIUS) * RAISR_TENSOR_WINDOW + (i + RAISR_TENSOR_RADIUS);
            float w = RAISR_GAUSS_WEIGHTS[gaussIdx];
            tensor.A += w * gxv * gxv;
            tensor.B += w * gxv * gyv;
            tensor.C += w * gyv * gyv;
        }
    }
    return tensor;
}

#endif  // G3

// ============================================================================================================
// G4 / G5 / G6: Shared gradient-product field (Gxx, Gxy, Gyy)
// ============================================================================================================
#if (RAISR_SHARED_VARIANT == 4 || RAISR_SHARED_VARIANT == 5 || RAISR_SHARED_VARIANT == 6) && RAISR_HAS_ADAPTIVE_FEATURES

groupshared float SharedGxx[GRADIENT_ELEMENTS];
groupshared float SharedGxy[GRADIENT_ELEMENTS];
groupshared float SharedGyy[GRADIENT_ELEMENTS];

// Cooperatively fill the gradient-product tile from SharedLuma.
// MUST be called after LoadSharedLumaTile (or LoadSharedColorTile) + GroupMemoryBarrierWithGroupSync.
void ComputeSharedGradientProducts(uint2 groupID, uint groupIndex)
{
    int2 groupOrigin = int2(groupID) * int2(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y);

    for (uint i = groupIndex; i < (uint)GRADIENT_ELEMENTS; i += (uint)RAISR_GROUP_THREADS)
    {
        int gx = (int)(i % (uint)GRADIENT_WIDTH);
        int gy = (int)(i / (uint)GRADIENT_WIDTH);

        // Absolute coordinate of this gradient sample.
        int2 gradAbs = groupOrigin + int2(gx, gy) - int2(RAISR_TENSOR_RADIUS, RAISR_TENSOR_RADIUS);

        // Map to SharedLuma tile-local space via clamp-to-edge.
        // The luma tile covers [groupOrigin - HALO, groupOrigin + GROUP_SIZE + HALO).
        // Clamp gradAbs to image bounds first, then offset into tile-local coordinates.
        int2 clamped      = clamp(gradAbs, int2(0, 0), int2(InputSize) - 1);
        int2 effLumaLocal = clamped - groupOrigin + int2(RAISR_INPUT_HALO, RAISR_INPUT_HALO);

        float2 grad = SharedGradientAtLocal(effLumaLocal);
        SharedGxx[i] = grad.x * grad.x;
        SharedGxy[i] = grad.x * grad.y;
        SharedGyy[i] = grad.y * grad.y;
    }
}

// Load pre-computed gradient products at gradient-tile-local coordinate gradLocal.
float3 LoadSharedGradientProducts(int2 gradLocal)
{
    uint idx = (uint)(gradLocal.y * GRADIENT_WIDTH + gradLocal.x);
    return float3(SharedGxx[idx], SharedGxy[idx], SharedGyy[idx]);
}

// Aggregate the structure tensor at localGradCenter using the shared gradient-product tile.
// localGradCenter = groupThreadID.xy + (TENSOR_RADIUS, TENSOR_RADIUS).
// Used by G4 and G6; G5 uses the separable path in RAISRSharedTensor.hlsli.
StructureTensor AggregateStructureTensorFromShared(int2 localGradCenter)
{
    StructureTensor tensor;
    tensor.A = 0.0f;
    tensor.B = 0.0f;
    tensor.C = 0.0f;

    [unroll]
    for (int j = -RAISR_TENSOR_RADIUS; j <= RAISR_TENSOR_RADIUS; ++j)
    {
        [unroll]
        for (int i = -RAISR_TENSOR_RADIUS; i <= RAISR_TENSOR_RADIUS; ++i)
        {
            int2 pos      = localGradCenter + int2(i, j);
            float3 prods  = LoadSharedGradientProducts(pos);
            int gaussIdx  = (j + RAISR_TENSOR_RADIUS) * RAISR_TENSOR_WINDOW + (i + RAISR_TENSOR_RADIUS);
            float w       = RAISR_GAUSS_WEIGHTS[gaussIdx];
            tensor.A += w * prods.x;
            tensor.B += w * prods.y;
            tensor.C += w * prods.z;
        }
    }
    return tensor;
}

#endif  // G4 / G5 / G6

#endif  // RAISR_SHARED_GRADIENT_HLSLI
