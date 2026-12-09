// RAISRSharedTensor.hlsli - Separable structure tensor aggregation for the G5 variant.
//
// Active only when RAISR_SHARED_VARIANT == 5 && RAISR_HAS_ADAPTIVE_FEATURES.
//
// The 2D Gaussian-weighted structure tensor sum can be decomposed into two 1D passes because
// the Gaussian weight kernel is separable: w(i,j) = k(i) * k(j).
//
//   Step 1 (horizontal): For each row of gradient tiles, accumulate the x-direction weighted sum.
//     H[hx, hy] = sum_{dx=-R}^{R} k(dx) * Products(hx + dx, hy)
//     where Products = (Gxx, Gxy, Gyy) from SharedGxx/Gxy/Gyy.
//     Output tile size: GROUP_X x GRADIENT_HEIGHT  (= 8 x 10 for default model)
//
//   Step 2 (vertical): For each active thread (tx, ty), read the intermediate tile and
//     accumulate the y-direction weighted sum.
//     Result(tx, ty) = sum_{dy=-R}^{R} k(dy) * H[tx, ty + TENSOR_RADIUS + dy]
//
// Coordinate systems:
//   "gradient tile"  — GRADIENT_WIDTH x GRADIENT_HEIGHT grid (see RAISRSharedGradient.hlsli)
//   "horizontal tile"— GROUP_X x GRADIENT_HEIGHT grid; index = hy * GROUP_X + hx
//                      hx in [0, GROUP_X), hy in [0, GRADIENT_HEIGHT)
#ifndef RAISR_SHARED_TENSOR_HLSLI
#define RAISR_SHARED_TENSOR_HLSLI

#include "RAISRSharedConfig.hlsli"
#include "RAISRSharedGradient.hlsli"

#if RAISR_SHARED_VARIANT == 5 && RAISR_HAS_ADAPTIVE_FEATURES

// Horizontal intermediate tile: float3 per element (Gxx_h, Gxy_h, Gyy_h accumulated along x).
// Size = GROUP_X * GRADIENT_HEIGHT = GROUP_X * (GROUP_Y + 2 * TENSOR_RADIUS).
#define HW_ELEMENTS (RAISR_GROUP_SIZE_X * GRADIENT_HEIGHT)
groupshared float3 SharedHorizTensor[HW_ELEMENTS];

// Cooperatively compute the horizontal aggregation pass.
// MUST be called after ComputeSharedGradientProducts + GroupMemoryBarrierWithGroupSync.
// Output is stored in SharedHorizTensor[hy * GROUP_X + hx].
void ComputeSharedHorizontalTensor(uint groupIndex)
{
    for (uint i = groupIndex; i < (uint)HW_ELEMENTS; i += (uint)RAISR_GROUP_THREADS)
    {
        int hx = (int)(i % (uint)RAISR_GROUP_SIZE_X);  // column in [0, GROUP_X)
        int hy = (int)(i / (uint)RAISR_GROUP_SIZE_X);  // row in [0, GRADIENT_HEIGHT)

        // This horizontal element maps to gradient tile column (hx + TENSOR_RADIUS) at row hy.
        // The horizontal accumulation window is centered at that gradient tile column.
        int2 gradCenter = int2(hx + RAISR_TENSOR_RADIUS, hy);

        float3 sum = 0.0f;
        [unroll]
        for (int dx = -RAISR_TENSOR_RADIUS; dx <= RAISR_TENSOR_RADIUS; ++dx)
        {
            float kx     = RAISR_GAUSS_1D[dx + RAISR_TENSOR_RADIUS];
            float3 prods = LoadSharedGradientProducts(gradCenter + int2(dx, 0));
            sum += kx * prods;
        }
        SharedHorizTensor[i] = sum;
    }
}

// Per-thread vertical aggregation pass to produce the final structure tensor.
// groupThreadID = (tx, ty) in [0, GROUP_X) x [0, GROUP_Y).
// The thread's row in the horizontal tile is (ty + TENSOR_RADIUS).
StructureTensor AggregateVerticalTensor(int2 groupThreadID)
{
    int tx = groupThreadID.x;
    int ty = groupThreadID.y;

    // Vertical center in the horizontal tile (row dimension = GRADIENT_HEIGHT = GROUP_Y + 2*TENSOR_RADIUS).
    int hyCentre = ty + RAISR_TENSOR_RADIUS;

    float3 sum = 0.0f;
    [unroll]
    for (int dy = -RAISR_TENSOR_RADIUS; dy <= RAISR_TENSOR_RADIUS; ++dy)
    {
        float ky   = RAISR_GAUSS_1D[dy + RAISR_TENSOR_RADIUS];
        float3 val = SharedHorizTensor[(hyCentre + dy) * RAISR_GROUP_SIZE_X + tx];
        sum += ky * val;
    }

    StructureTensor tensor;
    tensor.A = sum.x;
    tensor.B = sum.y;
    tensor.C = sum.z;
    return tensor;
}

#endif  // RAISR_SHARED_VARIANT == 5 && RAISR_HAS_ADAPTIVE_FEATURES

#endif  // RAISR_SHARED_TENSOR_HLSLI
