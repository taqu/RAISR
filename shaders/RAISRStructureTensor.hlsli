// RAISRStructureTensor.hlsli - Gaussian-weighted structure tensor (weights generated from the model: sum = 1).
//   A = sum w Gx^2, B = sum w Gx Gy, C = sum w Gy^2, accumulated in the same order as reference/scalar.py (j outer, i inner).
#ifndef RAISR_STRUCTURE_TENSOR_HLSLI
#define RAISR_STRUCTURE_TENSOR_HLSLI

#include "RAISRGradient.hlsli"

StructureTensor ComputeStructureTensorFromPatch(LumaPatch patch, int2 coordinate)
{
    StructureTensor tensor;
    tensor.A = 0.0f;
    tensor.B = 0.0f;
    tensor.C = 0.0f;

    int2 size = int2(InputSize);

    [unroll]
    for (int j = -RAISR_TENSOR_RADIUS; j <= RAISR_TENSOR_RADIUS; ++j)
    {
        bool clampY = (coordinate.y + j) < 0 || (coordinate.y + j) >= size.y;
        [unroll]
        for (int i = -RAISR_TENSOR_RADIUS; i <= RAISR_TENSOR_RADIUS; ++i)
        {
            bool clampX = (coordinate.x + i) < 0 || (coordinate.x + i) >= size.x;
            float2 g = ReferenceGradientFromPatch(patch, i, j, clampX, clampY);
            float w = RAISR_GAUSS_WEIGHTS[(j + RAISR_TENSOR_RADIUS) * RAISR_TENSOR_WINDOW + (i + RAISR_TENSOR_RADIUS)];
            tensor.A += w * g.x * g.x;
            tensor.B += w * g.x * g.y;
            tensor.C += w * g.y * g.y;
        }
    }
    return tensor;
}

#endif
