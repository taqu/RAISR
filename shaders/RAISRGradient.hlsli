// RAISRGradient.hlsli - centred-difference gradients reproducing the CPU double-clamp semantics.
//
// CPU reference (reference/scalar.py):
//   G(p)      = ( L(clamp(p + e)) - L(clamp(p - e)) ) / 2          gradients: luma coordinates clamped
//   J(x, y)   = sum_{i,j} w_ij * G(clamp(x + i, y + j))            tensor: GRADIENT-FIELD coordinates clamped
// The second clamp moves the gradient position itself (to the border pixel), so it is NOT the same as clamping the final luma
// coordinate. With the clamped luma patch P(dx,dy) = L(clamp(x+dx, y+dy)) and the effective field offset
//   d_i = (x + i is outside the image) ? 0 : i
// the gradient at field offset (i, j) is  ( P(d_i+1, d_j) - P(d_i-1, d_j) ) / 2  and  ( P(d_i, d_j+1) - P(d_i, d_j-1) ) / 2.
// d_i takes one of two compile-time values, so every patch index below is a compile-time constant (no dynamic local indexing).
#ifndef RAISR_GRADIENT_HLSLI
#define RAISR_GRADIENT_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRInput.hlsli"

float2 ComputeGradient(float left, float right, float top, float bottom)
{
    return float2((right - left) * 0.5f, (bottom - top) * 0.5f);
}

float2 PatchGradient(LumaPatch p, int dx, int dy)
{
    return ComputeGradient(p.values[RAISR_PATCH_INDEX(dx - 1, dy)], p.values[RAISR_PATCH_INDEX(dx + 1, dy)],
                           p.values[RAISR_PATCH_INDEX(dx, dy - 1)], p.values[RAISR_PATCH_INDEX(dx, dy + 1)]);
}

// Gradient at field offset (i, j) from the pixel; clampX / clampY say that x+i / y+j fell outside the image.
// i and j MUST be compile-time constants (call from unrolled loops).
float2 ReferenceGradientFromPatch(LumaPatch p, int i, int j, bool clampX, bool clampY)
{
    float2 inside = PatchGradient(p, i, j);
    float2 gx0 = PatchGradient(p, 0, j);      // x clamped to the border pixel
    float2 gy0 = PatchGradient(p, i, 0);      // y clamped
    float2 gxy = PatchGradient(p, 0, 0);      // both clamped
    return clampY ? (clampX ? gxy : gy0) : (clampX ? gx0 : inside);
}

#endif
