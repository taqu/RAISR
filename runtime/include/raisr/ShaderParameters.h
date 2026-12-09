// C++ mirror of the HLSL constant buffers. Explicit fixed-width types only (no bool); offsets are static_asserted.
#pragma once
#include <cstddef>
#include <cstdint>

namespace raisr {

// cbuffer RAISRParameters : register(b0) in shaders/RAISRCommon.hlsli (logical size 32 B; the CBV allocation is 256 B aligned).
struct alignas(16) RAISRParameters
{
    uint32_t inputWidth;
    uint32_t inputHeight;
    uint32_t outputWidth;
    uint32_t outputHeight;
    float invInputWidth;
    float invInputHeight;
    float reserved[2];
};
static_assert(sizeof(RAISRParameters) == 32, "RAISRParameters must match the HLSL cbuffer");
static_assert(offsetof(RAISRParameters, inputWidth) == 0 && offsetof(RAISRParameters, outputWidth) == 8 &&
              offsetof(RAISRParameters, invInputWidth) == 16 && offsetof(RAISRParameters, reserved) == 24, "cbuffer offsets");

// cbuffer ProbeParameters : register(b0) in shaders/RAISRProbe.hlsl
struct alignas(16) ProbeParameters
{
    uint32_t count;
    uint32_t pad[3];
};
static_assert(sizeof(ProbeParameters) == 16, "ProbeParameters must match the HLSL cbuffer");

// Debug record layouts (RAISRConfig.hlsli)
inline constexpr uint32_t kDebugFloatStride = 32;
inline constexpr uint32_t kDebugUintStride = 4;
enum DebugField : uint32_t
{
    kDbgLuma = 0, kDbgGx = 1, kDbgGy = 2, kDbgA = 3, kDbgB = 4, kDbgC = 5, kDbgLambda1 = 6, kDbgLambda2 = 7,
    kDbgOrientation = 8, kDbgStrength = 9, kDbgCoherence = 10, kDbgPhase0 = 11, kDbgRgb0 = 16
};

}  // namespace raisr
