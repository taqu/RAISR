// Baseline.hlsl - nearest / bilinear / bicubic / lanczos2 2x upscalers, one LR pixel per thread (2x2 HR outputs) (manual interpolation, no sampler).
//
// Conventions (identical to src/raisr/interpolation.py, the CPU reference):
//   src = (dst + 0.5) / 2 - 0.5     (pixel centres, half-pixel convention)
//   taps outside the image are clamped to the edge
//   bilinear: 2 taps/axis; bicubic: Keys kernel a = -0.5 (Catmull-Rom), 4 taps/axis, weights sum to 1 (no renormalisation needed)
//   nearest : src = floor(dst / 2) (each LR pixel replicated into its 2x2 block; the sample at dst centre falls inside that LR pixel)
//   lanczos2: sinc(x)*sinc(x/2) kernel, 4 taps/axis, weights renormalised (matches tools/evaluation/baselines/fsr1.py::lanczos2)
// Interpolation is done on gamma-encoded RGB (like the CPU reference); the result is clipped to [0,1], alpha = 1.
//
// Same bindings as the RAISR shader so the existing root signature is reused: b0 RAISRParameters, t0 input, u0 output.
// BASELINE_METHOD: 0 nearest, 1 bilinear, 2 bicubic, 3 lanczos2.
#ifndef BASELINE_METHOD
#error "BASELINE_METHOD must be defined (0 nearest, 1 bilinear, 2 bicubic, 3 lanczos2)"
#endif

cbuffer RAISRParameters : register(b0)
{
    uint2  InputSize;
    uint2  OutputSize;
    float2 InvInputSize;
    float2 Reserved;
};
Texture2D<float4>   InputTexture  : register(t0);
#ifndef RAISR_OUTPUT_FMT
#define RAISR_OUTPUT_FMT 0
#endif
#if RAISR_OUTPUT_FMT == 2
RWTexture2D<unorm float4>  OutputTexture : register(u0);
#elif RAISR_OUTPUT_FMT == 1
RWTexture2D<float16_t4>    OutputTexture : register(u0);
#else
RWTexture2D<float4>        OutputTexture : register(u0);
#endif

float3 LoadClamped(int2 p)
{
    p = clamp(p, int2(0, 0), int2(InputSize) - 1);
    return InputTexture.Load(int3(p, 0)).rgb;
}

#if BASELINE_METHOD == 2
static const float KEYS_A = -0.5f;
float Cubic(float t)
{
    t = abs(t);
    float t2 = t * t, t3 = t2 * t;
    if (t <= 1.0f) return (KEYS_A + 2.0f) * t3 - (KEYS_A + 3.0f) * t2 + 1.0f;
    if (t < 2.0f)  return KEYS_A * t3 - 5.0f * KEYS_A * t2 + 8.0f * KEYS_A * t - 4.0f * KEYS_A;
    return 0.0f;
}
#endif

#if BASELINE_METHOD == 3
// Lanczos-2: L(x) = sinc(x)*sinc(x/2), |x|<2; weights renormalised (matches CPU reference in fsr1.py)
static const float PI = 3.14159265358979323846f;
float Lanczos2(float t)
{
    t = abs(t);
    if (t < 1e-6f) return 1.0f;
    if (t >= 2.0f)  return 0.0f;
    float pt  = PI * t;
    float pt2 = pt * 0.5f;
    return (sin(pt) / pt) * (sin(pt2) / pt2);
}
#endif

// One thread per LR pixel (same thread mapping and dispatch grid as the RAISR shader): it writes the 2x2 HR block of that pixel.
float3 Interpolate(uint2 hr)
{
#if BASELINE_METHOD == 0
    return LoadClamped(int2(hr >> 1));
#else
    float2 src = (float2(hr) + 0.5f) * 0.5f - 0.5f;        // scale is exactly 2
    float2 fl  = floor(src);
    float2 f   = src - fl;
    int2   i0  = int2(fl);
  #if BASELINE_METHOD == 1
    float3 a = lerp(LoadClamped(i0),               LoadClamped(i0 + int2(1, 0)), f.x);
    float3 b = lerp(LoadClamped(i0 + int2(0, 1)),  LoadClamped(i0 + int2(1, 1)), f.x);
    return lerp(a, b, f.y);
  #elif BASELINE_METHOD == 2
    float wx[4] = { Cubic(f.x + 1.0f), Cubic(f.x), Cubic(1.0f - f.x), Cubic(2.0f - f.x) };
    float wy[4] = { Cubic(f.y + 1.0f), Cubic(f.y), Cubic(1.0f - f.y), Cubic(2.0f - f.y) };
    float3 rgb = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        float3 row = 0;
        [unroll] for (int i = 0; i < 4; ++i) row += wx[i] * LoadClamped(i0 + int2(i - 1, j - 1));
        rgb += wy[j] * row;
    }
    return rgb;
  #else  // BASELINE_METHOD == 3: Lanczos-2
    float wx[4] = { Lanczos2(f.x + 1.0f), Lanczos2(f.x), Lanczos2(1.0f - f.x), Lanczos2(2.0f - f.x) };
    float wy[4] = { Lanczos2(f.y + 1.0f), Lanczos2(f.y), Lanczos2(1.0f - f.y), Lanczos2(2.0f - f.y) };
    float sumX = wx[0] + wx[1] + wx[2] + wx[3];
    float sumY = wy[0] + wy[1] + wy[2] + wy[3];
    float invSX = (sumX > 1e-8f) ? (1.0f / sumX) : 1.0f;
    float invSY = (sumY > 1e-8f) ? (1.0f / sumY) : 1.0f;
    float3 rgb = 0;
    [unroll] for (int j = 0; j < 4; ++j)
    {
        float3 row = 0;
        [unroll] for (int i = 0; i < 4; ++i) row += wx[i] * LoadClamped(i0 + int2(i - 1, j - 1));
        rgb += wy[j] * invSY * row * invSX;
    }
    return saturate(rgb);
  #endif
#endif
}

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= InputSize.x || id.y >= InputSize.y) return;
    [unroll] for (uint p = 0; p < 4; ++p)
    {
        uint2 hr = id.xy * 2 + uint2(p & 1, p >> 1);
        OutputTexture[hr] = float4(saturate(Interpolate(hr)), 1.0f);
    }
}
