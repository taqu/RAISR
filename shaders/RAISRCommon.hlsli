// RAISRCommon.hlsli - shared types, constants and resource bindings.
//
// Binding contract (root signature built by tests/gpu/D3D12Context.cpp; see docs/shader_integration.md):
//   b0  RAISRParameters (CBV)                      space0
//   t0  Texture2D<float4>   InputTexture           R32G32B32A32_FLOAT | R16G16B16A16_FLOAT | R8G8B8A8_UNORM, gamma-encoded RGB in [0,1], alpha ignored
//   t1  StructuredBuffer<float4> FilterWeights     1200 x 16 B for the preferred model: [hash][tap] -> float4(phase0..3)
//   u0  RWTexture2D<?>      OutputTexture          format determined by RAISR_OUTPUT_FMT (see below), 2W x 2H, alpha = 1
//   t2  Texture2D<uint> ReferenceHashTexture       fixed-hash modes only (R32_UINT, W x H)
//   u1  RWStructuredBuffer<float> DebugFloat       debug modes only
//   u2  RWStructuredBuffer<uint>  DebugUint        debug modes only
//
// RAISR_OUTPUT_FMT selects the output texture storage format; arithmetic always uses FP32.
//   0 (default) = R32G32B32A32_FLOAT   RWTexture2D<float4>
//   1           = R16G16B16A16_FLOAT   RWTexture2D<float16_t4>  (requires -enable-16bit-types; FP32->FP16 at store)
//   2           = R8G8B8A8_UNORM       RWTexture2D<unorm float4> (saturate+quantise at store)
//   3           = R10G10B10A2_UNORM    RWTexture2D<uint> (manual packing; alpha=3; requires typed UAV store device support)
#ifndef RAISR_COMMON_HLSLI
#define RAISR_COMMON_HLSLI

#include "RAISRConfig.hlsli"

static const float RAISR_PI = 3.14159265358979323846f;

#ifndef RAISR_PROBE   // the probe kernels declare their own bindings
cbuffer RAISRParameters : register(b0)
{
    uint2  InputSize;       // LR width, height
    uint2  OutputSize;      // HR width, height (= 2 * InputSize)
    float2 InvInputSize;    // 1 / InputSize (unused by the integer-load path)
    float2 Reserved;
};

Texture2D<float4>        InputTexture   : register(t0);

// ---- coefficient storage (Phase 7). Arithmetic is FP32 in every mode; only the storage / decode differs. -------------------
//   0 (default) FP32 StructuredBuffer<float4>, stride 16, t1                     (Phase 3..6 reference)
//   1           packed binary16 StructuredBuffer<uint2>, stride 8, t1            (portable f16tof32 decode, no 16-bit types required)
//   2           FP32 constant buffer cbuffer RAISRWeights : register(b1)         (hash*taps float4 rows, <= 4096 rows / 64 KiB)
//   3           embedded static const float4 table (single-hash models only)     (RAISREmbeddedWeights.hlsli, no weight resource)
// Every weight read goes through RAISRLoadWeights(hash, tap); element index = hash * RAISR_FILTER_TAPS + tap.
#ifndef RAISR_WEIGHT_STORAGE
#define RAISR_WEIGHT_STORAGE 0
#endif
#if RAISR_WEIGHT_STORAGE < 0 || RAISR_WEIGHT_STORAGE > 3
#error "RAISR_WEIGHT_STORAGE must be 0..3"
#endif

#if RAISR_WEIGHT_STORAGE == 0
StructuredBuffer<float4> FilterWeights : register(t1);
float4 RAISRLoadWeights(uint hash, uint tap)
{
    return FilterWeights[hash * RAISR_FILTER_TAPS + tap];
}
#elif RAISR_WEIGHT_STORAGE == 1
StructuredBuffer<uint2> PackedFilterWeights : register(t1);
float4 LoadFilterWeights(uint index)
{
    uint2 p = PackedFilterWeights[index];
    return float4(f16tof32(p.x & 0xFFFFu), f16tof32(p.x >> 16u), f16tof32(p.y & 0xFFFFu), f16tof32(p.y >> 16u));
}
float4 RAISRLoadWeights(uint hash, uint tap)
{
    return LoadFilterWeights(hash * RAISR_FILTER_TAPS + tap);
}
#elif RAISR_WEIGHT_STORAGE == 2
cbuffer RAISRWeights : register(b1)
{
    float4 CbvFilterWeights[RAISR_HASH_COUNT * RAISR_FILTER_TAPS];
};
float4 RAISRLoadWeights(uint hash, uint tap)
{
    return CbvFilterWeights[hash * RAISR_FILTER_TAPS + tap];
}
#else
#if RAISR_HASH_COUNT != 1
#error "RAISR_WEIGHT_STORAGE=3 (embedded) requires a single-hash model"
#endif
#include "RAISREmbeddedWeights.hlsli"
float4 RAISRLoadWeights(uint hash, uint tap)
{
    return RAISR_EMBEDDED_WEIGHTS[tap];
}
#endif

#ifndef RAISR_OUTPUT_FMT
#define RAISR_OUTPUT_FMT 0
#endif
#if RAISR_OUTPUT_FMT == 3
RWTexture2D<uint>          OutputTexture  : register(u0);
#elif RAISR_OUTPUT_FMT == 2
RWTexture2D<unorm float4>  OutputTexture  : register(u0);
#elif RAISR_OUTPUT_FMT == 1
RWTexture2D<float16_t4>    OutputTexture  : register(u0);
#else
RWTexture2D<float4>        OutputTexture  : register(u0);
#endif

#if RAISR_FIXED_HASH
Texture2D<uint>          ReferenceHashTexture : register(t2);
#endif
#if RAISR_DEBUG_OUT
RWStructuredBuffer<float> DebugFloat : register(u1);
RWStructuredBuffer<uint>  DebugUint  : register(u2);
#endif
#endif

// Symmetric 2x2 structure tensor J = [[A B],[B C]] (FP32).
struct StructureTensor
{
    float A;
    float B;
    float C;
};

// Orientation is in RADIANS in [0, pi) (the normalised representation is only used inside QuantizeAngle).
struct FeatureValues
{
    float lambda1;
    float lambda2;
    float orientation;
    float strength;
    float coherence;
};

struct FeatureBins
{
    uint angle;
    uint strength;
    uint coherence;
};

// Row-major (dy-major) luma neighbourhood of RAISR_PATCH_SIZE^2 samples centred on the LR pixel; index = (dy+R)*SIZE + dx+R.
// Each entry is luma(clamp(x+dx), clamp(y+dy)), i.e. the clamp-to-edge semantics of the CPU reference patch extractor.
struct LumaPatch
{
    float values[RAISR_PATCH_TAPS];
};

#endif
