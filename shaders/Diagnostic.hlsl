// Diagnostic.hlsl — minimal bandwidth diagnostic compute shaders for Phase 4.5.
// Same root-signature and dispatch mapping as the main RAISR shader so comparisons are fair.
// DIAGNOSTIC_METHOD: 0 = WriteOnly, 1 = ReadAndReplicate.
//
// WriteOnly: write a deterministic non-zero value to every output pixel without reading the input.
//   Measures output-write bandwidth overhead in isolation.
//   The written value depends only on the output coordinate so the driver cannot prove it is dead.
//
// ReadAndReplicate: load one LR input pixel (single texel load), write four corresponding HR pixels.
//   Measures the minimum combined input-read + output-write cost (one read per four writes).
//   Equivalent to nearest-neighbour without the floor() — the LR pixel is at hr >> 1.
//
// Both variants use the same one-thread-per-LR-pixel mapping and dispatch grid as the RAISR shader.
// Use the same input and output textures so pipeline and resource bindings are identical.
//
// Limitation: the compiler MUST NOT eliminate the output writes. The written values depend on the
// thread ID or input data to prevent dead-code elimination; the linker cannot prove the caller never
// reads the result. Validate the output (non-zero content) after each diagnostic dispatch.
#ifndef DIAGNOSTIC_METHOD
#error "DIAGNOSTIC_METHOD must be defined (0 WriteOnly, 1 ReadAndReplicate)"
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

[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= InputSize.x || id.y >= InputSize.y) return;

#if DIAGNOSTIC_METHOD == 0
    // WriteOnly: write a deterministic value based on output coordinates. No input read.
    // Value = normalised coordinates so the content is non-trivial and verifiable.
    float4 val;
    [unroll]
    for (uint p = 0; p < 4; ++p)
    {
        uint2 hr = id.xy * 2u + uint2(p & 1u, p >> 1u);
        val = float4(float(hr.x) * InvInputSize.x * 0.5f,
                     float(hr.y) * InvInputSize.y * 0.5f,
                     0.5f, 1.0f);
        OutputTexture[hr] = val;
    }
#else
    // ReadAndReplicate: one input load, four output writes (nearest-neighbour replication).
    float4 src = InputTexture.Load(int3(int2(id.xy), 0));
    float4 out_val = float4(src.rgb, 1.0f);
    [unroll]
    for (uint p = 0; p < 4; ++p)
        OutputTexture[id.xy * 2u + uint2(p & 1u, p >> 1u)] = out_val;
#endif
}
