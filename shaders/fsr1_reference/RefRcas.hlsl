// Independent FSR1 RCAS reference (see RefEasu.hlsl).
#define A_GPU 1
#define A_HLSL 1
#include "ffx_a.h"

cbuffer Constants : register(b0) { uint4 c0, c1, c2, c3; };
Texture2D<float4> Source : register(t0);
RWTexture2D<float4> Target : register(u0);

AF4 FsrRcasLoadF(ASU2 p) { return Source.Load(int3(p, 0)); }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}
#define FSR_RCAS_F 1
#include "ffx_fsr1.h"

[numthreads(8, 8, 1)]
void Main(uint3 id : SV_DispatchThreadID)
{
    AF1 r, g, b;
    FsrRcasF(r, g, b, id.xy, c0);
    Target[id.xy] = float4(r, g, b, 1.0);
}
