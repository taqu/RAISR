// Fsr1Rcas.hlsl — AMD FidelityFX FSR1 Robust Contrast Adaptive Sharpening (RCAS).
// Uses the official ffx_a.h / ffx_fsr1.h headers fetched at configure time.
//
// Root signature (Fsr1Session):
//   b0  = cbuffer CbRcas { AU4 Const0 }  (16 bytes used)
//   t0  = Texture2D<float4> InputTexture  (integer load — no sampler needed)
//   u0  = RWTexture2D<float4> OutputTexture
//
// Dispatch: (ceil(dstW/8), ceil(dstH/8), 1) groups of [numthreads(64,1,1)].

#define A_GPU  1
#define A_HLSL 1
#include "ffx_a.h"

Texture2D<AF4>   InputTexture  : register(t0);
RWTexture2D<AF4> OutputTexture : register(u0);

cbuffer CbRcas : register(b0)
{
    AU4 Const0;
};

AF4  FsrRcasLoadF(ASU2 p) { return InputTexture.Load(int3(p, 0)); }
void FsrRcasInputF(inout AF1 r, inout AF1 g, inout AF1 b) {}

#define FSR_RCAS_F 1
#include "ffx_fsr1.h"

[numthreads(64, 1, 1)]
void CsRcas(uint3 lid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    AU2 gxy = ARmp8x8(lid.x) + AU2(gid.x << 3u, gid.y << 3u);
    AF4 color;
    FsrRcasF(color.r, color.g, color.b, gxy, Const0);
    color.a = 1.0f;
    OutputTexture[gxy] = color;
}
