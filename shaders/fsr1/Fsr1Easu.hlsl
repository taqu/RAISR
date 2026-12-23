// Fsr1Easu.hlsl — AMD FidelityFX FSR1 Edge Adaptive Spatial Upsampling (EASU).
// Uses the official ffx_a.h / ffx_fsr1.h headers fetched at configure time.
//
// Root signature (Fsr1Session):
//   b0  = cbuffer CbEasu { AU4 Const0, Const1, Const2, Const3 }  (64 bytes)
//   t0  = Texture2D<float4> InputTexture
//   s0  = SamplerState LinearSampler (static, LinearClamp)
//   u0  = RWTexture2D<float4> OutputTexture
//
// Dispatch: (ceil(dstW/8), ceil(dstH/8), 1) groups of [numthreads(64,1,1)].

#define A_GPU  1
#define A_HLSL 1
#include "ffx_a.h"

Texture2D<AF4>   InputTexture  : register(t0);
SamplerState     LinearSampler : register(s0);
RWTexture2D<AF4> OutputTexture : register(u0);

cbuffer CbEasu : register(b0)
{
    AU4 Const0, Const1, Const2, Const3;
};

AF4 FsrEasuRF(AF2 p) { return InputTexture.GatherRed  (LinearSampler, p); }
AF4 FsrEasuGF(AF2 p) { return InputTexture.GatherGreen(LinearSampler, p); }
AF4 FsrEasuBF(AF2 p) { return InputTexture.GatherBlue (LinearSampler, p); }

#define FSR_EASU_F 1
#include "ffx_fsr1.h"

[numthreads(64, 1, 1)]
void CsEasu(uint3 lid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    AU2 gxy = ARmp8x8(lid.x) + AU2(gid.x << 3u, gid.y << 3u);
    AF3 color;
    FsrEasuF(color, gxy, Const0, Const1, Const2, Const3);
    OutputTexture[gxy] = AF4(color.rgb, 1.0f);
}
