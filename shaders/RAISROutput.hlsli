// RAISROutput.hlsli - phase-specific bilinear chroma, RGB reconstruction and the 2x2 HR block store.
//
// HR pixel of LR (x, y), phase p: (2x + (p & 1), 2y + (p >> 1)); its LR sample position is (x + (px?+0.25:-0.25), y + (py?+0.25:-0.25)).
// Bilinear chroma (clamp-to-edge) along one axis: phase bit 0 -> 0.25 * c[-1] + 0.75 * c[0];  bit 1 -> 0.75 * c[0] + 0.25 * c[+1]
// (identical to reference/polyphase_scalar.py::phase_bilinear_scalar: fraction 0.75 / 0.25 -> weights (1-f, f)).
// Alpha policy: output alpha = 1 (opaque inputs); input alpha is ignored.
// Output policy: raw luma is NOT clipped; the reconstructed RGB is clipped to [0,1] (CPU: np.clip(ycbcr_to_rgb(...), 0, 1)).
#ifndef RAISR_OUTPUT_HLSLI
#define RAISR_OUTPUT_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"
#include "RAISRInput.hlsli"

// 3x3 LR chroma neighbourhood: index (dy+1)*3 + dx+1
struct ChromaPatch
{
    float2 cbcr[9];
};

ChromaPatch LoadChromaPatch(int2 center)
{
    ChromaPatch p;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float3 rgb = LoadInputColor(center + int2(dx, dy)).rgb;
            p.cbcr[(dy + 1) * 3 + dx + 1] = ComputeChroma(rgb, ComputeLuma(rgb));
        }
    }
    return p;
}

float2 BilinearChroma(ChromaPatch p, uint phase)
{
    uint px = phase & 1u;
    uint py = phase >> 1;
    // along x: pair (x0, x1) and weight of x1
    int x0 = px ? 0 : -1;
    int y0 = py ? 0 : -1;
    float fx = px ? 0.25f : 0.75f;
    float fy = py ? 0.25f : 0.75f;

    float2 c00 = p.cbcr[(y0 + 1) * 3 + (x0 + 1)];
    float2 c10 = p.cbcr[(y0 + 1) * 3 + (x0 + 2)];
    float2 c01 = p.cbcr[(y0 + 2) * 3 + (x0 + 1)];
    float2 c11 = p.cbcr[(y0 + 2) * 3 + (x0 + 2)];
    float2 top = (1.0f - fx) * c00 + fx * c10;
    float2 bot = (1.0f - fx) * c01 + fx * c11;
    return (1.0f - fy) * top + fy * bot;
}

// Unclipped reconstruction (diagnostics read this); the stored value is saturate()d.
float3 ReconstructPhaseColorRaw(ChromaPatch chroma, uint phase, float luma)
{
    float2 cc = BilinearChroma(chroma, phase);
    return YCbCrToRGB(luma, cc.x, cc.y);
}

// Format-specific write; R10G10B10A2 packs manually (alpha=3, opaque).
void WriteOutputPixel(uint2 pos, float3 rawRgb)
{
#if RAISR_OUTPUT_FMT == 3
    float3 c = saturate(rawRgb);
    uint r = uint(c.r * 1023.0f + 0.5f) & 0x3FFu;
    uint g = uint(c.g * 1023.0f + 0.5f) & 0x3FFu;
    uint b = uint(c.b * 1023.0f + 0.5f) & 0x3FFu;
    OutputTexture[pos] = r | (g << 10u) | (b << 20u) | (3u << 30u);
#else
    OutputTexture[pos] = float4(saturate(rawRgb), 1.0f);
#endif
}

void StoreOutputBlock(uint2 coordinate, float4 luma, out float3 rawRgb[4])
{
    ChromaPatch chroma = LoadChromaPatch(int2(coordinate));
    uint2 baseHR = coordinate * 2u;
    float lumaPhase[4] = { luma.x, luma.y, luma.z, luma.w };

    [unroll]
    for (uint p = 0; p < 4; ++p)
    {
        float3 raw = ReconstructPhaseColorRaw(chroma, p, lumaPhase[p]);
        rawRgb[p] = raw;
        WriteOutputPixel(baseHR + uint2(p & 1u, p >> 1), raw);
    }
}

#endif
