// RAISRProbe.hlsl - direct feature probes (Stage C/D): feed known tensors or known feature values straight into the
// eigen-analysis / quantisation code that RAISR.hlsl uses, without constructing an image.
//   CSProbeTensor : in = (A, B, C)                      out floats = (l1, l2, orientation, strength, coherence), uints = bins + hash
//   CSProbeFeature: in = (orientation, strength, coherence)  out uints = bins + hash   (threshold equality, all hash combos)
#define RAISR_PROBE 1
#include "RAISRConfig.hlsli"
#include "RAISRHash.hlsli"

cbuffer ProbeParameters : register(b0)
{
    uint ProbeCount;
    uint3 ProbePad;
};

StructuredBuffer<float3> ProbeInput : register(t0);
RWStructuredBuffer<float> ProbeFloatOut : register(u0);   // 8 floats per probe
RWStructuredBuffer<uint> ProbeUintOut : register(u1);     // 4 uints per probe

[numthreads(64, 1, 1)]
void CSProbeTensor(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= ProbeCount) return;
    float3 abc = ProbeInput[id.x];
    StructureTensor t; t.A = abc.x; t.B = abc.y; t.C = abc.z;
    FeatureValues f = ComputeFeatures(t);
    FeatureBins b = QuantizeFeatureBins(f);
    uint o = id.x * 8;
    ProbeFloatOut[o + 0] = f.lambda1;
    ProbeFloatOut[o + 1] = f.lambda2;
    ProbeFloatOut[o + 2] = f.orientation;
    ProbeFloatOut[o + 3] = f.strength;
    ProbeFloatOut[o + 4] = f.coherence;
    ProbeFloatOut[o + 5] = 0; ProbeFloatOut[o + 6] = 0; ProbeFloatOut[o + 7] = 0;
    uint u = id.x * 4;
    ProbeUintOut[u + 0] = b.angle;
    ProbeUintOut[u + 1] = b.strength;
    ProbeUintOut[u + 2] = b.coherence;
    ProbeUintOut[u + 3] = ComputeHash(b);
}

[numthreads(64, 1, 1)]
void CSProbeFeature(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= ProbeCount) return;
    float3 v = ProbeInput[id.x];
    FeatureValues f;
    f.lambda1 = 0; f.lambda2 = 0;
    f.orientation = v.x; f.strength = v.y; f.coherence = v.z;
    FeatureBins b = QuantizeFeatureBins(f);
    uint u = id.x * 4;
    ProbeUintOut[u + 0] = b.angle;
    ProbeUintOut[u + 1] = b.strength;
    ProbeUintOut[u + 2] = b.coherence;
    ProbeUintOut[u + 3] = ComputeHash(b);
}
