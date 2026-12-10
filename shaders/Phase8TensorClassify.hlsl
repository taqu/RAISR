// Phase8TensorClassify.hlsl - tensor-only hash diagnostic (docs/work/phase8.md section 53).  Same bindings as RAISRProbe.hlsl so the
// existing harness probe (RunProbe) drives it:  in (A, B, C) -> uints (angle, strength, coherence, hash), floats (flat, iso, 0...).
// Compile once per variant:  -D RAISR_HASH_VARIANT=n.  Isolates hash classification from texture sampling, gradients, tensor
// aggregation, coefficient access and reconstruction; its timings are NOT reconstruction timings.
#define RAISR_PROBE 1
#include "RAISRConfig.hlsli"
#include "RAISRHash.hlsli"
#include "RAISRHashDegeneracy.hlsli"

cbuffer ProbeParameters : register(b0)
{
    uint ProbeCount;
    uint3 ProbePad;
};

StructuredBuffer<float3> ProbeInput : register(t0);
RWStructuredBuffer<float> ProbeFloatOut : register(u0);   // 8 floats per probe
RWStructuredBuffer<uint> ProbeUintOut : register(u1);     // 4 uints per probe

[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= ProbeCount) return;
    float3 abc = ProbeInput[id.x];
    StructureTensor t; t.A = abc.x; t.B = abc.y; t.C = abc.z;
    FeatureBins b = ComputeBinsFromTensor(t);
    TensorPre p = PrepareTensor(t);                          // diagnostic flags only (degeneracy audit); dead code in production shaders
    uint u = id.x * 4;
    ProbeUintOut[u + 0] = b.angle;
    ProbeUintOut[u + 1] = b.strength;
    ProbeUintOut[u + 2] = b.coherence;
    ProbeUintOut[u + 3] = ComputeHash(b);
    uint o = id.x * 8;
    ProbeFloatOut[o + 0] = p.flat ? 1.0f : 0.0f;
    ProbeFloatOut[o + 1] = p.iso ? 1.0f : 0.0f;
    ProbeFloatOut[o + 2] = 0; ProbeFloatOut[o + 3] = 0; ProbeFloatOut[o + 4] = 0;
    ProbeFloatOut[o + 5] = 0; ProbeFloatOut[o + 6] = 0; ProbeFloatOut[o + 7] = 0;
}
