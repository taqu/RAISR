// Phase7Decode.hlsl - binary16 -> FP32 decode probe for the packed coefficient representation.
//
// Reads StructuredBuffer<uint2> (stride 8) and writes the raw FP32 bit pattern of each decoded half to u1 (4 uints per element), so the
// host can compare bit-exactly (no float canonicalisation on the readback path).  The decode expression is IDENTICAL to
// RAISRCommon.hlsli (RAISR_WEIGHT_STORAGE == 1); this kernel exists so that every binary16 pattern, including subnormals, infinity and
// NaN, can be exercised on the device without a model.
cbuffer DecodeParameters : register(b0)
{
    uint ElementCount;
    uint3 DecodePad;
};

StructuredBuffer<uint2> PackedFilterWeights : register(t1);   // t1 to mirror the production binding; t0 is unused
RWStructuredBuffer<uint> DecodedBits : register(u1);

[numthreads(64, 1, 1)]
void CSDecode(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= ElementCount) return;
    uint2 p = PackedFilterWeights[id.x];
    float4 w = float4(f16tof32(p.x & 0xFFFFu), f16tof32(p.x >> 16u), f16tof32(p.y & 0xFFFFu), f16tof32(p.y >> 16u));
    uint o = id.x * 4;
    DecodedBits[o + 0] = asuint(w.x);
    DecodedBits[o + 1] = asuint(w.y);
    DecodedBits[o + 2] = asuint(w.z);
    DecodedBits[o + 3] = asuint(w.w);
}
