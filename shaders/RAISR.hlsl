// RAISR.hlsl - V3 reference compute shader (Phase 3). One thread per LR pixel, one shared feature hash, four phase outputs.
// Entry point CSMain, Shader Model 6.2, FP32 arithmetic and accumulation, single dispatch, no HR intermediate.
//
//   dxc -T cs_6_2 -E CSMain -O3 -I shaders -I shaders/generated [-D RAISR_MODE=1|2|3] shaders/RAISR.hlsl
//   Phase 9 artifact suppression: add -D RAISR_ARTIFACT_SUPPRESSION_MODE=N (0=off, 1=P1, 2=P2, 3=P3, 4=P4, 5=P5)
#include "RAISRConfig.hlsli"
#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"
#include "RAISRInput.hlsli"
#include "RAISRGradient.hlsli"
#include "RAISRStructureTensor.hlsli"
#include "RAISRHash.hlsli"
// For sparse Phase 5 kernels (RAISR_SPARSE=1), use the explicit-offset filter path.
// For the dense reference (RAISR_SPARSE=0), use the original nested-loop filter.
#if RAISR_SPARSE
#include "RAISRSparseFilter.hlsli"
// Alias: the main shader calls ApplyPolyphaseFilter(); sparse version exposes ApplySparseFilter().
#define ApplyPolyphaseFilter ApplySparseFilter
#else
#include "RAISRFilter.hlsli"
#endif
#include "RAISRArtifactSuppression.hlsli"
#include "RAISROutput.hlsli"
#include "RAISRDebug.hlsli"

[numthreads(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y, 1)]
void CSMain(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint2 coordinate = dispatchThreadID.xy;
    if (any(coordinate >= InputSize))
    {
        return;     // partial thread groups; no group-wide barrier exists in this baseline
    }
    int2 pixel = int2(coordinate);

    LumaPatch patch = LoadLumaPatch(pixel);

// Non-adaptive models (one hash) need no feature extraction: the hash is the constant 0 (Phase 8 audit: previously the full
// gradient/tensor/atan2 chain was still emitted because min(x, 0) on a dx.op intrinsic is not folded).
#if (!RAISR_FIXED_HASH && RAISR_HASH_COUNT > 1) || RAISR_DEBUG_OUT
    StructureTensor tensor = ComputeStructureTensorFromPatch(patch, pixel);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins bins = QuantizeFeatureBins(features);
#endif
#if RAISR_FIXED_HASH
    // The host validates hash < RAISR_HASH_COUNT; min() only prevents an out-of-bounds read on invalid input.
    uint hash = min(ReferenceHashTexture.Load(int3(pixel, 0)), (uint)(RAISR_HASH_COUNT - 1));
#elif RAISR_HASH_COUNT == 1
    uint hash = 0u;
#else
    uint hash = RAISR_FINAL_HASH(tensor, bins);
#endif

    float4 reconstructedLuma = ApplyPolyphaseFilter(patch, hash);

    // Phase 9 artifact suppression (compile-time selected; mode 0 is a no-op).
    float4 suppressedLuma = ApplySuppression(reconstructedLuma, patch);

    float3 rawRgb[4];
    StoreOutputBlock(coordinate, suppressedLuma, rawRgb);

#if RAISR_DEBUG_OUT
    float2 gradient = PatchGradient(patch, 0, 0);
    WriteDebugRecord(coordinate, patch.values[RAISR_PATCH_INDEX(0, 0)], gradient, tensor, features, bins, hash,
                     reconstructedLuma, rawRgb);
#endif
}
