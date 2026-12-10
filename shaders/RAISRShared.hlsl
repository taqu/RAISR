// RAISRShared.hlsl — Phase 6 Groupshared optimization entry point.
//
// Implements variants G0-G6 via a single CSMain entry point selected at compile time by
// RAISR_SHARED_VARIANT.  All variants produce identical numerical output to the Phase 3/5
// baseline (RAISR.hlsl) for the same model and input.
//
// Compile with:
//   dxc -T cs_6_2 -E CSMain -O3 -I shaders -I shaders/generated
//       [-D RAISR_SHARED_VARIANT=0|1|2|3|4|5|6]
//       [-D RAISR_HAS_ADAPTIVE_FEATURES=0|1]
//       [-D RAISR_SPARSE=0|1]
//       [-D RAISR_MODE=0..3]
//       [-D RAISR_GROUP_SIZE_X=8] [-D RAISR_GROUP_SIZE_Y=8]
//       shaders/RAISRShared.hlsl
//
// Variant summary:
//   G0 — Direct-load path; equivalent to RAISR.hlsl.  Used for head-to-head baseline comparison.
//   G1 — Shared luma tile. Per-thread gradient + tensor computed from groupshared luma.
//   G2 — Shared luma + colour (Y/Cb/Cr SoA).  Avoids chroma reload in the output stage.
//   G3 — Shared gradient vector field (Gx, Gy).  Tensor aggregated from groupshared vectors.
//   G4 — Shared gradient-product field (Gxx, Gxy, Gyy).  Fused 2D tensor aggregation.
//   G5 — Separable tensor aggregation (horizontal pass + vertical pass) using G4's product field.
//   G6 — G2 colour tile combined with G4 gradient products.  Most aggressive shared variant.
//
// Barrier discipline:
//   Barriers are placed BEFORE the inactive-thread early-exit so that all threads (including
//   those outside the image) participate in every cooperative stage.  This avoids the deadlock
//   that would occur if only active threads reached the barrier.

#include "RAISRSharedConfig.hlsli"
#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"
#include "RAISRInput.hlsli"
#include "RAISRGradient.hlsli"
#include "RAISRStructureTensor.hlsli"
#include "RAISRHash.hlsli"

// Filter path: shared-memory variants (G1+) use the shared tile versions; G0 uses the original.
#if RAISR_SPARSE
#include "RAISRSparseFilter.hlsli"
#define ApplyPolyphaseFilter ApplySparseFilter    // alias for G0 path
#else
#include "RAISRFilter.hlsli"
#endif

#include "RAISROutput.hlsli"

// Shared-memory specific includes (guarded internally by RAISR_SHARED_VARIANT checks).
#include "RAISRSharedInput.hlsli"
#include "RAISRSharedGradient.hlsli"
#include "RAISRSharedTensor.hlsli"
#include "RAISRSharedFilter.hlsli"
#include "RAISRSharedColor.hlsli"

// Debug includes (order matters: debug headers reference DebugFloat/DebugUint from RAISRCommon.hlsli).
#include "RAISRDebug.hlsli"
#include "RAISRSharedDebug.hlsli"

// ============================================================================================================
// CSMain
// ============================================================================================================
[numthreads(RAISR_GROUP_SIZE_X, RAISR_GROUP_SIZE_Y, 1)]
void CSMain(
    uint3 groupID          : SV_GroupID,
    uint3 groupThreadID    : SV_GroupThreadID,
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint  groupIndex       : SV_GroupIndex)
{
    // Whether this thread maps to a valid LR pixel (partial group at image edge).
    bool active = all(dispatchThreadID.xy < InputSize);

    int2 pixel       = int2(dispatchThreadID.xy);
    // localCenter: position of this thread's LR pixel in the shared tile (tile-local coordinates).
    // Thread (0,0) corresponds to tile position (HALO, HALO).
    int2 localCenter = int2(groupThreadID.xy) + int2(RAISR_INPUT_HALO, RAISR_INPUT_HALO);

    // ========================================================================================================
    // Stage 1: Cooperative luma / colour tile loading
    // All threads participate; barriers are outside any per-thread conditional.
    // ========================================================================================================
#if RAISR_SHARED_VARIANT == 2 || RAISR_SHARED_VARIANT == 6
    LoadSharedColorTile(groupID.xy, groupIndex);
#elif RAISR_SHARED_VARIANT >= 1
    LoadSharedLumaTile(groupID.xy, groupIndex);
#endif

#if RAISR_SHARED_VARIANT >= 1
    GroupMemoryBarrierWithGroupSync();
#endif

    // ========================================================================================================
    // Stage 2: Cooperative gradient / gradient-product field (G3, G4, G5, G6 adaptive only)
    // ========================================================================================================
#if (RAISR_SHARED_VARIANT == 4 || RAISR_SHARED_VARIANT == 5 || RAISR_SHARED_VARIANT == 6) && RAISR_HAS_ADAPTIVE_FEATURES
    ComputeSharedGradientProducts(groupID.xy, groupIndex);
    GroupMemoryBarrierWithGroupSync();
#elif RAISR_SHARED_VARIANT == 3 && RAISR_HAS_ADAPTIVE_FEATURES
    ComputeSharedGradientField(groupID.xy, groupIndex);
    GroupMemoryBarrierWithGroupSync();
#endif

    // ========================================================================================================
    // Stage 3: Cooperative separable horizontal tensor pass (G5 adaptive only)
    // ========================================================================================================
#if RAISR_SHARED_VARIANT == 5 && RAISR_HAS_ADAPTIVE_FEATURES
    ComputeSharedHorizontalTensor(groupIndex);
    GroupMemoryBarrierWithGroupSync();
#endif

    // ========================================================================================================
    // Inactive-thread exit (after all required barriers — see file header comment)
    // ========================================================================================================
    if (!active)
        return;

    // ========================================================================================================
    // Per-thread hash selection
    // ========================================================================================================
    uint hash;

#if RAISR_FIXED_HASH
    // Diagnostic mode: hash is supplied by the host via ReferenceHashTexture.
    hash = min(ReferenceHashTexture.Load(int3(pixel, 0)), (uint)(RAISR_HASH_COUNT - 1));

#elif !RAISR_HAS_ADAPTIVE_FEATURES
    // Non-adaptive model: single filter, hash is always 0.
    hash = 0u;

#elif RAISR_SHARED_VARIANT == 0
    // ---- G0: Direct-load path (equivalent to RAISR.hlsl) ------------------------------------------------
    // This branch is reached only when !RAISR_FIXED_HASH && RAISR_HAS_ADAPTIVE_FEATURES.
    LumaPatch patch  = LoadLumaPatch(pixel);
    StructureTensor tensor = ComputeStructureTensorFromPatch(patch, pixel);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
    hash                   = RAISR_FINAL_HASH(tensor, bins);

#elif RAISR_SHARED_VARIANT == 1 || RAISR_SHARED_VARIANT == 2
    // ---- G1 / G2: Shared luma tile, per-thread gradient + tensor ----------------------------------------
    StructureTensor tensor = ComputeStructureTensorFromSharedLuma(localCenter, pixel);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
    hash                   = RAISR_FINAL_HASH(tensor, bins);

#elif RAISR_SHARED_VARIANT == 3
    // ---- G3: Shared gradient vector field ---------------------------------------------------------------
    int2 localGradCenter   = int2(groupThreadID.xy) + int2(RAISR_TENSOR_RADIUS, RAISR_TENSOR_RADIUS);
    StructureTensor tensor = AggregateFromGradientField(localGradCenter);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
    hash                   = RAISR_FINAL_HASH(tensor, bins);

#elif RAISR_SHARED_VARIANT == 4 || (RAISR_SHARED_VARIANT == 6 && RAISR_HAS_ADAPTIVE_FEATURES)
    // ---- G4 / G6: Shared gradient-product field, 2D tensor aggregation ----------------------------------
    int2 localGradCenter   = int2(groupThreadID.xy) + int2(RAISR_TENSOR_RADIUS, RAISR_TENSOR_RADIUS);
    StructureTensor tensor = AggregateStructureTensorFromShared(localGradCenter);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
    hash                   = RAISR_FINAL_HASH(tensor, bins);

#elif RAISR_SHARED_VARIANT == 5
    // ---- G5: Separable tensor aggregation (vertical pass only; horizontal was done cooperatively) --------
    StructureTensor tensor = AggregateVerticalTensor(int2(groupThreadID.xy));
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
    hash                   = RAISR_FINAL_HASH(tensor, bins);

#endif  // hash selection

    // ========================================================================================================
    // Per-thread polyphase filtering
    // ========================================================================================================
    float4 reconstructedLuma;

#if RAISR_SHARED_VARIANT == 0
    // G0: LumaPatch may already be loaded (adaptive non-fixed-hash path) or may need loading here
    // (RAISR_FIXED_HASH and/or !RAISR_HAS_ADAPTIVE_FEATURES paths do not load a patch above).
#if RAISR_FIXED_HASH || !RAISR_HAS_ADAPTIVE_FEATURES
    LumaPatch patch = LoadLumaPatch(pixel);
#endif
    reconstructedLuma = ApplyPolyphaseFilter(patch, hash);
#else
    // G1-G6: read from the shared luma tile.
    reconstructedLuma = ApplySharedLumaFilter(localCenter, hash);
#endif

    // ========================================================================================================
    // Per-thread output reconstruction and store
    // ========================================================================================================
    float3 rawRgb[4];

#if RAISR_SHARED_VARIANT == 2 || RAISR_SHARED_VARIANT == 6
    // G2 / G6: use shared colour tile for chroma interpolation.
    StoreSharedOutputBlock(dispatchThreadID.xy, reconstructedLuma, localCenter, rawRgb);
#else
    // G0 / G1 / G3 / G4 / G5: load chroma from InputTexture (the reference path).
    StoreOutputBlock(dispatchThreadID.xy, reconstructedLuma, rawRgb);
#endif

    // ========================================================================================================
    // Debug record
    // ========================================================================================================
#if RAISR_DEBUG_OUT
#if RAISR_SHARED_VARIANT == 0
    // G0 uses the original WriteDebugRecord.
    // patch is already available (loaded in the filter stage above for all G0 paths).
    // tensor/features/bins may not be computed when RAISR_FIXED_HASH or !RAISR_HAS_ADAPTIVE_FEATURES.
#if RAISR_FIXED_HASH || !RAISR_HAS_ADAPTIVE_FEATURES
    StructureTensor tensor = ComputeStructureTensorFromPatch(patch, pixel);
    FeatureValues features = ComputeFeatures(tensor);
    FeatureBins   bins     = QuantizeFeatureBins(features);
#endif
    float2 gradient = PatchGradient(patch, 0, 0);
    WriteDebugRecord(dispatchThreadID.xy,
                     patch.values[RAISR_PATCH_INDEX(0, 0)],
                     gradient, tensor, features, bins, hash,
                     reconstructedLuma, rawRgb);
#else
    // G1-G6 use the shared variant writer (gradient derived from shared luma).
    float  lumaCenter = LoadSharedLuma(localCenter);
    float2 gradient   = SharedGradientAtLocal(localCenter);

    // Supply default debug values for paths that do not compute tensor/features/bins:
    //   - Non-adaptive models (RAISR_HAS_ADAPTIVE_FEATURES == 0): hash = 0, no feature extraction.
    //   - Fixed-hash diagnostic mode (RAISR_FIXED_HASH): hash comes from texture, no extraction.
    // For all other G1-G6 adaptive paths the variables are already declared in the hash block above.
#if !RAISR_HAS_ADAPTIVE_FEATURES || RAISR_FIXED_HASH
    StructureTensor tensor;
    tensor.A = 0.0f; tensor.B = 0.0f; tensor.C = 0.0f;
    FeatureValues features;
    features.lambda1 = 0.0f; features.lambda2 = 0.0f;
    features.orientation = 0.0f; features.strength = 0.0f; features.coherence = 0.0f;
    FeatureBins bins;
    bins.angle = 0u; bins.strength = 0u; bins.coherence = 0u;
#endif

    WriteSharedDebugRecord(dispatchThreadID.xy, localCenter,
                           lumaCenter, gradient,
                           tensor, features, bins, hash,
                           reconstructedLuma, rawRgb);
#endif  // debug variant selection
#endif  // RAISR_DEBUG_OUT
}
