// RAISRArtifactSuppression.hlsli -- Phase 9 artifact suppression candidates.
//
// Inserted after RAISR reconstruction and before the output store.
// Operates on reconstructed luma (float4, one value per polyphase position)
// using the already-loaded LumaPatch for local LR statistics.
//
// Compile-time selection via RAISR_ARTIFACT_SUPPRESSION_MODE:
//   0 (default) P0  No suppression — identical to unmodified RAISR
//   1           P1  Hard local-range constraint
//   2           P2  Relaxed local-range constraint
//   3           P3  Residual limiting (hard)
//   4           P4  Adaptive reference blending (gradient confidence)
//   5           P5  Chroma-preserving P1 (applied in StoreOutputBlock path)
//
// Parameters for P2/P3/P4 are compile-time constants below.
// A suppression mode that is 0 (disabled) must not emit suppression instructions
// or reference parameters that are unused.
//
// Disabled invariant: when RAISR_ARTIFACT_SUPPRESSION_MODE == 0, the result of
// ApplySuppression equals its input exactly (bit-identical for all inputs).
#ifndef RAISR_ARTIFACT_SUPPRESSION_HLSLI
#define RAISR_ARTIFACT_SUPPRESSION_HLSLI

#include "RAISRCommon.hlsli"
#include "RAISRInput.hlsli"

#ifndef RAISR_ARTIFACT_SUPPRESSION_MODE
#define RAISR_ARTIFACT_SUPPRESSION_MODE 0
#endif

#if RAISR_ARTIFACT_SUPPRESSION_MODE < 0 || RAISR_ARTIFACT_SUPPRESSION_MODE > 5
#error "RAISR_ARTIFACT_SUPPRESSION_MODE must be 0..5"
#endif

// ---- P2 parameters -----------------------------------------------------------
// margin = P2_RELATIVE_MARGIN * local_range + P2_ABSOLUTE_MARGIN
#ifndef P2_RELATIVE_MARGIN
#define P2_RELATIVE_MARGIN 0.10f
#endif
#ifndef P2_ABSOLUTE_MARGIN
#define P2_ABSOLUTE_MARGIN 0.00f
#endif

// ---- P3 parameters -----------------------------------------------------------
// residual_limit = P3_RELATIVE_LIMIT * local_range + P3_ABSOLUTE_LIMIT
#ifndef P3_RELATIVE_LIMIT
#define P3_RELATIVE_LIMIT  0.50f
#endif
#ifndef P3_ABSOLUTE_LIMIT
#define P3_ABSOLUTE_LIMIT  0.00f
#endif

// ---- P4 parameters -----------------------------------------------------------
#ifndef P4_LOW_GRADIENT
#define P4_LOW_GRADIENT    0.05f    // gradient below this → confidence=0 (lean toward ref)
#endif
#ifndef P4_HIGH_GRADIENT
#define P4_HIGH_GRADIENT   0.30f    // gradient above this → confidence=1 (full RAISR)
#endif
#ifndef P4_MIN_CONFIDENCE
#define P4_MIN_CONFIDENCE  0.00f
#endif
#ifndef P4_MAX_CONFIDENCE
#define P4_MAX_CONFIDENCE  1.00f
#endif

// ---- Local LR luma statistics from patch ------------------------------------

// Min/max over the 3×3 centre of the LumaPatch (the neighbourhood always visible from patch).
// RAISR_PATCH_RADIUS >= 1 by construction (filter or tensor radius at least 1+1=2).
void PatchLocalStats(LumaPatch patch, out float localMin, out float localMax)
{
    localMin =  1e30f;
    localMax = -1e30f;
    [unroll]
    for (int dy = -1; dy <= 1; ++dy)
    {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx)
        {
            float v = patch.values[RAISR_PATCH_INDEX(dx, dy)];
            localMin = min(localMin, v);
            localMax = max(localMax, v);
        }
    }
}

// ---- Bilinear luma reference for each polyphase position --------------------
// Matches the CPU polyphase_fp32.reconstruct_fp32 luma bilinear:
//   px = p & 1,  py = p >> 1
//   x0 = px ? 0 : -1, y0 = py ? 0 : -1
//   fx = px ? 0.25 : 0.75, fy = py ? 0.25 : 0.75
float BilinearLuma(LumaPatch patch, uint phase)
{
    uint px = phase & 1u;
    uint py = phase >> 1u;
    int x0 = (int)px - 1;   // px=0 → -1, px=1 → 0
    int y0 = (int)py - 1;
    float fx = px ? 0.25f : 0.75f;
    float fy = py ? 0.25f : 0.75f;
    float c00 = patch.values[RAISR_PATCH_INDEX(x0,     y0    )];
    float c10 = patch.values[RAISR_PATCH_INDEX(x0 + 1, y0    )];
    float c01 = patch.values[RAISR_PATCH_INDEX(x0,     y0 + 1)];
    float c11 = patch.values[RAISR_PATCH_INDEX(x0 + 1, y0 + 1)];
    float top = (1.0f - fx) * c00 + fx * c10;
    float bot = (1.0f - fx) * c01 + fx * c11;
    return (1.0f - fy) * top + fy * bot;
}

float4 BilinearLumaRef(LumaPatch patch)
{
    return float4(BilinearLuma(patch, 0u), BilinearLuma(patch, 1u),
                  BilinearLuma(patch, 2u), BilinearLuma(patch, 3u));
}

// ---- Gradient magnitude at patch centre (for P4 confidence) ----------------
float PatchCentreGradientMag(LumaPatch patch)
{
    float gx = patch.values[RAISR_PATCH_INDEX(1, 0)] - patch.values[RAISR_PATCH_INDEX(-1, 0)];
    float gy = patch.values[RAISR_PATCH_INDEX(0, 1)] - patch.values[RAISR_PATCH_INDEX(0, -1)];
    return sqrt(gx * gx + gy * gy);  // central difference, not halved
}

// ---- Main dispatch ----------------------------------------------------------
// Returns the suppressed luma float4 (one element per polyphase position).
// When RAISR_ARTIFACT_SUPPRESSION_MODE == 0 the compiler can prove it is a no-op.
float4 ApplySuppression(float4 raisrLuma, LumaPatch patch)
{
#if RAISR_ARTIFACT_SUPPRESSION_MODE == 0
    // P0: identity — no instructions emitted
    return raisrLuma;

#elif RAISR_ARTIFACT_SUPPRESSION_MODE == 1
    // P1: hard local-range clamp
    float localMin, localMax;
    PatchLocalStats(patch, localMin, localMax);
    return clamp(raisrLuma, localMin, localMax);

#elif RAISR_ARTIFACT_SUPPRESSION_MODE == 2
    // P2: relaxed local-range clamp
    float localMin, localMax;
    PatchLocalStats(patch, localMin, localMax);
    float localRange = localMax - localMin;
    float margin = P2_RELATIVE_MARGIN * localRange + P2_ABSOLUTE_MARGIN;
    return clamp(raisrLuma, localMin - margin, localMax + margin);

#elif RAISR_ARTIFACT_SUPPRESSION_MODE == 3
    // P3: residual limiting (hard clamp)
    float localMin, localMax;
    PatchLocalStats(patch, localMin, localMax);
    float localRange = localMax - localMin;
    float limit = P3_RELATIVE_LIMIT * localRange + P3_ABSOLUTE_LIMIT;
    float4 bilinRef = BilinearLumaRef(patch);
    float4 residual = raisrLuma - bilinRef;
    float4 limited  = clamp(residual, -limit, limit);
    return bilinRef + limited;

#elif RAISR_ARTIFACT_SUPPRESSION_MODE == 4
    // P4: adaptive blending with gradient confidence
    float gm = PatchCentreGradientMag(patch);
    float conf = saturate((gm - P4_LOW_GRADIENT) / max(P4_HIGH_GRADIENT - P4_LOW_GRADIENT, 1e-8f));
    conf = clamp(conf, P4_MIN_CONFIDENCE, P4_MAX_CONFIDENCE);
    float4 bilinRef = BilinearLumaRef(patch);
    return bilinRef + conf * (raisrLuma - bilinRef);

#elif RAISR_ARTIFACT_SUPPRESSION_MODE == 5
    // P5: chroma-preserving — same as P1 on luma only
    // (chroma reconstruction remains bilinear in StoreOutputBlock unchanged)
    float localMin, localMax;
    PatchLocalStats(patch, localMin, localMax);
    return clamp(raisrLuma, localMin, localMax);

#endif
}

#endif // RAISR_ARTIFACT_SUPPRESSION_HLSLI
