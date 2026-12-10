// RAISRFastHash.hlsli - compile-time hash variants.  Selected with -D RAISR_HASH_VARIANT=n (default 0 = H0, unchanged behaviour):
//   0 H0 reference     1 H1 angle algebraic     2 H2 strength algebraic     3 H3 coherence algebraic
//   4 H4 all algebraic 5 H5 angle-only (RAISR_STRENGTH_BINS == RAISR_COHERENCE_BINS == 1)
// H1-H3 change ONLY their own feature; the others use the reference features.  There is no per-pixel variant branch.
// H6 (boundary-safe hybrid) is not implemented: the CPU boundary analysis found no deviation outside the derived rounding bounds that
// would justify it (docs/hash_boundary_behavior.md).
#ifndef RAISR_FAST_HASH_HLSLI
#define RAISR_FAST_HASH_HLSLI

#ifndef RAISR_HASH_VARIANT
#define RAISR_HASH_VARIANT 0
#endif

#if RAISR_HASH_VARIANT != 0
  #include "RAISRHashConfig.hlsli"
  #if RAISR_HASH_VARIANT == 1 || RAISR_HASH_VARIANT == 4 || RAISR_HASH_VARIANT == 5
    #define RAISR_FAST_ANGLE 1
    #if RAISR_ANGLE_BINS != 8
      #error "algebraic angle classification is implemented for eight angle bins only"
    #endif
  #else
    #define RAISR_FAST_ANGLE 0
  #endif
  #if RAISR_HASH_VARIANT == 2 || RAISR_HASH_VARIANT == 4
    #define RAISR_FAST_STRENGTH 1
  #else
    #define RAISR_FAST_STRENGTH 0
  #endif
  #if RAISR_HASH_VARIANT == 3 || RAISR_HASH_VARIANT == 4
    #define RAISR_FAST_COHERENCE 1
  #else
    #define RAISR_FAST_COHERENCE 0
  #endif
  #if RAISR_HASH_VARIANT == 5 && (RAISR_STRENGTH_BINS != 1 || RAISR_COHERENCE_BINS != 1)
    #error "H5 (angle-only) requires one strength bin and one coherence bin"
  #endif
  #include "RAISRAngleClassification.hlsli"
  #include "RAISRStrengthClassification.hlsli"
  #include "RAISRCoherenceClassification.hlsli"
#endif

// Per-feature bins from a structure tensor.  Variant 0 is exactly QuantizeFeatureBins(ComputeFeatures(t)).
FeatureBins ComputeBinsFromTensor(StructureTensor t)
{
#if RAISR_HASH_VARIANT == 0
    return QuantizeFeatureBins(ComputeFeatures(t));
#else
    FeatureBins b;
  #if (!RAISR_FAST_ANGLE) || (!RAISR_FAST_STRENGTH) || (!RAISR_FAST_COHERENCE)
    FeatureBins refBins = QuantizeFeatureBins(ComputeFeatures(t));   // features NOT replaced; dead (and removed) when unused
  #endif
    TensorPre p = PrepareTensor(t);
  #if RAISR_FAST_ANGLE
    b.angle = ClassifyAngleFast(p);
  #else
    b.angle = refBins.angle;
  #endif
  #if RAISR_HASH_VARIANT == 5
    b.strength  = 0u;
    b.coherence = 0u;
  #else
    #if RAISR_FAST_STRENGTH
    b.strength = ClassifyStrengthFast(p);
    #else
    b.strength = refBins.strength;
    #endif
    #if RAISR_FAST_COHERENCE
    b.coherence = ClassifyCoherenceFast(p);
    #else
    b.coherence = refBins.coherence;
    #endif
  #endif
    return b;
#endif
}

// Complete hash from a structure tensor (canonical ordering ((angle*S)+strength)*C+coherence).
uint ComputeHashFromTensor(StructureTensor t)
{
    return ComputeHash(ComputeBinsFromTensor(t));
}

// Call-site macro: variant 0 keeps the original `ComputeHash(bins)` expression (bit-identical shader); other variants hash the tensor.
#if RAISR_HASH_VARIANT == 0
  #define RAISR_FINAL_HASH(tensor, bins) ComputeHash(bins)
#else
  #define RAISR_FINAL_HASH(tensor, bins) ComputeHashFromTensor(tensor)
#endif

#endif
