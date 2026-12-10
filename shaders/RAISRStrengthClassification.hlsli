// RAISRStrengthClassification.hlsli - H2: direct strength-bin classification without sqrt.
//   lambda1 >= s  <=>  sqrt(disc) >= k,  k = 2 s - tr :  k <= 0 -> true, else disc >= k*k          (inclusive: equality -> upper bin)
//   lambda1 >  e  <=>  k < 0 -> true, else disc > k*k                                           (strict: used by the flat predicate only)
// A flat tensor quantises strength 0, i.e. bin = #{thresholds <= 0} (a compile-time constant); one strength bin does no work at all.
#ifndef RAISR_STRENGTH_CLASSIFICATION_HLSLI
#define RAISR_STRENGTH_CLASSIFICATION_HLSLI

#include "RAISRHashDegeneracy.hlsli"

bool StrengthAtLeast(float tr, float disc, float threshold)
{
    float k = 2.0f * threshold - tr;
    return (k <= 0.0f) || (disc >= k * k);
}

bool StrengthGreaterThan(float tr, float disc, float threshold)
{
    float k = 2.0f * threshold - tr;
    return (k < 0.0f) || (disc > k * k);
}

uint StrengthBinOfZero()
{
    uint bin = 0u;
    [unroll]
    for (uint i = 0; i < RAISR_STRENGTH_BINS - 1; ++i)
    {
        bin += (0.0f >= RAISR_STRENGTH_THRESHOLDS[i]) ? 1u : 0u;
    }
    return bin;
}

uint ClassifyStrengthFast(TensorPre p)
{
#if RAISR_STRENGTH_BINS > 1
    uint bin = 0u;
    [unroll]
    for (uint i = 0; i < RAISR_STRENGTH_BINS - 1; ++i)
    {
        bin += StrengthAtLeast(p.tr, p.disc, RAISR_STRENGTH_THRESHOLDS[i]) ? 1u : 0u;
    }
    return p.flat ? StrengthBinOfZero() : bin;
#else
    return 0u;
#endif
}

#endif
