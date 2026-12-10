// RAISRCoherenceClassification.hlsli - H3: direct coherence-bin classification without sqrt or division.
//   c >= tau  <=>  disc >= K tr^2,   K = (2 tau / (1 + tau^2))^2     (tr > 0; non-flat tensors)
// K is generated OFFLINE from the original threshold (tools/generate_phase8_hash_config.py -> RAISRHashConfig.hlsli,
// RAISR_COHERENCE_THRESHOLDS_K); it is never hand-written.  A rounding-clamped lambda2 (disc > tr^2) gives reference coherence 1 and
// K <= 1, consistent with the inequality.  Flat tensors quantise coherence 0 (#{tau <= 0}).
#ifndef RAISR_COHERENCE_CLASSIFICATION_HLSLI
#define RAISR_COHERENCE_CLASSIFICATION_HLSLI

#include "RAISRHashDegeneracy.hlsli"

#if RAISR_COHERENCE_BINS > 1 && !defined(RAISR_COHERENCE_K_AVAILABLE)
#error "RAISR_COHERENCE_THRESHOLDS_K is required for the algebraic coherence classifier; generate RAISRHashConfig.hlsli"
#endif

uint CoherenceBinOfZero()
{
    uint bin = 0u;
    [unroll]
    for (uint i = 0; i < RAISR_COHERENCE_BINS - 1; ++i)
    {
        bin += (0.0f >= RAISR_COHERENCE_THRESHOLDS[i]) ? 1u : 0u;
    }
    return bin;
}

uint ClassifyCoherenceFast(TensorPre p)
{
#if RAISR_COHERENCE_BINS > 1
    float tr2 = p.tr * p.tr;                        // shared sub-expression, rounded once
    uint bin = 0u;
    [unroll]
    for (uint i = 0; i < RAISR_COHERENCE_BINS - 1; ++i)
    {
        bin += (p.disc >= RAISR_COHERENCE_THRESHOLDS_K[i] * tr2) ? 1u : 0u;
    }
    return p.flat ? CoherenceBinOfZero() : bin;
#else
    return 0u;
#endif
}

#endif
