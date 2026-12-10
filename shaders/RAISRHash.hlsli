// RAISRHash.hlsli - eigen-analysis, feature definitions and the canonical hash. Mirrors src/raisr/structure_tensor.py
// (eigen_analysis) and reference/scalar.py (eigen_scalar, hash_scalar) operation by operation, in FP32.
//
//   units:  orientation = radians in [0, pi)   (dominant GRADIENT direction)
//           strength    = lambda1              (no sqrt, no scale factor)
//           coherence   = (sqrt(l1) - sqrt(l2)) / (sqrt(l1) + sqrt(l2))   (NOT the squared-eigenvalue form)
//   threshold rule: bin = number of thresholds <= value (a value EQUAL to a threshold falls into the upper bin).
#ifndef RAISR_HASH_HLSLI
#define RAISR_HASH_HLSLI

#include "RAISRCommon.hlsli"

// Reference formulation (direct smaller eigenvalue; may cancel for nearly rank-one tensors - characterised in the report).
FeatureValues ComputeFeatures(StructureTensor t)
{
    FeatureValues f;

    float tr   = t.A + t.C;
    float snap = RAISR_TENSOR_SNAP_REL * tr;
    float b    = (abs(t.B) <= snap) ? 0.0f : t.B;          // snap rounding noise in B to exactly 0 (CPU: tensor_snap_rel)
    float diff = t.A - t.C;
    bool isotropic = (abs(diff) <= snap) && (b == 0.0f);

    float delta = sqrt(diff * diff + 4.0f * b * b);
    f.lambda1 = 0.5f * (tr + delta);
    f.lambda2 = max(0.5f * (tr - delta), 0.0f);            // clamp rounding-induced negatives (CPU: same)

    bool flat = f.lambda1 <= RAISR_FLAT_EPSILON;           // CPU: l1 <= flat_epsilon -> all features 0
    if (flat)
    {
        f.orientation = 0.0f;
        f.strength    = 0.0f;
        f.coherence   = 0.0f;
        return f;
    }

    float theta = 0.5f * atan2(2.0f * b, diff);
    if (theta < 0.0f)
    {
        theta += RAISR_PI;
    }
    if (theta >= RAISR_PI || isotropic)
    {
        theta = 0.0f;
    }
    f.orientation = theta;

    float s1 = sqrt(f.lambda1);
    float s2 = sqrt(f.lambda2);
    float den = s1 + s2;
    f.coherence = (den > 0.0f) ? (s1 - s2) / den : 0.0f;
    f.strength  = f.lambda1;
    return f;
}

uint QuantizeAngle(float orientation)
{
    // CPU: min(int(theta / pi * bins), bins - 1)
    return min((uint)((orientation / RAISR_PI) * (float)RAISR_ANGLE_BINS), (uint)(RAISR_ANGLE_BINS - 1));
}

uint QuantizeStrength(float strength)
{
    uint bin = 0;
    [unroll]
    for (uint i = 0; i < RAISR_STRENGTH_BINS - 1; ++i)
    {
        bin += (strength >= RAISR_STRENGTH_THRESHOLDS[i]) ? 1u : 0u;
    }
    return bin;
}

uint QuantizeCoherence(float coherence)
{
    uint bin = 0;
    [unroll]
    for (uint i = 0; i < RAISR_COHERENCE_BINS - 1; ++i)
    {
        bin += (coherence >= RAISR_COHERENCE_THRESHOLDS[i]) ? 1u : 0u;
    }
    return bin;
}

FeatureBins QuantizeFeatureBins(FeatureValues f)
{
    FeatureBins b;
    b.angle     = QuantizeAngle(f.orientation);
    b.strength  = QuantizeStrength(f.strength);
    b.coherence = QuantizeCoherence(f.coherence);
    return b;
}

// Canonical hash = (angle * S + strength) * C + coherence; range [0, RAISR_HASH_COUNT).
uint ComputeHash(uint angleBin, uint strengthBin, uint coherenceBin)
{
    return (angleBin * RAISR_STRENGTH_BINS + strengthBin) * RAISR_COHERENCE_BINS + coherenceBin;
}

uint ComputeHash(FeatureBins b)
{
    return ComputeHash(b.angle, b.strength, b.coherence);
}

#include "RAISRFastHash.hlsli"

#endif
