// RAISRAngleClassification.hlsli - H1: direct angle-bin classification (no atan2, no continuous orientation).
// Doubled-angle direction (x, y) = (A - C, 2B); bin k covers the half-open doubled-angle sector [k*45, (k+1)*45) degrees.
// Boundaries x = 0, y = 0, |x| = |y| are decided by sign tests and one exact magnitude comparison.  Eight bins only
// (RAISR_ANGLE_BINS must be 8; other counts use the reference path).
#ifndef RAISR_ANGLE_CLASSIFICATION_HLSLI
#define RAISR_ANGLE_CLASSIFICATION_HLSLI

#include "RAISRHashDegeneracy.hlsli"

// B0: nested branches (readable reference implementation, docs/work/phase8.md section 21).
uint ClassifyAngle8_B0(float x, float y)
{
    if (x == 0.0f && y == 0.0f) { return 0u; }
    if (y >= 0.0f)
    {
        if (x > 0.0f) { return (y < x) ? 0u : 1u; }
        if (y > 0.0f) { return (y > -x) ? 2u : 3u; }
        return 4u;                                   // negative x axis (y == +-0)
    }
    if (x < 0.0f) { return (-y < -x) ? 4u : 5u; }
    return (-y > x) ? 6u : 7u;
}

// B1: predicated selection.  Same decision tree, expressed as selects (no `if`); identical results by construction (tested on the CPU
// model and the GPU tensor diagnostic).  Whether it is branch-free after compilation is verified from DXIL, not assumed.
uint ClassifyAngle8_B1(float x, float y)
{
    bool topHalf  = (y >= 0.0f);
    bool right    = (x > 0.0f);
    bool left     = (x < 0.0f);
    uint topRight = (y < x) ? 0u : 1u;
    uint topLeft  = (y > 0.0f) ? ((y > -x) ? 2u : 3u) : 4u;
    uint botLeft  = (-y < -x) ? 4u : 5u;
    uint botRight = (-y > x) ? 6u : 7u;
    uint top = right ? topRight : topLeft;
    uint bot = left ? botLeft : botRight;
    uint r = topHalf ? top : bot;
    return ((x == 0.0f) && (y == 0.0f)) ? 0u : r;
}

// B2 (bitwise flag packing), B3/B4 (threshold specialisation / early exit) are NOT implemented in Phase 8; see docs/phase8_report.md.

#ifndef RAISR_ANGLE_IMPL
#define RAISR_ANGLE_IMPL 0
#endif

uint ClassifyAngle8(float x, float y)
{
#if RAISR_ANGLE_IMPL == 1
    return ClassifyAngle8_B1(x, y);
#else
    return ClassifyAngle8_B0(x, y);
#endif
}

uint ClassifyAngleFast(TensorPre p)
{
    return (p.flat || p.iso) ? 0u : ClassifyAngle8(p.x, p.y);
}

#endif
