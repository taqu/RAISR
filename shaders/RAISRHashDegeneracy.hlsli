// RAISRHashDegeneracy.hlsli - transcendental-free tensor preamble shared by the algebraic hash variants (H1-H5).
// Mirrors src/raisr/phase8/degeneracy.py::snap_and_flags_algebraic and the audited reference policy (RAISRHash.hlsli::ComputeFeatures):
//   snap B (|B| <= snap_rel*tr -> 0, affects every B-derived quantity), isotropic = |A-C| <= snap && B == 0 (orientation only),
//   flat <=> lambda1 <= flat_epsilon <=> (kf >= 0) && (disc <= kf*kf), kf = 2*eps - tr  (strict complement of the strength predicate).
// A flat tensor does NOT force hash 0: its zero-valued features are quantised like any other value.
#ifndef RAISR_HASH_DEGENERACY_HLSLI
#define RAISR_HASH_DEGENERACY_HLSLI

#include "RAISRCommon.hlsli"

struct TensorPre
{
    float tr;      // A + C
    float x;       // A - C
    float y;       // 2 * snapped B
    float disc;    // x*x + y*y   (shared by flat, strength and coherence)
    bool  iso;
    bool  flat;
};

TensorPre PrepareTensor(StructureTensor t)
{
    TensorPre p;
    p.tr = t.A + t.C;
    float snap = RAISR_TENSOR_SNAP_REL * p.tr;
    float b = (abs(t.B) <= snap) ? 0.0f : t.B;
    p.x = t.A - t.C;
    p.y = 2.0f * b;
    p.disc = p.x * p.x + p.y * p.y;
    p.iso = (abs(p.x) <= snap) && (b == 0.0f);
    float kf = 2.0f * RAISR_FLAT_EPSILON - p.tr;
    p.flat = (kf >= 0.0f) && (p.disc <= kf * kf);
    return p;
}

#endif
