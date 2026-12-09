// RAISRConfig.hlsli - compile-time configuration and static sanity checks.
// Model-specific constants come from the generated RAISRModelConfig.hlsli (tools/generate_shader_config.py).
#ifndef RAISR_CONFIG_HLSLI
#define RAISR_CONFIG_HLSLI

#include "RAISRModelConfig.hlsli"

// ---- build modes (select with -D RAISR_MODE=n) ---------------------------------------------------------------------
// RAISR_MODE is a bit set:
// 0 = raw inference (production-style binding layout: b0, t0, t1, u0; no debug writes)
// 1 = fixed-hash diagnostic: hash comes from ReferenceHashTexture (t2) instead of feature extraction
// 2 = intermediate-output diagnostic: full pipeline + per-pixel records in DebugFloat (u1) / DebugUint (u2)
// 3 = both: features are still computed and recorded, but the filter uses the reference hash
#ifndef RAISR_MODE
#define RAISR_MODE 0
#endif
#define RAISR_FIXED_HASH       ((RAISR_MODE & 1) != 0)
#define RAISR_DEBUG_OUT        ((RAISR_MODE & 2) != 0)

// 1: result = mad(sample, weights, result);  0: result += sample * weights;  (both are FP32; contraction is compiler dependent)
#ifndef RAISR_ACCUM_MAD
#define RAISR_ACCUM_MAD 1
#endif

// RAISR_SPARSE: defined (non-zero) when the model uses an explicit tap-offset list
// (Phase 5 sparse kernels: D13, K17, N21, etc.).  For dense models this is 0 and
// RAISR_FILTER_TAPS == RAISR_FILTER_SIZE * RAISR_FILTER_SIZE must hold.
#ifndef RAISR_SPARSE
#define RAISR_SPARSE 0
#endif

// ---- static validation ---------------------------------------------------------------------------------------------
#if RAISR_SCALE != 2
#error "RAISR shader supports scale 2 only"
#endif
#if (RAISR_FILTER_SIZE % 2) == 0 || (RAISR_TENSOR_WINDOW % 2) == 0
#error "filter size and tensor window must be odd"
#endif
// Dense-only check: for sparse kernels RAISR_FILTER_TAPS < RAISR_FILTER_SIZE^2 is intentional.
#if !RAISR_SPARSE && RAISR_FILTER_TAPS != (RAISR_FILTER_SIZE * RAISR_FILTER_SIZE)
#error "Dense mode: RAISR_FILTER_TAPS inconsistent with RAISR_FILTER_SIZE (use -D RAISR_SPARSE=1 for sparse kernels)"
#endif
#if RAISR_MODE < 0 || RAISR_MODE > 3
#error "RAISR_MODE must be 0..3"
#endif

// LR patch radius shared by filter (radius R_f) and features (tensor radius R_t + gradient radius 1).
#if RAISR_FILTER_RADIUS > (RAISR_TENSOR_RADIUS + 1)
#define RAISR_PATCH_RADIUS RAISR_FILTER_RADIUS
#else
#define RAISR_PATCH_RADIUS (RAISR_TENSOR_RADIUS + 1)
#endif
#define RAISR_PATCH_SIZE   (2 * RAISR_PATCH_RADIUS + 1)
#define RAISR_PATCH_TAPS   (RAISR_PATCH_SIZE * RAISR_PATCH_SIZE)

// ---- debug record layouts (RAISR_DEBUG_OUT) ------------------------------------------------------------------------
// DebugFloat: RAISR_DEBUG_FLOAT_STRIDE floats per LR pixel, index = (y * InputWidth + x) * stride + field
#define RAISR_DBG_LUMA         0
#define RAISR_DBG_GX           1
#define RAISR_DBG_GY           2
#define RAISR_DBG_A            3
#define RAISR_DBG_B            4
#define RAISR_DBG_C            5
#define RAISR_DBG_LAMBDA1      6
#define RAISR_DBG_LAMBDA2      7
#define RAISR_DBG_ORIENTATION  8      // radians in [0, pi)
#define RAISR_DBG_STRENGTH     9
#define RAISR_DBG_COHERENCE    10
#define RAISR_DBG_PHASE0       11     // 4 raw (unclipped) filtered luma values, phase 0..3
#define RAISR_DBG_RGB0         16     // 4 x float3 pre-clip reconstructed RGB, phase-major
#define RAISR_DEBUG_FLOAT_STRIDE 32
// DebugUint: 4 uints per LR pixel
#define RAISR_DEBUG_UINT_STRIDE  4    // angle bin, strength bin, coherence bin, hash

#endif
