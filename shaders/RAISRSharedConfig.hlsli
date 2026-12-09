// RAISRSharedConfig.hlsli - Compile-time configuration for Phase 6 shared-memory shader variants.
//
// Defines tile dimensions, halo sizes, shared-memory layout constants, Gaussian separable weights,
// and feature-detection capability flags used by all G0-G6 variant shaders.
//
// Compile with:
//   dxc -T cs_6_2 -E CSMain -O3 -I shaders -I shaders/generated
//       [-D RAISR_SHARED_VARIANT=0..6] [-D RAISR_HAS_ADAPTIVE_FEATURES=0|1]
//       shaders/RAISRShared.hlsl
#ifndef RAISR_SHARED_CONFIG_HLSLI
#define RAISR_SHARED_CONFIG_HLSLI

#include "RAISRConfig.hlsli"

// ---- Variant selector (G0=direct-load baseline, G1..G6=shared-memory variants) ----------------------------
// G0: same as RAISR.hlsl, no groupshared; used for head-to-head comparison
// G1: shared luma tile, per-thread gradient+tensor computation
// G2: shared luma + color (YCbCr) tile, avoids reload for chroma reconstruction
// G3: shared gradient vector field, tensor computed from shared Gx/Gy arrays
// G4: shared gradient-product field (Gxx, Gxy, Gyy), tensor aggregated from shared products
// G5: separable structure tensor aggregation (horizontal pass then vertical pass) from shared products
// G6: shared color tile + shared gradient products (G2 + G4 combined)
#ifndef RAISR_SHARED_VARIANT
#define RAISR_SHARED_VARIANT 0
#endif

// ---- Adaptive feature detection flag -----------------------------------------------------------------------
// 1 when the model has more than one hash bucket (angle/strength/coherence bins > 1 collectively)
// 0 for non-adaptive models (J9/J10 style: all bins = 1, only one filter, hash is always 0)
#ifndef RAISR_HAS_ADAPTIVE_FEATURES
#if (RAISR_ANGLE_BINS * RAISR_STRENGTH_BINS * RAISR_COHERENCE_BINS) > 1
#define RAISR_HAS_ADAPTIVE_FEATURES 1
#else
#define RAISR_HAS_ADAPTIVE_FEATURES 0
#endif
#endif

// ---- Input halo computation ---------------------------------------------------------------------------------
// The halo is the number of LR pixels outside the [GROUP_X x GROUP_Y] core that must be loaded to satisfy:
//   (a) the polyphase filter kernel: needs RAISR_FILTER_RADIUS pixels on each side
//   (b) the structure tensor gradient field: needs (RAISR_TENSOR_RADIUS + 1) pixels on each side
//       (1 extra for the centred-difference gradient step)
//   (c) chroma bilinear interpolation: needs 1 pixel halo
// For adaptive models halo = max(filter_radius, tensor_radius + 1).
// For non-adaptive models (no tensor needed) halo = max(filter_radius, 1) where 1 covers colour.
#ifndef RAISR_INPUT_HALO
#if RAISR_HAS_ADAPTIVE_FEATURES
// adaptive: halo must cover both filter support and gradient-field neighbours
#if RAISR_FILTER_RADIUS >= (RAISR_TENSOR_RADIUS + 1)
#define RAISR_INPUT_HALO RAISR_FILTER_RADIUS
#else
#define RAISR_INPUT_HALO (RAISR_TENSOR_RADIUS + 1)
#endif
#else
// non-adaptive: halo only needs to cover filter support and 1-pixel colour halo
#if RAISR_FILTER_RADIUS >= 1
#define RAISR_INPUT_HALO RAISR_FILTER_RADIUS
#else
#define RAISR_INPUT_HALO 1
#endif
#endif
#endif  // !RAISR_INPUT_HALO

// ---- Tile dimensions (input tile including halo) ------------------------------------------------------------
#define TILE_WIDTH    (RAISR_GROUP_SIZE_X + 2 * RAISR_INPUT_HALO)
#define TILE_HEIGHT   (RAISR_GROUP_SIZE_Y + 2 * RAISR_INPUT_HALO)
#define TILE_ELEMENTS (TILE_WIDTH * TILE_HEIGHT)

// ---- Thread count per group ---------------------------------------------------------------------------------
#define RAISR_GROUP_THREADS (RAISR_GROUP_SIZE_X * RAISR_GROUP_SIZE_Y)

// ---- Gradient tile dimensions (covers threads + tensor neighbourhood for structure tensor accumulation) ----
// Each thread needs gradients from [threadPos - TENSOR_RADIUS, threadPos + TENSOR_RADIUS].
// The gradient tile is GROUP_SIZE + 2 * TENSOR_RADIUS wide/tall.
#define GRADIENT_WIDTH    (RAISR_GROUP_SIZE_X + 2 * RAISR_TENSOR_RADIUS)
#define GRADIENT_HEIGHT   (RAISR_GROUP_SIZE_Y + 2 * RAISR_TENSOR_RADIUS)
#define GRADIENT_ELEMENTS (GRADIENT_WIDTH * GRADIENT_HEIGHT)

// ---- Shared memory stride (optional bank-conflict padding) -------------------------------------------------
// Add RAISR_SHARED_PADDING extra columns to avoid 32-bank aliasing on TILE_WIDTH that is a multiple of 32.
#ifndef RAISR_SHARED_PADDING
#define RAISR_SHARED_PADDING 0
#endif
#define SHARED_LUMA_STRIDE (TILE_WIDTH + RAISR_SHARED_PADDING)

// ---- Separable 1D Gaussian weights -------------------------------------------------------------------------
// The 2D Gaussian RAISR_GAUSS_WEIGHTS[9] is separable: G(x,y) = k(x) * k(y).
// k = [0.274f, 0.452f, 0.274f] is derived from the 2D kernel column sums.
// Verification: 0.274 * 0.274 = 0.075076 ≈ 0.0751136094 (corners)
//               0.274 * 0.452 = 0.123848 ≈ 0.123841405  (edges)
//               0.452 * 0.452 = 0.204304 ≈ 0.204179958  (centre)
static const float RAISR_GAUSS_1D[3] = { 0.274f, 0.452f, 0.274f };

// ---- Shared color mode selector ----------------------------------------------------------------------------
// Controls how colour data is stored in groupshared memory (G2/G6 variants).
// 0 = YCbCr SoA (default): three separate float arrays for Y, Cb, Cr
// 1 = RGB SoA:              three separate float arrays for R, G, B
// 2 = YCbCr AoS:            one float2 array for Cb/Cr (luma uses SharedLuma from RAISRSharedInput)
#ifndef RAISR_SHARED_COLOR_MODE
#define RAISR_SHARED_COLOR_MODE 0
#endif

// ---- Compile-time static validation ------------------------------------------------------------------------
#if RAISR_SHARED_VARIANT < 0 || RAISR_SHARED_VARIANT > 6
#error "RAISR_SHARED_VARIANT must be in [0, 6]"
#endif
#if RAISR_INPUT_HALO < RAISR_FILTER_RADIUS
#error "RAISR_INPUT_HALO too small: must be >= RAISR_FILTER_RADIUS"
#endif
#if RAISR_HAS_ADAPTIVE_FEATURES && (RAISR_INPUT_HALO < (RAISR_TENSOR_RADIUS + 1))
#error "RAISR_INPUT_HALO too small for adaptive features: must be >= RAISR_TENSOR_RADIUS + 1"
#endif

#endif  // RAISR_SHARED_CONFIG_HLSLI
