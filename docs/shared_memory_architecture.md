# Shared Memory Architecture

**Generated:** 2026-12-10
**Required by:** phase6.md §54

---

## Section 1: Overview — G0–G6 Variant Registry

| ID | Name | Description |
|---|---|---|
| G0 | direct_load_reference | No groupshared memory. Each thread independently loads its LumaPatch from InputTexture. Baseline for all comparisons. |
| G1 | shared_luma | Cooperative RGB load, luminance conversion, write to `SharedLuma`. All threads then read from tile. One luma barrier. |
| G2 | shared_color_ycbcr | Extends G1. Three shared SoA arrays: `SharedY`, `SharedCb`, `SharedCr`. Chrominance reads from shared tile instead of InputTexture. |
| G3 | shared_gradient | Two cooperative stages: luma load then gradient computation. 10×10 gradient tile for 8×8 group. Reduces redundant Sobel evaluations. |
| G4 | shared_gradient_products | Fuses gradient and product computation in one cooperative stage. Direct 2D tensor aggregation per thread from shared `SharedGxx`, `SharedGxy`, `SharedGyy`. |
| G5 | separable_tensor | Only when Gaussian kernel is separable. Horizontal pass writes `SharedHorizTensor`, then vertical pass. Three cooperative stages. |
| G6 | fused | Post-search selection. Adaptive models: G2+G4 (shared YCbCr + shared gradient products). Non-adaptive models: G2 or G1 only. |

---

## Section 2: Shared Tile Dimensions

### halo=2 (J0, J3, J7, J9)

| Group | Tile Dimensions | Elements | Luma Bytes (FP32) |
|---|---|---|---|
| 8×8 | 12×12 | 144 | 576 B |
| 16×8 | 20×12 | 240 | 960 B |
| 8×16 | 12×20 | 240 | 960 B |
| 16×16 | 20×20 | 400 | 1,600 B |

Tile dimension formula: `(GROUP_X + 2*HALO) × (GROUP_Y + 2*HALO)`

### halo=1 (J10)

| Group | Tile Dimensions | Elements | Luma Bytes (FP32) |
|---|---|---|---|
| 8×8 | 10×10 | 100 | 400 B |
| 16×8 | 18×10 | 180 | 720 B |
| 8×16 | 10×18 | 180 | 720 B |
| 16×16 | 18×18 | 324 | 1,296 B |

---

## Section 3: Shared Memory Allocations

All values are unpadded, 8×8 thread group, halo=2 (12×12 tile, 144 FP32 elements = 576 B per channel).

| Variant | Arrays | Logical Size |
|---|---|---|
| G0 (reference) | None | 0 B |
| G1: Luma | `SharedLuma` | 576 B |
| G2: YCbCr | `SharedY` + `SharedCb` + `SharedCr` | 1,728 B |
| G3: Luma+Gradient | `SharedLuma` + `SharedGx` + `SharedGy` | 1,376 B (tile=576 B, gradient tile 10×10×2=200×4=800 B) |
| G4: Luma+Products | `SharedLuma` + `SharedGxx` + `SharedGxy` + `SharedGyy` | 1,776 B (tile=576 B, products 10×10×3=300×4=1,200 B) |
| G5: Luma+Products+Horiz | G4 arrays + `SharedHorizTensor` | 2,736 B (G4=1,776 B + horiz 8×10×3=240×4=960 B) |

**Note on gradient tile sizing:** For an 8×8 group with halo=2, the gradient evaluation window (3×3 tensor with 1-pixel Sobel neighbors) requires a 10×10 gradient tile (GROUP_X+2 by GROUP_Y+2) to cover all tensor positions for all output threads without additional texture loads.

**Bank conflict note:** Add one-element padding per row (tile_width+1) in HLSL `groupshared` declarations to eliminate 32-bank conflicts in the row direction. Actual allocation rounds up accordingly; logical sizes above are unpadded.

---

## Section 4: G0 Direct-Load Reference

No groupshared memory is allocated. Each thread independently loads its LumaPatch by reading from `InputTexture` using per-thread computed coordinates.

Key properties:
- Patch size: 25 samples (S25/J0), 13 samples (D13/J3,J7,J9), 9 samples (S9/J10)
- Significant texture fetch overlap between adjacent threads (each thread reads up to 25 overlapping samples)
- One early-return before any barrier is safe (no barrier present)
- Used as the baseline G0 for all Phase 5 and Phase 6 comparisons

---

## Section 5: G1 Shared Luminance

**Pipeline:**
1. Cooperative RGB load: each thread loads one or more texels from `InputTexture` using linear strided schedule
2. Luminance conversion: `Y = 0.2126*R + 0.7152*G + 0.0722*B` written to `SharedLuma[tileIndex]`
3. `GroupMemoryBarrierWithGroupSync()` — barrier B1
4. Per-thread gradient + tensor + hash computation reading from `SharedLuma`
5. Filter application

**Benefit:** Eliminates redundant RGB→luma conversion and overlapping texture reads among neighbor threads. Each texel fetched and converted once.

---

## Section 6: G2 Shared Color (YCbCr)

Extends G1 with two additional shared arrays.

**Pipeline:**
1. Cooperative RGB load, convert to YCbCr SoA: write `SharedY[i]`, `SharedCb[i]`, `SharedCr[i]`
2. `GroupMemoryBarrierWithGroupSync()` — barrier B1
3. Per-thread gradient + tensor + hash from `SharedY`
4. Filter application
5. Chrominance reconstruction reads from `SharedCb`/`SharedCr` instead of `InputTexture`

**Benefit over G1:** Avoids second texture sample pass for chrominance reconstruction in color-output modes. Total shared memory: 1,728 B for 8×8 halo=2.

---

## Section 7: G3 Shared Gradient Field

Two cooperative stages, targeting elimination of redundant Sobel evaluations.

**Pipeline:**
1. Cooperative luma load → `SharedLuma` → barrier B1
2. Cooperative gradient computation: each thread computes `Gx[i]`, `Gy[i]` for assigned gradient tile positions → writes `SharedGx`, `SharedGy` → barrier B2
3. Per-thread tensor aggregation reads from shared gradient tile

**10×10 gradient tile:** For 8×8 group with halo=2, the gradient positions needed span (GROUP_X+2)×(GROUP_Y+2) = 10×10 = 100 positions.

**Gradient evaluation reduction:** 64×9 = 576 direct evaluations vs 100 cooperative = 82.6% reduction. See `docs/shared_gradient_optimization.md` §1.

---

## Section 8: G4 Shared Gradient Products

Fuses gradient evaluation and product accumulation in one cooperative stage. Preferred variant for most adaptive models.

**Pipeline:**
1. Cooperative luma load → `SharedLuma` → barrier B1
2. Cooperative gradient+product: each thread writes `SharedGxx[i]`, `SharedGxy[i]`, `SharedGyy[i]` for its assigned positions → barrier B2
3. Per-thread 2D tensor aggregation directly from shared products (no per-thread gradient recompute)

**Advantage over G3:** One fewer intermediate array (`SharedGx`, `SharedGy` replaced by products). Same two-barrier structure. Product accumulation in tensor summation is a simple read+add from shared memory.

---

## Section 9: G5 Separable Tensor Aggregation

Applicable only when the Gaussian smoothing kernel is separable.

**Separability verification:** `RAISR_GAUSS_WEIGHTS[9]` matches the outer product of `[0.274, 0.452, 0.274]` with itself. G5 is MATHEMATICALLY ELIGIBLE. See `docs/shared_gradient_optimization.md` §4.

**Pipeline:**
1. Cooperative luma load → `SharedLuma` → barrier B1
2. Cooperative gradient+product → shared products → barrier B2
3. Horizontal tensor pass: each thread computes partial row sums → `SharedHorizTensor` → barrier B3
4. Vertical tensor pass: each thread reads from `SharedHorizTensor` for final tensor values

**Three barriers.** For the small 3×3 tensor window in Phase 5 models, the extra barrier in G5 versus G4 may exceed the ~25% arithmetic reduction. Measure on hardware before selecting G5 over G4.

---

## Section 10: G6 Fused Pipeline

G6 is not independently defined — it is the post-search optimal combination selected after Stage A–D benchmarks.

**For adaptive models (J0, J3, J7):** G6 = G2 + G4 combined (shared YCbCr + shared gradient products). Full color shared memory with gradient product reuse.

**For non-adaptive models (J9, J10):** G6 = G2 or G1 (no gradient shared memory needed; hash is constant). Gradient computation can be omitted entirely.

G6 is finalized per model after hardware benchmarks confirm the optimal combination. It is recorded as the Phase 6 candidate shader configuration for each model.

---

## Section 11: Feature-Specific Specialization

| Model | Kernel | Hash | Enabled Features | Variants Evaluated | Notes |
|---|---|---|---|---|---|
| J0 | S25 | 48 (8×3×2) | angle, strength, coherence | G0–G6 | Full adaptive |
| J3 | D13 | 48 (8×3×2) | angle, strength, coherence | G0–G6 | Full adaptive, sparse kernel |
| J7 | D13 | 8 (8×1×1) | angle only | G0–G4 | Orientation-only; no coherence/strength allocation |
| J9 | D13 | 1 (1×1×1) | none | G0, G1, G2, G6 | Non-adaptive; no gradient shared memory needed |
| J10 | S9 | 1 (1×1×1) | none | G0, G1, G2, G6 | Non-adaptive, halo=1, 10×10 tile |

For J7, coherence and strength bins are 1 — no coherence or strength computation. G5/G6 adaptive path not evaluated.

For J9 and J10, the hash is always 0 regardless of gradient — gradient computation occurs only to satisfy the API, or can be elided entirely with a specialized non-adaptive shader path.

---

## Section 12: Dense and Sparse Filter Compatibility

| Kernel | Type | Tap count | Offset source |
|---|---|---|---|
| S25 | Dense (5×5) | 25 | Nested loops over [-2,+2]×[-2,+2] |
| D13 | Sparse | 13 | `RAISR_TAP_OFFSETS` constant array |
| S9 | Dense (3×3) | 9 | Nested loops over [-1,+1]×[-1,+1] |

The shared tile must cover all tap positions within the halo radius. For D13 with halo=2, all 13 sparse offsets fall within the [-2,+2] bounding box, so the 12×12 tile (halo=2 for 8×8 group) covers all taps.

When `RAISR_SPARSE=1`, filter application iterates `RAISR_TAP_OFFSETS`. When `RAISR_SPARSE=0`, filter application uses nested loops. The shared-tile read replaces the texture sample in both cases.
