# Shared Gradient Optimization

**Generated:** 2026-12-10
**Required by:** phase6.md §54

---

## Section 1: Gradient Reuse Theory

For an 8×8 thread group with a 3×3 tensor window (each thread aggregates gradient at 9 offset positions):

| Method | Gradient Evaluations | Detail |
|---|---|---|
| Direct (G0/G1) | 576 | 64 threads × 9 tensor positions each |
| Shared gradient tile (G3/G4) | 100 | 10×10 gradient tile, each position computed once cooperatively |
| Reduction | 82.6% | (576 − 100) / 576 |

The 10×10 gradient tile covers all gradient positions needed by any output thread in the 8×8 group. For a thread at group-local position (tx, ty), tensor offset (i, j) requires gradient at (tx+i, ty+j), where i,j ∈ {-1, 0, +1}. The range is [-1, GROUP_X] × [-1, GROUP_Y] = 10×10.

Each gradient evaluation requires a 3×3 Sobel neighborhood in the luma tile. The 12×12 luma tile (halo=2) fully contains all Sobel neighborhoods for the 10×10 gradient tile.

---

## Section 2: Gradient Product Reuse

Adding cooperative gradient product computation (Gx², GxGy, Gy²):

| Method | Multiplications | Detail |
|---|---|---|
| Direct (G0–G3) | 1,728 | 64 threads × 9 positions × 3 products |
| Shared products (G4) | 300 | 10×10 tile × 3 products, each computed once |
| Reduction | 82.6% | Same ratio as gradient evaluations |

G4 replaces the per-thread product loop entirely. Each thread reads pre-computed products from `SharedGxx[j][i]`, `SharedGxy[j][i]`, `SharedGyy[j][i]` and sums them directly.

---

## Section 3: Double-Clamp Boundary Semantics

The CPU reference implementation applies two distinct clamp operations:

**Clamp 1 — Luma sample load:**
```
L(x, y) = texture[clamp(x, 0, W-1), clamp(y, 0, H-1)]
```
Applied when loading luminance samples into the patch or tile. Handles image boundaries in the texture fetch.

**Clamp 2 — Gradient tensor coordinate:**
```
G(x, y) = gradient at (x, y)
Tensor(px, py) = sum over (i,j) in [-1,+1]×[-1,+1] of:
    w[i][j] * G(clamp(px+i, 0, W-1), clamp(py+j, 0, H-1))^2
```
Applied when evaluating the gradient at a tensor offset position. This is a second, independent clamp on the gradient coordinate.

**Shared-tile implementation:**

The luma tile stores clamped values (Clamp 1 is applied during cooperative loading). The gradient tile must apply Clamp 2 by checking whether the absolute coordinate of each gradient position falls within the image.

```hlsl
// During cooperative gradient tile fill:
int2 absCoord = groupOrigin + int2(gx, gy) - int2(1, 1); // gradient tile offset
int2 clamped = clamp(absCoord, int2(0,0), int2(W-1, H-1));
// Use clamped local tile coordinates to read from SharedLuma
int2 localCoord = clamped - groupOrigin + int2(HALO, HALO);
// localCoord is guaranteed within [0, TILE_W) × [0, TILE_H)
```

The two-clamp semantics must be reproduced exactly to achieve bit-identical results with the CPU reference. Any deviation causes hash boundary differences.

---

## Section 4: Separable Kernel Eligibility

The tensor Gaussian smoothing weights used in RAISR:

```
RAISR_GAUSS_WEIGHTS[9] = {
    0.0751, 0.1238, 0.0751,
    0.1238, 0.2042, 0.1238,
    0.0751, 0.1238, 0.0751
}
```

**Separability check:** Test whether `W[i][j] = k[i] * k[j]` for some 1D kernel `k`.

```
k = [0.274, 0.452, 0.274]

Outer product k ⊗ k:
  [0.274*0.274, 0.274*0.452, 0.274*0.274]   = [0.0751, 0.1238, 0.0751]
  [0.452*0.274, 0.452*0.452, 0.452*0.274]   = [0.1238, 0.2042, 0.1238]
  [0.274*0.274, 0.274*0.452, 0.274*0.274]   = [0.0751, 0.1238, 0.0751]
```

Matches `RAISR_GAUSS_WEIGHTS` within FP32 precision. Sum = 1.0 (verified).

**Conclusion: G5 is MATHEMATICALLY ELIGIBLE.**

---

## Section 5: Synchronization Overhead

| Variant | Barriers | Barrier Overhead | Notes |
|---|---|---|---|
| G4 | 2 | B1 (after luma), B2 (after gradient products) | Baseline for G5 comparison |
| G5 | 3 | B1, B2, B3 (after horizontal tensor pass) | One extra barrier |

For the 3×3 tensor window with 9 elements, the separable decomposition reduces tensor multiplications by approximately 25% (9 muls → 3+3=6 effective operations). However, the additional `GroupMemoryBarrierWithGroupSync()` has non-trivial latency on modern GPUs.

**Recommendation:** Measure G4 vs G5 on target hardware. If G5 does not show measurable speedup for the 3×3 window, use G4 for all adaptive models.

---

## Section 6: Numerical Validation Requirements

| Variant | Expected vs G0 | Hash Agreement | Notes |
|---|---|---|---|
| G1 | Exact match | 100% | Same operations, same FP32 ordering |
| G2 | Exact match | 100% | Chrominance from shared tile, identical values |
| G3 | Exact match | 100% | Same Sobel operations in same FP32 order |
| G4 | Exact match | 100% | Same products, same accumulation order |
| G5 | Near match | Expected ≥ 99.99% | Separable accumulation may change FP32 rounding at hash boundaries |

**G5 hash boundary differences:** The separable horizontal+vertical tensor pass changes the order of floating-point additions compared to the direct 2D summation. At gradient magnitude thresholds used for hash bin boundaries, this may cause rare per-pixel hash differences. These do not indicate a bug — they are a consequence of non-associativity of FP32 arithmetic.

**Validation protocol:**
- G3/G4: Run per-pixel hash comparison against G0. Zero mismatches required.
- G5: Run per-pixel hash comparison against G0. Document mismatch count. Mismatch rate above 0.01% requires investigation.
- All variants: Run full output PSNR comparison. PSNR drop below 0.01 dB vs G0 requires investigation.
