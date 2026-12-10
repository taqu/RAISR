# Thread Group Optimization

**Generated:** 2026-12-10
**Required by:** phase6.md §54

---

## Section 1: Primary Test Set

The primary thread group test set for Phase 6 is:

| Config | GROUP_X | GROUP_Y | Threads | Primary |
|---|---|---|---|---|
| 8×8 | 8 | 8 | 64 | Yes (baseline) |
| 16×8 | 16 | 8 | 128 | Yes |
| 8×16 | 8 | 16 | 128 | Yes |
| 16×16 | 16 | 16 | 256 | Yes |

The 8×8 configuration is the baseline for all relative comparisons. All other configurations are compared to 8×8 G0 (direct-load reference).

---

## Section 2: Halo Efficiency Table

**Halo efficiency** measures the fraction of loaded tile elements that map to output pixels (not halo). Lower halo overhead = more efficient use of shared memory loads.

Halo overhead ratio = `(TILE_ELEMENTS - GROUP_THREADS) / TILE_ELEMENTS`

### halo=2 (J0, J3, J7, J9)

Tile dimensions: (GROUP_X + 4) × (GROUP_Y + 4)

| Group | Threads | Tile | Samples/Thread | Luma Bytes | Halo Elements | Overhead % |
|---|---|---|---|---|---|---|
| 8×8 | 64 | 12×12 | 2.25 | 576 B | 80 | 55.6% |
| 16×8 | 128 | 20×12 | 1.875 | 960 B | 112 | 46.7% |
| 8×16 | 128 | 12×20 | 1.875 | 960 B | 112 | 46.7% |
| 16×16 | 256 | 20×20 | 1.5625 | 1,600 B | 144 | 36.0% |

### halo=1 (J10)

Tile dimensions: (GROUP_X + 2) × (GROUP_Y + 2)

| Group | Threads | Tile | Samples/Thread | Luma Bytes | Halo Elements | Overhead % |
|---|---|---|---|---|---|---|
| 8×8 | 64 | 10×10 | 1.5625 | 400 B | 36 | 36.0% |
| 16×8 | 128 | 18×10 | 1.40625 | 720 B | 52 | 28.9% |
| 8×16 | 128 | 10×18 | 1.40625 | 720 B | 52 | 28.9% |
| 16×16 | 256 | 18×18 | 1.265625 | 1,296 B | 68 | 20.9% |

**Observation:** Larger thread groups have lower halo overhead percentage but require more total shared memory per group. This trades occupancy (available wavefronts) against halo efficiency.

---

## Section 3: Theoretical Considerations

**Larger thread groups (e.g., 16×16 vs 8×8):**

- Lower halo overhead ratio (fewer redundant loads as a percentage of total work)
- Higher total shared memory per group (1,600 B vs 576 B luma for halo=2)
- Lower occupancy: GPU occupancy is limited by shared memory per SM. More shared memory per group → fewer concurrent groups per SM → fewer available wavefronts for latency hiding
- Larger synchronization scope: `GroupMemoryBarrierWithGroupSync()` requires all 256 threads to reach the barrier before any can proceed (vs 64 threads for 8×8)
- Better spatial cache locality: larger groups process a larger contiguous region, improving L1/L2 spatial cache reuse

**Smaller thread groups (e.g., 8×8):**

- Higher halo overhead ratio
- Lower shared memory per group → higher occupancy → better latency hiding
- Smaller synchronization scope → lower barrier cost
- More dispatch calls for same image area

**Expected crossover:** Dependent on the memory bandwidth and compute ratio of the target GPU (RTX 4060 Ti). For bandwidth-bound kernels, 16×16 may win. For compute-bound kernels with high register pressure, 8×8 may win. Measure on hardware.

---

## Section 4: Measurement Plan

After Stage A–D variant selection:

1. Select the best variant per model from Stage A–D results (expected to be G4 for adaptive, G2 or G1 for non-adaptive)
2. For each shortlisted (model, variant) pair, benchmark all four thread group sizes in the primary test set
3. Each benchmark run: 100 warmup iterations, 500 measured iterations, 3 repetitions
4. Report: median throughput (MPixels/s), p95 latency, relative speedup vs 8×8 G0
5. Record: shared memory per group, occupancy estimate, shader register count from DXC reflection

**Decision criterion:** Select the thread group size that maximizes median throughput while maintaining PSNR ≥ PSNR(G0) − 0.01 dB.

---

## Section 5: Per-Model Configuration Status

All thread group search results are PENDING_HARDWARE.

| Model | Kernel | Halo | Preferred Variant (expected) | Thread Group Search Status |
|---|---|---|---|---|
| J0 | S25 | 2 | G4 (adaptive) | PENDING_HARDWARE |
| J3 | D13 | 2 | G4 (adaptive) | PENDING_HARDWARE |
| J7 | D13 | 2 | G4 (orientation-only) | PENDING_HARDWARE |
| J9 | D13 | 2 | G2 (non-adaptive) | PENDING_HARDWARE |
| J10 | S9 | 1 | G2 (non-adaptive) | PENDING_HARDWARE |

Final thread group selections will be recorded in `outputs/phase6/gpu_run/thread_group_results.json` after hardware validation.
