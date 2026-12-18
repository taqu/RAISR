# Phase 10 Report — Full-Dataset Training and Native-Content Evaluation

## Summary

Phase 10 retrained all five RAISR V3 polyphase models (J0, J3, J7, J9, J10) on a large
mixed dataset comprising GameIR rendered content, Open Images, and PD12M photographs
(7,257 training images under bicubic_aa degradation), then evaluated quality against
both synthetic degradation (D0) and native GameIR rendering pairs (D1).

A domain gap of −0.55 dB vs bilinear was discovered on D1. A GameIR-native specialization
experiment (§8.6) resolved this: models retrained on 2,467 native LR/HR pairs exceed
bilinear by +0.07–0.17 dB on the same held-out test set.

**Primary conclusions:**

- R1 models beat bicubic by +1.5 dB (J0) on D0. J3-R1 is within quality budget of J0-R1
  at −0.146 dB, making D13 sparse the recommended production kernel.
- R1 models have a training-domain mismatch on D1 (−0.55 dB vs bilinear). Native-trained
  D1 variants close the gap and exceed bilinear by +0.17 dB (J3) / +0.07 dB (J9).
- Stage 10.7 (P4_range suppression evaluation on natural images) and Stages 10.8–10.11
  (HDR, texture format, GPU validation, benchmarking) remain.

---

## Dataset

### D0 — Bicubic-AA Degradation Track

| Split  | Images | Sources |
|--------|--------|---------|
| Train  | 7,257  | GameIR (rendered), Open Images, PD12M |
| Val    | 852    | Same distribution, held-out |
| Test   | 900    | Same distribution, held-out |

All LR images synthesized via bicubic_aa downsampling at 2× factor.

### D1 — Native GameIR Rendering Pairs

| Split  | Images | Note |
|--------|--------|------|
| Val    | 245    | Native LR/HR rendering pairs (`explicit_pair`) |
| Test   | 299    | Native LR/HR rendering pairs, held-out |

D1 uses actual rendered LR frames (not synthesized) from 14 GameIR scenes across 15
sequences. Scenes overlap between val and test; splits are frame-disjoint within each
sequence.

---

## Models Trained

### R1 — Full Dataset (D0 degradation)

| ID     | Kernel | Hashes | Taps | Config |
|--------|--------|--------|------|--------|
| J0-R1  | S25 dense   | 48 (8×3×2) | 25 | `phase10_j0_r1.toml` |
| J3-R1  | D13 sparse  | 48 (8×3×2) | 13 | projected from J0-R1 acc |
| J7-R1  | D13 sparse  |  8 (8×1×1) | 13 | `phase10_j7_r1.toml` → project |
| J9-R1  | D13 sparse  |  1 (1×1×1) | 13 | `phase10_j9_r1.toml` → project |
| J10-R1 | S9 dense    |  1 (1×1×1) |  9 | `phase10_j10_r1.toml` |

All five models share identical hash feature parameters (LR domain, Sobel/central-difference
gradient, calibrated Phase 5 thresholds). J3 reuses the J0 accumulator; projection to D13
costs no additional scan.

### D1 — GameIR-Native Specialization (§8.6)

| ID     | Kernel | Hashes | Training data |
|--------|--------|--------|---------------|
| J3-D1  | D13 sparse | 48 | 2,467 native LR/HR pairs (train split) |
| J9-D1  | D13 sparse |  1 | same |

Both use `explicit_pair` degradation; LR loaded directly from disk rather than synthesized.
J3-D1 and J9-D1 are domain-specialized variants, not intended to replace R1 on D0.

---

## Results

### D0 Evaluation (bicubic_aa synthetic degradation)

852 val images, 900 test images, border 8 px, 1,000 bootstrap iterations.
Reference model: V3_j0_r1.

| Model | Val PSNR | Val SSIM | Test PSNR | Test SSIM |
|-------|----------|----------|-----------|-----------|
| bilinear | 33.475 | 0.9143 | 33.770 | 0.9202 |
| bicubic  | 34.769 | 0.9316 | 35.108 | 0.9370 |
| J0-R1    | **36.282** | **0.9482** | **36.645** | **0.9529** |
| J3-R1    | 36.137 | 0.9473 | 36.498 | 0.9520 |
| J7-R1    | 36.068 | 0.9466 | 36.432 | 0.9513 |
| J9-R1    | 36.000 | 0.9461 | 36.365 | 0.9508 |
| J10-R1   | 35.375 | 0.9426 | 35.709 | 0.9473 |

**Paired differences vs J0-R1 (validation):**

| Model | dPSNR | 95 % CI | Status |
|-------|-------|---------|--------|
| bilinear | −2.808 | [−2.890, −2.724] | outside_budget |
| bicubic  | −1.514 | [−1.557, −1.471] | outside_budget |
| J3-R1    | −0.146 | [−0.157, −0.136] | **validated_within_budget** |
| J7-R1    | −0.214 | [−0.227, −0.202] | outside_budget |
| J9-R1    | −0.283 | [−0.301, −0.266] | outside_budget |
| J10-R1   | −0.908 | [−0.950, −0.868] | outside_budget |

J3-R1 is the only model that passes the −0.20 dB provisional budget vs J0-R1.
J7-R1 misses by 7 mB (0.214 vs 0.200); SSIM is within budget.

### D1 Evaluation — R1 models (bicubic_aa-trained on native pairs)

245 val images, 299 test images. Reference: V3_j0_r1.

| Model | Val PSNR | Test PSNR | vs bilinear (val) |
|-------|----------|-----------|-------------------|
| bilinear | 30.560 | 30.438 | — |
| bicubic  | 30.553 | 30.436 | −0.007 |
| J0-R1    | 30.007 | 29.889 | **−0.553** |
| J3-R1    | 30.046 | 29.928 | **−0.514** |
| J9-R1    | 30.004 | 29.886 | **−0.556** |
| J10-R1   | 30.107 | 29.984 | −0.453 |

All R1 models score below bilinear on D1. Root cause: the bicubic_aa training distribution
does not match the rendering pipeline that produced the native LR frames. The filter
over-sharpens edges and introduces boundary artifacts (boundary_err: 0.0124 vs 0.0099
for bilinear). This is a training domain mismatch, not a model capacity issue.

### D1 Evaluation — Native-Trained Models vs R1

245 val images, 299 test images. Reference: V3_j3_r1.

| Model | Val PSNR | Test PSNR | vs bilinear (val) |
|-------|----------|-----------|-------------------|
| bilinear | 30.560 | 30.438 | — |
| bicubic  | 30.553 | 30.436 | −0.007 |
| J3-R1    | 30.046 | 29.928 | −0.514 |
| J9-R1    | 30.004 | 29.886 | −0.556 |
| **J3-D1** | **30.731** | **30.631** | **+0.171** |
| **J9-D1** | **30.627** | **30.517** | **+0.067** |

**Paired differences vs J3-R1 (validation):**

| Model | dPSNR | 95 % CI | Status |
|-------|-------|---------|--------|
| bilinear | +0.514 | [+0.483, +0.548] | validated_within_budget |
| bicubic  | +0.507 | [+0.486, +0.531] | validated_within_budget |
| J9-R1    | −0.042 | [−0.045, −0.039] | validated_within_budget |
| J3-D1    | +0.685 | [+0.658, +0.714] | validated_within_budget |
| J9-D1    | +0.581 | [+0.555, +0.609] | validated_within_budget |

Native training recovers the full domain gap (+0.69 dB vs J3-R1) and exceeds bilinear
by +0.17 dB (J3-D1). Edge RMSE falls from 0.0718 to 0.0664 (matches bilinear's 0.0679),
confirming the over-sharpening is eliminated.

---

## Key Findings

### F1 — J3 is the production-recommended kernel

J3-R1 (D13 sparse, 48 hashes) passes the quality budget vs J0-R1 on D0 (−0.146 dB),
uses 13/25 taps per pixel, and is the only sub-J0 model within budget. J0-R1 provides
the absolute ceiling; J3-R1 is preferred when throughput matters.

### F2 — J9 and J10 trade quality for minimal state

J9-R1 (D13, 1 hash) is non-adaptive: same filter for all patches. It sits 0.283 dB below
J0-R1 but 1.23 dB above bicubic. J10-R1 (S9, 1 hash) uses a 3×3 kernel; it is +0.60 dB
above bicubic but −0.91 dB below J0-R1. Both remain useful as low-cost fallbacks.

### F3 — Domain mismatch is the primary D1 failure mode

The R1 models were trained exclusively on bicubic_aa degradation. The GameIR native
rendering pipeline produces a different aliasing and blur profile. The filter amplifies
the wrong signal and produces visible ringing on clean edges. This is not correctable
by artifact suppression alone.

### F4 — Native specialization resolves D1

Retraining J3 and J9 on 2,467 native LR/HR pairs (training split, same scenes as val/test
but disjoint frames) closes the gap completely. J3-D1 beats bilinear by +0.17 dB on the
held-out test set, with boundary_err (0.0106) now matching bilinear (0.0106).

### F5 — Adaptive hashing remains beneficial on native content

J3-D1 (+0.17 dB over bilinear) outperforms J9-D1 (+0.07 dB) by 0.10 dB on D1 test,
confirming that the 48-hash angle/strength/coherence classification generalizes to
native rendering content.

---

## Accumulation Statistics

| Model | Dataset | Images | Samples | Rejected | Time (s) |
|-------|---------|--------|---------|----------|----------|
| J0-R1 | D0 train | 7,257 | — | — | — |
| J3-R1 | D0 train | 7,257 | (shared acc) | — | — |
| J7-R1 | D0 train | 7,257 | — | — | — |
| J9-R1 | D0 train | 7,257 | — | — | — |
| J10-R1 | D0 train | 7,257 | — | — | — |
| J3-D1 | D1 train | 2,467 | 1,688,651,632 | 16,538,768 | 2,611 |
| J9-D1 | D1 train | 2,467 | 1,688,651,632 | 16,538,768 | 2,497 |

Rejection rate: ~0.97% (margin and boundary exclusions).

---

## Model Inventory

All models available at `outputs/phase10/`:

| File | Format | Shape | Sparse |
|------|--------|-------|--------|
| `polyphase_npz/j0_r1.npz`  | polyphase .npz | (48, 25, 4) | no |
| `polyphase_npz/j3_r1.npz`  | polyphase .npz | (48, 13, 4) | yes (D13) |
| `polyphase_npz/j7_r1.npz`  | polyphase .npz | (8,  13, 4) | yes (D13) |
| `polyphase_npz/j9_r1.npz`  | polyphase .npz | (1,  13, 4) | yes (D13) |
| `polyphase_npz/j10_r1.npz` | polyphase .npz | (1,   9, 4) | no |
| `polyphase_npz/j3_d1.npz`  | polyphase .npz | (48, 13, 4) | yes (D13) |
| `polyphase_npz/j9_d1.npz`  | polyphase .npz | (1,  13, 4) | yes (D13) |

Runtime exports (metadata.json + weights_fp32.bin) at `outputs/phase10/runtime_models/`.

---

## Pending Stages

| Stage | Description | Status |
|-------|-------------|--------|
| 10.7  | P4_range artifact suppression evaluation on D0/D1 natural images | pending |
| 10.8  | Floating-point output / HDR semantics (PreserveRange, ClampLDR, UNORMConversion) | pending |
| 10.9  | Texture format finalization (RGBA16F confirmed from Phase 9; audit D3D12 format support) | pending |
| 10.10 | GPU numerical validation (all 7 models including D1 variants) | pending |
| 10.11 | Final performance benchmarking | pending |
| §8.6  | D1 models done; consider J0-D1 if D1 becomes a primary deployment target | done (J3, J9) |

---

## Deferred Decisions

**Production model selection**: J3-R1 for D0 content, J3-D1 for native-rendering targets.
Deployment pipeline should select the appropriate model based on content origin, or expose
both as named presets.

**D1 model for other architectures**: J7-D1 and J0-D1 were not trained. If J3-D1 becomes
the primary D1 model, J0-D1 would provide a quality ceiling for comparison.

**P4_range on D1**: Not evaluated. Given that D1-native models already resolve the domain
gap by reconstruction quality, suppression tuning is lower priority. It remains relevant
for reducing ringing on the R1 models when native retraining is not available.
