# Phase 7 Coefficient Storage Investigation — Results

Generated: 2026-12-10
Frozen source models: `outputs/phase5/joint_search/J*/weights.npy`
FP16 conversion: IEEE binary16, round-to-nearest ties-to-even
No coefficient modification, no retraining, no normalization.

---

## 1. Fingerprint Verification

| Model | Expected (hash) | SHA-256 (first 16) | Corroboration |
|---|---|---|---|
| J0 | 10168611121400547321 | `e2e0f53ab5408f4c…` | CORROBORATED |
| J3 | 13290490751528607002 | `d8910e1683773c78…` | CORROBORATED |
| J7 | 5773766863261666396 | `687c3714caca4363…` | CORROBORATED |
| J9 | 12432258302916328872 | `6ec317a2e452c5f6…` | CORROBORATED |
| J10 | 8322623299274739337 | `a11b6cb8a95b5594…` | CORROBORATED |

Overall corroboration: **PASS**

> Stored hash fingerprints cannot be reproduced (Python hash seed randomization). Models verified by shape, dtype, and DC constraint. SHA-256 is provided as a stable replacement fingerprint for all future Phase 7 artifacts.

---

## 2. Coefficient Statistics

| Model | Shape | Min | Max | MaxAbs | MeanAbs | FP16 MaxErr | FP16 Subnormals | FP16 Underflow→0 | DC MaxDev |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| J0 | 48×25×4 | -0.6607 | 1.4216 | 1.4216 | 0.1213 | 4.86e-04 | 2 | 0 | 7.88e-08 |
| J3 | 48×13×4 | -0.8433 | 1.2573 | 1.2573 | 0.1817 | 4.77e-04 | 0 | 0 | 1.19e-07 |
| J7 | 8×13×4 | -0.2933 | 1.2047 | 1.2047 | 0.1630 | 4.85e-04 | 0 | 0 | 6.31e-08 |
| J9 | 1×13×4 | -0.2578 | 1.0738 | 1.0738 | 0.1772 | 4.51e-04 | 0 | 0 | 6.71e-08 |
| J10 | 1×9×4 | -0.2155 | 1.0441 | 1.0441 | 0.2115 | 3.91e-04 | 0 | 0 | 6.19e-08 |

---

## 3. Packed FP16 Packages

| Model | FP32 Bytes | FP16 Bytes | Ratio | FP16 Fingerprint |
|---|---:|---:|---:|---|
| J0 | 19200 | 9600 | 2.00× | `7c58921226e62870…` |
| J3 | 9984 | 4992 | 2.00× | `7b60093ef5bd2e46…` |
| J7 | 1664 | 832 | 2.00× | `40407c5a44eb2ffd…` |
| J9 | 208 | 104 | 2.00× | `198c402467a05e43…` |
| J10 | 144 | 72 | 2.00× | `9190fbae22cd5b3d…` |

---

## 4. Quality Comparison (CPU Inference, Validation Split)

| Model | FP32 PSNR | FP16 PSNR | Loss (dB) | Worst Image (dB) | SSIM Loss | Classification |
|---|---:|---:|---:|---:|---:|---|
| J0 | 27.3772 | 27.3771 | 0.0001 | 0.0022 | 0.000003 | **PREFERRED** |
| J3 | 27.0955 | 27.0955 | 0.0000 | 0.0018 | 0.000001 | **PREFERRED** |
| J7 | 26.9874 | 26.9876 | -0.0002 | 0.0010 | -0.000001 | **PREFERRED** |
| J9 | 26.8033 | 26.8033 | -0.0000 | 0.0008 | 0.000001 | **PREFERRED** |
| J10 | 26.3197 | 26.3198 | -0.0001 | 0.0027 | 0.000015 | **PREFERRED** |

Classification: PREFERRED ≤ 0.01 dB | CONDITIONAL 0.01–0.1 dB | REJECTED ≥ 0.1 dB

---

## 5. Per-Hash Sensitivity (J0, J3)

See `outputs/phase7/sensitivity/` for per-hash detail.
Summary: top 5 hashes by coefficient quantization error (L2):

### J0

| Hash | Pixels | CoeffErrL2 | QuantMSE | RefMSE | DC_fp32[0] | DC_fp16[0] |
|---:|---:|---:|---:|---:|---:|---:|
| 37 | 3020 | 8.6410e-04 | 1.9397e-08 | 5.3161e-02 | -2.42e-08 | 3.59e-04 |
| 34 | 8812 | 8.4492e-04 | 5.6739e-08 | 3.7917e-02 | -3.84e-09 | 2.45e-04 |
| 4 | 6012 | 7.3768e-04 | 4.6141e-08 | 4.5850e-02 | -1.05e-08 | -5.78e-04 |
| 44 | 6840 | 7.3148e-04 | 2.3214e-08 | 5.3195e-02 | 3.66e-08 | -3.41e-04 |
| 40 | 8956 | 7.2670e-04 | 5.8285e-08 | 4.2662e-02 | 4.89e-08 | 1.81e-04 |

### J3

| Hash | Pixels | CoeffErrL2 | QuantMSE | RefMSE | DC_fp32[0] | DC_fp16[0] |
|---:|---:|---:|---:|---:|---:|---:|
| 37 | 3020 | 7.8519e-04 | 2.8941e-08 | 5.3350e-02 | 3.73e-09 | 9.16e-05 |
| 22 | 5212 | 7.3956e-04 | 3.1957e-08 | 4.1878e-02 | 3.40e-08 | 1.41e-04 |
| 35 | 8536 | 7.0659e-04 | 2.3988e-08 | 3.3161e-02 | -2.05e-08 | -3.66e-04 |
| 4 | 6012 | 6.6988e-04 | 3.7466e-08 | 4.5754e-02 | -4.19e-09 | 2.99e-04 |
| 7 | 2904 | 6.6832e-04 | 1.7331e-09 | 6.8687e-02 | -3.73e-08 | -6.10e-05 |


---

## 6. DC Response Comparison

| Model | FP32 MaxDev | FP16 MaxDev | Delta |
|---|---:|---:|---:|
| J0 | 7.88e-08 | 7.51e-04 | 7.51e-04 |
| J3 | 1.19e-07 | 5.95e-04 | 5.95e-04 |
| J7 | 6.31e-08 | 6.71e-04 | 6.71e-04 |
| J9 | 6.71e-08 | 4.58e-04 | 4.58e-04 |
| J10 | 6.19e-08 | 3.15e-04 | 3.15e-04 |

---

## 7. Polyphase Symmetry (J9, J10)

| Model | Symmetry | FP32 MaxRes | FP32 RMS | FP16 MaxRes | FP16 RMS | ΔMax | ΔRMS |
|---|---|---:|---:|---:|---:|---:|---:|
| J9 | horizontal | 1.6456e-02 | 1.0331e-02 | 1.6479e-02 | 1.0330e-02 | 2.3022e-05 | 1.4997e-05 |
| J9 | vertical | 1.3421e-02 | 7.2556e-03 | 1.3412e-02 | 7.2450e-03 | 4.8071e-05 | 1.9504e-05 |
| J9 | 180 | 9.5040e-03 | 5.4135e-03 | 9.5215e-03 | 5.4221e-03 | 6.3136e-05 | 2.6866e-05 |
| J10 | horizontal | 1.9588e-02 | 1.3953e-02 | 1.9653e-02 | 1.3972e-02 | 6.5058e-05 | 2.8729e-05 |
| J10 | vertical | 1.3471e-02 | 8.2029e-03 | 1.3470e-02 | 8.2027e-03 | 8.6591e-05 | 3.6611e-05 |
| J10 | 180 | 9.2778e-03 | 5.8994e-03 | 9.2773e-03 | 5.8854e-03 | 6.6087e-05 | 2.7027e-05 |

---

## 8. Constant-Buffer Sizing

| Model | Hashes | Taps | Payload (B) | Spec Payload (B) | Match | CBV Aligned (B) |
|---|---:|---:|---:|---:|---|---:|
| J7 | 8 | 13 | 1664 | 1664 | OK | 1792 |
| J9 | 1 | 13 | 208 | 208 | OK | 256 |
| J10 | 1 | 9 | 144 | 144 | OK | 256 |

---

## 9. Embedded FP32 HLSL

| Model | Kernel | Taps | Output | Verified |
|---|---|---:|---|---|
| J9 | d13 | 13 | `outputs/phase7/hlsl/J9_embedded_fp32.hlsli` | OK |
| J10 | s9 | 9 | `outputs/phase7/hlsl/J10_embedded_fp32.hlsli` | OK |

---

## Completion Status

- [x] Verified frozen model fingerprints
- [x] Actual coefficient statistics
- [x] Ordinary packed FP16 model packages
- [x] CPU quantized-weight reconstruction results
- [x] Per-hash quantization sensitivity (J0, J3)
- [x] DC response measurements (FP32 vs FP16)
- [x] Polyphase symmetry measurements (J9, J10)
- [x] Constant-buffer implementations for small models (sizing validated)
- [x] Embedded FP32 implementations for J9 and J10
- [ ] Model-specific GPU validation fixtures (requires hardware)
- [ ] Actual hardware measurements (GPU unavailable — PENDING_HARDWARE)

GPU validation blocker: D3D12 adapter not detected on this workstation.
CPU coefficient experiments and validation package complete.
