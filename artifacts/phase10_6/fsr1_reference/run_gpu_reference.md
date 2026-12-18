# FSR1 GPU Reference Validation Instructions

## Status
BLOCKED: No GPU execution environment available in the agent. FSR1 results are PROVISIONAL.

## Required actions

1. Obtain the official AMD FidelityFX FSR 1 SDK:
   https://github.com/GPUOpen-Effects/FidelityFX-FSR (MIT License)
   Record exact commit hash.

2. Build the reference sample with EASU+RCAS enabled.
   - Shader entry point: ffxFsr1Easu, ffxFsr1Rcas
   - Input: sRGB float32 images (no gamma conversion inside EASU)
   - RCAS sharpness: 0.3 (attenuation = 0.0 means full sharpness in AMD API)
   - RCAS sharpness mapping: AMD `sharpness` parameter 0.3 → attenuation 0.3

3. Run GPU EASU and EASU+RCAS on each fixture image:
   - Fixtures: artifacts/phase10_6/fsr1_reference/*_easu.npy (save as PNG)
   - Naming: <fixture_name>_easu.png, <fixture_name>_rcas.png

4. Run comparison:
   python tools/phase10_6_fsr1_validation.py \
       --output artifacts/phase10_6/fsr1_reference/ \
       --gpu-reference-dir /path/to/gpu_outputs/

5. Expected tolerances:
   - FP32 GPU vs FP32 CPU: max abs error < 1/255 (rounding only)
   - Quantized PNG comparison: max abs error < 2/255

## Why this matters
The Phase 10.5 FSR1 results show PSNR 28.73 dB vs bicubic 30.39 dB on GameIR (−1.7 dB).
If the CPU port has a bug, FSR1's true GPU quality may be different.
Do not use FSR1 as a final baseline until this validation is complete.
