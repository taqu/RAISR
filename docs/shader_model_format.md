# Shader model format

Input is the Phase 2 FP32 export: `metadata.json` + `weights_fp32.bin` (little-endian float32, layout `[hash][tap][phase]`, tap row-major 5×5, phase = py*2+px; 48×25×4 = 4800 floats = 19200 B).

`tools/generate_shader_config.py` validates strictly (variant V3, scale 2, LR domain, central difference, clamp boundary, BT.601, hash layout, halo, size, SHA-256, finiteness, increasing thresholds) and emits `RAISRModelConfig.hlsli` + `shader_config.json` with a specialization fingerprint. Coefficients do not enter the fingerprint; thresholds/bins do.
The C++ loader (`runtime/`) repeats the checks, rejects truncated/bit-flipped/incompatible models, and refuses a model whose specialization differs from the compiled shader (harness exit code 12).
Packing on the GPU: one `float4` (the 4 phases) per `[hash][tap]`, 1200 elements.
