# Shader architecture (Phase 3 prototype)

One compute dispatch (`RAISR.hlsl`, `CSMain`, 8×8 threads, SM 6.2, DXC) per LR pixel. No HR intermediate texture.

1. Load 5×5 LR RGB neighbourhood with clamped integer coordinates (`RAISRInput.hlsli`); BT.601 full-range luma (`RAISRColor.hlsli`).
2. Central-difference gradients with the CPU's double clamp reproduced exactly (`RAISRGradient.hlsli`), 3×3 Gaussian (σ=1) structure tensor (`RAISRStructureTensor.hlsli`).
3. Eigen features → angle/strength/coherence bins → one shared hash `(angle*S+strength)*C+coherence` (`RAISRHash.hlsli`). Thresholds are FP32-rounded constants generated from the export.
4. 25-tap × 4-phase filter from `StructuredBuffer<float4>` row `[hash][tap]` (`RAISRFilter.hlsli`, `mad` accumulation; `RAISR_ACCUM_MAD=0` for plain adds).
5. Chroma: phase-specific bilinear (0.75/0.25, clamped). Output: RGB clipped to [0,1], alpha 1, written to the 2×-size RGBA32F UAV (`RAISROutput.hlsli`).

Build variants (`RAISR_MODE`): 0 production, 1 fixed-hash (hash from a supplied texture, for isolating filtering), 2 debug outputs, 3 both. Probe kernels (`RAISRProbe.hlsl`) test tensor→feature and feature→hash in isolation.
Specialization (bin counts, thresholds, Gaussian weights, luma weights, epsilons) lives in generated `RAISRModelConfig.hlsli`; coefficients are runtime data.
DXIL (production, DXC 1.8.2502): 848 instructions, 25 texture loads, 25 coefficient loads, 100 `fmad`, 3 `sqrt`, 1 native `atan`, 0 `alloca`, 0 loops (`outputs/phase3/shaders/compilation_report.json`). These are DXC disassembly counts, not driver ISA.
