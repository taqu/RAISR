# Phase 3 — HLSL Compute Shader Reference Prototype

## 1. Objective

Implement a numerically validated HLSL compute shader prototype of the GPU-oriented RAISR architecture selected during Phase 2.

The primary implementation target is the reduced-hash V3 architecture:

- Direct LR-domain polyphase filtering.
- 5×5 LR filter.
- 3×3 LR structure tensor window.
- One shared feature hash per LR pixel.
- Four phase-specific HR output pixels.
- 8 angle bins.
- 3 strength bins.
- 2 coherence bins.
- FP32 filter coefficients.
- FP32 shader arithmetic and accumulation.
- No materialized initially upscaled HR luminance image in the raw inference path.

The primary objective of Phase 3 is **CPU-to-GPU numerical correctness and architectural feasibility**, rather than final GPU performance optimization.

Establish a trustworthy HLSL implementation that can be used as the baseline for subsequent optimization phases.

Do not introduce multiple numerical or architectural approximations simultaneously.

## 2. Phase 2 Findings and Project Status

Review the following documents before implementation:

- `docs/phase0_report.md`
- `docs/phase1_report.md`
- `docs/phase2_report.md`
- `docs/phase3_recommendation.md`

The Phase 2 recommendation is provisional.

Production-candidate approval remains blocked because no natural-image dataset was available during Phase 2.

The reported quality evidence was obtained from a procedural synthetic dataset containing:

| Split | Images |
|---|---:|
| Training | 338 |
| Validation | 78 |
| Test | 104 |
| Total | 520 |

The reported paired comparisons used 10,000 bootstrap iterations.

### 2.1 Reported Candidate Results

| Profile | Configuration | ΔPSNR | ΔSSIM |
|---|---|---:|---:|
| V1 Safe | Exact 7×7 LR conversion | +0.000 dB | +0.0000 |
| V2 Quality | 5×5, HR features, per-phase hash, prior 1e-3 | +0.272 dB | +0.0079 |
| V3 Preferred | 5×5, 3×3 LR window, 8×3×2 hash, prior 1e-3 | +0.366 dB | +0.0126 |
| V3 Alternative | 12×3×2 hash | +0.268 dB | +0.0115 |
| V3 Full Hash | 24×3×3, Phase 0 thresholds, prior 1e-3 | +0.127 dB | +0.0091 |
| Phase 1 V3 | Quantile thresholds, unregularized | −0.521 dB | −0.0083 |
| V5 | LR tensor interpolation per phase | +0.122 dB | +0.0077 |

The preferred V3 configuration achieved a reported paired PSNR confidence interval of approximately:

```text
+0.164 dB to +0.572 dB
```

These results apply only to the evaluated synthetic dataset.

### 2.2 Important Experimental Limitations

The V0 reference was trained using an unregularized 864-filter configuration.

The preferred V2 and V3 models were regularized toward bilinear interpolation.

Therefore, part of their reported improvement may result from regularization rather than architectural superiority.

A regularized V0 comparison was not performed.

Do not claim that V3 has established superior general-purpose image quality.

The following items also remain unresolved:

- Natural-image validation.
- Linux execution validation.
- Full statistical power for small quality differences.
- Conditional-coherence hashing.
- Cross-block phase consistency optimization.

Do not expand Phase 3 into an investigation of all remaining Phase 2 issues.

Record these limitations and preserve the production approval gate.

### 2.3 Phase 3 Authorization

Phase 3 is authorized as a reference prototype implementation only.

The following activities are permitted:

- HLSL implementation.
- Shader compilation.
- GPU numerical validation.
- Minimal Direct3D 12 execution infrastructure.
- Preliminary GPU timing measurements.
- CPU/GPU output comparison.

Production integration, distribution, and production-quality claims remain prohibited until the required natural-image validation has been completed.

## 3. Scope

### 3.1 In Scope

- HLSL compute shader implementation of V3.
- FP32 model coefficient loading.
- Model metadata validation.
- Shader constant generation.
- LR luminance extraction.
- LR gradient computation.
- Structure tensor computation.
- Analytical eigenvalue computation.
- Angle, strength, and coherence calculation.
- Feature hash quantization.
- Shared feature hashing.
- Four-phase polyphase filtering.
- Bilinear chrominance reconstruction.
- Explicit image boundary handling.
- Single-dispatch raw inference.
- Shader diagnostic outputs.
- Shader compilation using DXC.
- Minimal Direct3D 12 validation harness.
- CPU/GPU numerical comparison.
- Golden fixture validation.
- Preliminary GPU timestamp measurements.
- Shader documentation.

### 3.2 Out of Scope

Do not implement the following as production features during Phase 3:

- Full Direct3D 12 sample application.
- Production rendering SDK.
- Unity or Unreal Engine integration.
- Vulkan integration.
- DirectML integration.
- FP16 coefficient packing.
- FP16 arithmetic.
- Integer quantization.
- Groupshared memory optimization.
- Wave intrinsic optimization.
- Approximate angle computation.
- Simplified coherence calculation.
- Filter symmetry compression.
- Dynamic hash blending.
- Neighborhood clamping.
- Census blending on the GPU.
- Iterative back projection on the GPU.
- Temporal reconstruction.
- Arbitrary scaling ratios.
- HDR processing.
- Additional model training algorithms.

These features remain assigned to later development phases.

## 4. Primary Target Configuration

Use the following configuration as the initial HLSL prototype target.

| Parameter | Value |
|---|---|
| Algorithm variant | V3 |
| Upscale factor | 2 |
| Filter domain | LR |
| Feature domain | LR |
| Filter size | 5×5 |
| Filter radius | 2 |
| Filter taps | 25 |
| Gradient operator | Existing validated centered difference |
| Structure tensor window | 3×3 |
| Angle bins | 8 |
| Strength bins | 3 |
| Coherence bins | 2 |
| Shared hash buckets | 48 |
| Output phases | 4 |
| Phase-specific filters | 192 |
| Total coefficients | 4,800 |
| Coefficient layout | Hash, tap, phase |
| Coefficient storage | FP32 |
| Shader arithmetic | FP32 |
| Accumulation | FP32 |
| Training solver | Bilinear-prior regularization |
| Reported prior strength | 1e-3 |
| Required LR halo | 2 |
| Initial thread group | 8×8×1 |
| Output pixels per thread | 4 |
| Boundary handling | Match exported model |
| Color representation | Match exported model |

The exported Phase 2 model metadata is authoritative.

If the actual exported model differs from this table, investigate and document the discrepancy before implementation.

Do not silently modify the trained model to match this document.

### 4.1 Model Storage

The preferred configuration contains:

```text
48 hash buckets
× 25 taps
× 4 output phases
= 4,800 coefficients
```

FP32 coefficient storage:

```text
4,800 × 4 bytes
= 19,200 bytes
= 18.75 KiB
```

The future FP16 storage requirement is:

```text
4,800 × 2 bytes
= 9,600 bytes
= 9.375 KiB
```

FP16 storage is a theoretical future optimization and must not replace the FP32 reference implementation.

## 5. Initial Repository and Model Audit

Before writing shader code:

1. Execute the existing Python test suites.
2. Review the Phase 2 experiment reports.
3. Identify the exact preferred V3 model.
4. Verify the model fingerprint.
5. Inspect exported model metadata.
6. Inspect the FP32 coefficient binary.
7. Verify coefficient dimensions and byte ordering.
8. Verify feature thresholds.
9. Verify Gaussian weights.
10. Verify gradient definitions.
11. Verify feature normalization.
12. Verify flat-region and isotropic-region handling.
13. Verify color conversion constants.
14. Verify pixel-center conventions.
15. Verify boundary handling.
16. Inspect the available golden fixtures.

The expected Phase 2 export directory is:

```text
outputs/phase2/export/<model>/
├── weights_fp32.bin
├── metadata.json
└── export_check.json
```

The expected golden fixture directory is:

```text
tests/fixtures/phase2_golden/
```

Do not assume that these files contain every required intermediate value.

Identify missing validation artifacts and extend the CPU fixture generator where necessary.

Create:

```text
docs/phase3_initial_audit.md
```

Record:

- Actual model identifiers.
- Actual model fingerprints.
- Exported configuration.
- Available fixtures.
- Missing fixtures.
- Existing test results.
- Build environment.
- Unresolved issues.

## 6. Development Environment

Use the following technologies:

- HLSL.
- DirectX Shader Compiler (DXC).
- Shader Model 6.2.
- Direct3D 12.
- C++20 for the minimal validation harness.
- CMake.
- Python and the existing `uv` environment for fixture generation and numerical analysis.

Use Windows as the initial GPU execution platform.

Do not require CUDA or vendor-specific shader extensions.

The shader implementation must not depend on NVIDIA-specific functionality.

Where practical, keep algorithmic shader code independent of Direct3D-specific host integration details to simplify future Vulkan support.

Linux CPU validation and Windows GPU validation must be reported separately.

## 7. Repository Structure

Extend the existing repository using the following proposed structure:

```text
RAISR/
├── CMakeLists.txt
├── CMakePresets.json
├── configs/
│   └── phase3/
├── shaders/
│   ├── RAISR.hlsl
│   ├── RAISRCommon.hlsli
│   ├── RAISRConfig.hlsli
│   ├── RAISRColor.hlsli
│   ├── RAISRInput.hlsli
│   ├── RAISRGradient.hlsli
│   ├── RAISRStructureTensor.hlsli
│   ├── RAISRHash.hlsli
│   ├── RAISRFilter.hlsli
│   ├── RAISROutput.hlsli
│   ├── RAISRDebug.hlsli
│   └── generated/
│       └── RAISRModelConfig.hlsli
├── runtime/
│   ├── include/
│   │   └── raisr/
│   │       ├── Model.h
│   │       ├── ModelMetadata.h
│   │       └── ShaderParameters.h
│   └── src/
│       ├── Model.cpp
│       └── ModelMetadata.cpp
├── tests/
│   ├── ...
│   ├── gpu/
│   │   ├── CMakeLists.txt
│   │   ├── main.cpp
│   │   ├── D3D12Context.cpp
│   │   ├── D3D12Context.h
│   │   ├── GpuResources.cpp
│   │   ├── GpuReadback.cpp
│   │   └── GpuValidation.cpp
│   └── fixtures/
│       ├── phase2_golden/
│       └── phase3_golden/
├── tools/
│   ├── generate_shader_config.py
│   ├── generate_gpu_fixtures.py
│   ├── compare_gpu_reference.py
│   └── inspect_shader.py
├── benchmarks/
│   └── benchmark_gpu_reference.py
├── docs/
│   ├── phase3_initial_audit.md
│   ├── shader_architecture.md
│   ├── shader_model_format.md
│   ├── shader_integration.md
│   ├── shader_numerical_validation.md
│   └── phase3_report.md
└── outputs/
    └── phase3/
```

Adapt this structure to the actual repository.

Avoid duplicating existing model serialization and validation functionality.

Do not remove the Phase 0, Phase 1, or Phase 2 CPU implementations.

## 8. Model Loading and Validation

Implement a minimal C++ model loader for Phase 2 FP32 runtime model exports.

The loader must read:

```text
metadata.json
weights_fp32.bin
```

The loader must not require Python at runtime.

### 8.1 Required Metadata

The runtime must obtain or verify:

- Model format version.
- Algorithm identifier.
- Model fingerprint.
- Filter domain.
- Feature domain.
- Upscaling factor.
- Filter size.
- Filter radius.
- Filter tap count.
- Hash dimensions.
- Hash granularity.
- Phase count.
- Phase ordering.
- Coefficient layout.
- Coefficient precision.
- Strength thresholds.
- Coherence thresholds.
- Gradient operator.
- Structure tensor window.
- Gaussian weights.
- Strength definition.
- Coherence definition.
- Flat-region handling.
- Coordinate convention.
- Boundary handling.
- Color conversion constants.
- Output range policy.

Training-only information, including the bilinear-prior regularization strength, should be retained as provenance metadata but does not require runtime shader arithmetic.

### 8.2 Binary Validation

For the preferred model:

```text
Expected coefficient count = 4,800
Expected binary size       = 19,200 bytes
```

Validate:

- File size.
- Expected coefficient count.
- Byte order.
- FP32 representation.
- Finite coefficient values.
- Coefficient layout.
- Model configuration compatibility.
- Model fingerprint or checksum.

Reject truncated, incompatible, or corrupted model files.

Do not silently substitute another filter bank.

### 8.3 Model Configuration Compatibility

The initial shader only needs to support the preferred V3 architecture.

However, it should also support compile-time specialization of:

```text
ANGLE_BINS
STRENGTH_BINS
COHERENCE_BINS
FILTER_SIZE
TENSOR_WINDOW_SIZE
```

At minimum, verify that the three Phase 2 V3 hash configurations can be represented:

```text
8 × 3 × 2
12 × 3 × 2
24 × 3 × 3
```

Do not require a separate handwritten filtering implementation for each hash configuration.

Do not introduce an unrestricted runtime-generic kernel with dynamic filter dimensions.

Prefer compile-time specialization for performance-critical loop bounds.

## 9. CPU-to-GPU Numerical Contract

The CPU reference and HLSL implementation must agree on all algorithmic definitions.

Define a documented numerical contract covering:

| Component | Requirement |
|---|---|
| Input normalization | Identical |
| Color representation | Identical |
| Gradient operator | Identical |
| Gaussian weights | Identical constants |
| Structure tensor layout | Identical |
| Angle normalization | Identical mathematical definition |
| Strength definition | Identical |
| Coherence definition | Identical |
| Threshold equality | Identical |
| Hash layout | Exact |
| Tap layout | Exact |
| Output phase layout | Exact |
| Boundary handling | Identical |
| Output clipping | Identical |

Numerical differences caused by FP32 arithmetic must be measured and characterized.

Do not require bitwise equality between all FP64 CPU operations and FP32 GPU operations.

### 9.1 CPU Reference Modes

Provide three independently identifiable CPU reference modes:

1. Original FP64 reference with FP64 coefficients.
2. FP64 arithmetic with exported FP32 coefficients.
3. Shader-oriented FP32 arithmetic with exported FP32 coefficients.

The second mode isolates coefficient storage conversion.

The third mode helps isolate shader arithmetic differences.

Document that NumPy FP32 arithmetic may still differ from GPU fused multiply-add behavior and DXC-generated instruction ordering.

Do not claim that a CPU FP32 emulator guarantees GPU bitwise equivalence.

## 10. Shader Specialization

Generate or configure compile-time shader constants from the validated model.

Example:

```hlsl
#ifndef RAISR_MODEL_CONFIG_HLSLI
#define RAISR_MODEL_CONFIG_HLSLI

#define RAISR_SCALE                2

#define RAISR_FILTER_SIZE          5
#define RAISR_FILTER_RADIUS        2
#define RAISR_FILTER_TAPS          25

#define RAISR_TENSOR_WINDOW        3
#define RAISR_TENSOR_RADIUS        1

#define RAISR_ANGLE_BINS           8
#define RAISR_STRENGTH_BINS        3
#define RAISR_COHERENCE_BINS       2

#define RAISR_PHASE_COUNT          4

#define RAISR_HASH_COUNT           \
    (RAISR_ANGLE_BINS *             \
     RAISR_STRENGTH_BINS *          \
     RAISR_COHERENCE_BINS)

#define RAISR_GROUP_SIZE_X         8
#define RAISR_GROUP_SIZE_Y         8

#endif
```

The actual generated constants must match the loaded model.

Feature thresholds and Gaussian weights must be loaded from the exported model or generated directly from its metadata.

Do not invent numerical threshold values.

Do not recalibrate thresholds at shader runtime.

### 10.1 Generated Configuration Fingerprint

Associate each generated shader configuration with its source model fingerprint or a configuration fingerprint.

The runtime must reject a model if its configuration is incompatible with the compiled shader.

Model coefficients may be replaced without recompilation only when all relevant shader specialization and numerical contract requirements remain compatible.

## 11. GPU Execution Architecture

Use one compute shader thread per LR pixel.

For an input image of size:

```text
Width  = W
Height = H
```

The output image must have:

```text
Width  = 2W
Height = 2H
```

Each shader thread performs:

1. Determine its LR pixel coordinate.
2. Validate the coordinate against the input dimensions.
3. Load the required LR neighborhood.
4. Compute the local structure tensor.
5. Calculate angle, strength, and coherence.
6. Quantize the feature hash.
7. Initialize four output accumulators.
8. Apply the selected polyphase filter.
9. Reconstruct chrominance for each output phase.
10. Convert the reconstructed values to RGB.
11. Write four HR output pixels.

The primary raw pipeline must use one compute dispatch.

No initially upscaled HR luminance texture is permitted.

No materialized HR feature map is permitted.

No materialized LR feature map is required by the baseline shader.

Debug configurations may produce intermediate diagnostic resources.

### 11.1 Reference Pipeline

```text
LR Input Texture
        |
        v
One Thread per LR Pixel
        |
        +-- Load LR Neighborhood
        |
        +-- Calculate Gradient Products
        |
        +-- Calculate Structure Tensor
        |
        +-- Calculate Shared Hash
        |
        +-- Read 25 Filter float4 Values
        |
        +-- Accumulate Four Luma Outputs
        |
        +-- Bilinear Chroma Reconstruction
        |
        +-- RGB Reconstruction
        |
        v
Write 2×2 HR Output Block
```

Do not interpret one shared feature hash as requiring only one gradient sample.

A 3×3 structure tensor contains nine gradient positions.

The reference shader may recompute overlapping gradients between neighboring threads.

Eliminating this redundant computation is a later optimization opportunity.

## 12. Shader Resource Layout

Use the following initial resource binding layout.

```hlsl
Texture2D<float4> InputTexture
    : register(t0);

StructuredBuffer<float4> FilterWeights
    : register(t1);

RWTexture2D<float4> OutputTexture
    : register(u0);

cbuffer RAISRParameters
    : register(b0)
{
    uint2 InputSize;
    uint2 OutputSize;

    float2 InvInputSize;
    float2 Reserved;
};
```

Additional model parameters may be stored in a separate constant buffer when required.

The proposed binding layout may be adapted to the existing repository.

Document the final resource bindings explicitly.

### 12.1 Input Texture

Use `Texture2D<float4>` as the baseline input interface.

For numerical validation, use:

```text
DXGI_FORMAT_R32G32B32A32_FLOAT
```

This avoids introducing input texture quantization into the initial parity tests.

Additional SDR formats may be tested separately:

```text
DXGI_FORMAT_R8G8B8A8_UNORM
DXGI_FORMAT_R16G16B16A16_FLOAT
```

Do not assume these formats produce identical numerical results.

Verify format support on the selected GPU.

### 12.2 Output Texture

Use:

```text
DXGI_FORMAT_R32G32B32A32_FLOAT
```

for initial numerical validation and GPU readback.

This format is intentionally selected for validation rather than minimum memory bandwidth.

A later phase may introduce more practical production output formats.

### 12.3 Color-Space Handling

Avoid implicit sRGB conversion.

If the Phase 2 model was trained using gamma-encoded SDR RGB values, the shader must receive equivalent values.

Do not bind an sRGB-decoding SRV and then apply gamma-domain luminance coefficients without accounting for the conversion.

Use explicit resource format and color-space documentation.

### 12.4 Alpha Channel

Define alpha handling explicitly.

The initial proposed policy is:

- Preserve RGB reconstruction independently of alpha.
- Set output alpha to one for opaque inputs.
- Use bilinear alpha reconstruction for inputs explicitly marked as containing straight alpha.

Premultiplied alpha support is out of scope unless required by existing model conventions.

Do not silently treat premultiplied RGB values as ordinary straight RGB.

## 13. Filter Coefficient Buffer

Use a structured buffer containing one `float4` per filter tap.

```hlsl
StructuredBuffer<float4> FilterWeights
    : register(t1);
```

The coefficient layout is:

```text
weights[hash_id][tap_id][phase]
```

For the preferred V3 model:

```text
Hash count = 48
Tap count  = 25

StructuredBuffer element count = 1,200
Element stride                 = 16 bytes
Total buffer size              = 19,200 bytes
```

The component mapping must be:

```text
weights.x = Phase 0
weights.y = Phase 1
weights.z = Phase 2
weights.w = Phase 3
```

Implement:

```hlsl
float4 LoadFilterWeights(
    uint hash,
    uint tap)
{
    uint index =
        hash * RAISR_FILTER_TAPS + tap;

    return FilterWeights[index];
}
```

Do not transpose the exported buffer unnecessarily.

Validate the buffer layout using a deterministic model containing known phase-specific coefficient values.

### 13.1 Why Not FP16 Yet

FP16 coefficient storage will be investigated during Phase 7.

Do not implement `uint2` packed weights as the primary Phase 3 representation.

The FP32 coefficient buffer is sufficiently small for the initial model and provides a reliable numerical reference.

## 14. Coordinate Conventions

Preserve the coordinate conventions established in Phases 0 through 2.

The LR pixel coordinate is:

```text
(x, y)
```

The corresponding HR coordinates are:

```text
P0 = (2x,     2y)
P1 = (2x + 1, 2y)
P2 = (2x,     2y + 1)
P3 = (2x + 1, 2y + 1)
```

Phase mapping:

```text
+--------+--------+
|   P0   |   P1   |
+--------+--------+
|   P2   |   P3   |
+--------+--------+
```

For the validated half-pixel convention:

```text
P0 = (-0.25, -0.25)
P1 = (+0.25, -0.25)
P2 = (-0.25, +0.25)
P3 = (+0.25, +0.25)
```

These offsets are relative to the associated LR pixel center.

Do not introduce an additional half-texel offset when using integer texture loads.

Document the distinction between:

- Integer texture coordinates.
- Pixel-center coordinates.
- Normalized texture coordinates.
- LR patch offsets.
- HR output coordinates.

## 15. Boundary Handling

Implement explicit boundary handling.

The expected policy is clamp-to-edge, subject to confirmation from the exported model.

Example:

```hlsl
int2 ClampInputCoordinate(int2 coordinate)
{
    int2 maximum = int2(InputSize) - 1;

    return clamp(
        coordinate,
        int2(0, 0),
        maximum);
}

float4 LoadInputColor(int2 coordinate)
{
    int2 clamped =
        ClampInputCoordinate(coordinate);

    return InputTexture.Load(
        int3(clamped, 0));
}
```

Use signed coordinates when applying negative filter offsets.

Do not perform unsigned subtraction for neighborhood coordinates.

### 15.1 Important Feature Boundary Requirement

The complete CPU feature pipeline may apply boundary handling at multiple stages.

For example:

1. Clamp image coordinates during gradient calculation.
2. Clamp gradient-field coordinates during structure tensor aggregation.

These operations are not necessarily equivalent to simply clamping final luminance sample coordinates after combining all offsets.

The shader must reproduce the actual CPU boundary semantics.

Validate image boundaries independently.

Do not accept an implementation that is correct only in the interior of an image.

### 15.2 Required Boundary Cases

Test:

- 1×1 LR images.
- 1×N images.
- N×1 images.
- 2×2 images.
- Images smaller than the filter kernel.
- Odd image dimensions.
- Non-multiple-of-thread-group dimensions.
- Image corners.
- The first and last two LR pixels along each axis.

## 16. LR Neighborhood Loading

The preferred V3 configuration requires a two-pixel LR halo.

The relevant support is:

```text
Filter radius          = 2
Gradient radius        = 1
Tensor window radius   = 1

Feature radius         = 2

Required halo          = 2
```

The complete luminance neighborhood fits inside a 5×5 LR patch.

For the Phase 3 reference implementation, use direct texture loads and per-thread local sample reuse.

A conceptual representation is:

```hlsl
struct LumaPatch
{
    float values[RAISR_FILTER_TAPS];
};
```

Populate the patch using row-major ordering:

```hlsl
uint tap = y * RAISR_FILTER_SIZE + x;
```

For the 5×5 kernel:

```text
+----+----+----+----+----+
|  0 |  1 |  2 |  3 |  4 |
+----+----+----+----+----+
|  5 |  6 |  7 |  8 |  9 |
+----+----+----+----+----+
| 10 | 11 | 12 | 13 | 14 |
+----+----+----+----+----+
| 15 | 16 | 17 | 18 | 19 |
+----+----+----+----+----+
| 20 | 21 | 22 | 23 | 24 |
+----+----+----+----+----+
```

The center sample is tap 12.

### 16.1 Local Array Implementation

Start with a readable local-array implementation.

Use compile-time loop bounds and explicit unrolling where appropriate.

Inspect the generated DXIL to determine whether the compiler:

- Unrolls the loops.
- Eliminates redundant loads.
- Uses local registers for patch values.
- Introduces dynamically indexed local memory.
- Generates unnecessary temporary arrays.

Do not claim that local HLSL arrays necessarily reside entirely in registers.

If the compiler generates undesirable local-memory accesses, record the issue and provide a straightforward alternative implementation where practical.

Comprehensive register-pressure optimization remains deferred.

## 17. Luminance Extraction

Use the exact color conversion defined by the Phase 2 model.

Example interface:

```hlsl
float ComputeLuma(float3 color)
{
    return dot(color, RAISR_LUMA_WEIGHTS);
}
```

`RAISR_LUMA_WEIGHTS` must be generated from the validated model configuration.

Do not silently substitute BT.709 coefficients for BT.601 coefficients.

Do not silently substitute linear RGB luminance for gamma-encoded luma.

### 17.1 Reference Validation

Test:

- Black.
- White.
- Gray.
- Red.
- Green.
- Blue.
- Saturated secondary colors.
- Random RGB values.

Compare the shader-generated luma values against the CPU reference.

Any differences in color matrix coefficients must be resolved before evaluating adaptive filtering.

## 18. Gradient Computation

Implement the same centered finite-difference operator used by the selected Phase 2 model.

The expected definition is:

```text
Gx(x, y) = 0.5 × (L(x+1, y) - L(x-1, y))

Gy(x, y) = 0.5 × (L(x, y+1) - L(x, y-1))
```

Example:

```hlsl
float2 ComputeGradient(
    float left,
    float right,
    float top,
    float bottom)
{
    return float2(
        (right - left) * 0.5f,
        (bottom - top) * 0.5f);
}
```

Use the Phase 2 gradient definition if it differs from this example.

### 18.1 Gradient Reuse

For a 3×3 tensor window, calculate nine local gradient vectors.

Reuse the loaded 5×5 luminance patch where boundary semantics permit.

Do not independently reload the entire neighborhood for all nine gradient positions unless required by the reference boundary implementation.

### 18.2 Gradient Tests

Validate:

- Constant luminance.
- Horizontal ramps.
- Vertical ramps.
- Diagonal ramps.
- Horizontal step edges.
- Vertical step edges.
- Image boundary pixels.

The gradient orientation convention must match the CPU implementation.

## 19. Structure Tensor

Use the original validated structure tensor definition.

```text
J = | A B |
    | B C |
```

Where:

```text
A = sum(w × Gx²)
B = sum(w × Gx × Gy)
C = sum(w × Gy²)
```

Represent the tensor using three FP32 values:

```hlsl
struct StructureTensor
{
    float A;
    float B;
    float C;
};
```

The normalized Gaussian weights must match the model metadata.

Do not replace them with a box filter.

Do not approximate the Gaussian weights during Phase 3.

### 19.1 Accumulation

Example implementation structure:

```hlsl
StructureTensor ComputeStructureTensor(
    int2 coordinate)
{
    StructureTensor tensor;

    tensor.A = 0.0f;
    tensor.B = 0.0f;
    tensor.C = 0.0f;

    [unroll]
    for (int y = -1; y <= 1; ++y)
    {
        [unroll]
        for (int x = -1; x <= 1; ++x)
        {
            float2 gradient =
                LoadReferenceGradient(
                    coordinate,
                    int2(x, y));

            float weight =
                LoadGaussianWeight(x, y);

            tensor.A +=
                weight * gradient.x * gradient.x;

            tensor.B +=
                weight * gradient.x * gradient.y;

            tensor.C +=
                weight * gradient.y * gradient.y;
        }
    }

    return tensor;
}
```

This example illustrates the required mathematical behavior.

The actual implementation should reuse local luminance samples rather than unnecessarily issuing repeated texture loads.

### 19.2 Numerical Stability

Do not introduce FP16 tensor accumulation.

Validate that:

- A and C are nonnegative within numerical tolerance.
- The tensor remains approximately positive semidefinite.
- No NaN or infinity is produced.
- Flat regions produce the expected zero-feature behavior.

## 20. Eigenvalue Computation

Use the analytical eigenvalue solution for a symmetric 2×2 matrix.

```text
trace = A + C

difference = A - C

discriminant =
    sqrt(difference² + 4B²)

lambda1 = 0.5 × (trace + discriminant)

lambda2 = 0.5 × (trace - discriminant)
```

Example:

```hlsl
float2 ComputeEigenvalues(
    StructureTensor tensor)
{
    float trace =
        tensor.A + tensor.C;

    float difference =
        tensor.A - tensor.C;

    float discriminant = sqrt(max(
        difference * difference +
        4.0f * tensor.B * tensor.B,
        0.0f));

    float lambda1 =
        max(0.5f * (trace + discriminant), 0.0f);

    float lambda2 =
        max(0.5f * (trace - discriminant), 0.0f);

    return float2(lambda1, lambda2);
}
```

Match the validated CPU behavior when handling small negative eigenvalues caused by rounding.

The direct calculation of the smaller eigenvalue may suffer from cancellation for nearly rank-one tensors.

Characterize this behavior during numerical validation.

An alternative stable formulation may be investigated separately if required, but do not silently replace the reference formulation.

## 21. Angle, Strength, and Coherence

Implement the exact feature definitions used by the selected model.

### 21.1 Angle

The expected orientation definition is:

```text
theta =
    0.5 × atan2(2B, A-C)
```

Normalize the orientation into:

```text
0 <= theta < PI
```

Example:

```hlsl
static const float RAISR_PI =
    3.14159265358979323846f;

static const float RAISR_INV_PI =
    0.31830988618379067154f;

float ComputeOrientation(
    StructureTensor tensor)
{
    float difference =
        tensor.A - tensor.C;

    float crossTerm =
        2.0f * tensor.B;

    if (IsOrientationDegenerate(
            difference,
            crossTerm))
    {
        return 0.0f;
    }

    float theta =
        0.5f * atan2(
            crossTerm,
            difference);

    float normalized =
        frac(theta * RAISR_INV_PI);

    return normalized;
}
```

The example returns normalized orientation rather than radians.

Document the representation used by each function.

`IsOrientationDegenerate()` must reproduce the selected model's flat and isotropic handling.

Do not invent an arbitrary epsilon without validating it.

Do not approximate or remove `atan2()` during this phase.

### 21.2 Strength

Use the exact strength definition from the Phase 2 model.

If the model uses the dominant eigenvalue:

```hlsl
float strength = eigenvalues.x;
```

Do not replace the dominant eigenvalue with its square root.

Do not multiply the strength by a scale-dependent factor unless required by the model.

### 21.3 Coherence

Preserve the reference coherence definition.

```text
coherence =
    (sqrt(lambda1) - sqrt(lambda2))
    /
    (sqrt(lambda1) + sqrt(lambda2))
```

Example:

```hlsl
float ComputeCoherence(
    float2 eigenvalues)
{
    float a =
        sqrt(max(eigenvalues.x, 0.0f));

    float b =
        sqrt(max(eigenvalues.y, 0.0f));

    float denominator = a + b;

    if (denominator == 0.0f)
    {
        return 0.0f;
    }

    return (a - b) / denominator;
}
```

Match the CPU reference if it uses a different documented near-zero policy.

Do not replace the formula with:

```text
(lambda1 - lambda2)
/
(lambda1 + lambda2)
```

Although the simplified formula may preserve ordering under suitable conditions, it changes the numerical threshold representation.

That optimization belongs to Phase 8.

## 22. Feature Hash Quantization

Feature threshold accuracy is particularly important because Phase 2 identified calibration as a major factor affecting V3 reconstruction quality.

The shader must use the exact exported thresholds.

Do not hardcode generic RAISR thresholds.

### 22.1 Angle Bins

For normalized orientation:

```hlsl
uint QuantizeAngle(float angle)
{
    return min(
        (uint)(angle * RAISR_ANGLE_BINS),
        RAISR_ANGLE_BINS - 1);
}
```

Validate angle wraparound and the behavior of values near zero and PI.

### 22.2 Strength Bins

For three strength bins:

```hlsl
uint QuantizeStrength(float strength)
{
    return
        (strength >= StrengthThreshold0 ? 1u : 0u)
        +
        (strength >= StrengthThreshold1 ? 1u : 0u);
}
```

The threshold variables must be supplied by the validated model configuration.

The comparison operator must match the CPU threshold equality convention.

### 22.3 Coherence Bins

For two coherence bins:

```hlsl
uint QuantizeCoherence(float coherence)
{
    return
        coherence >= CoherenceThreshold0
        ? 1u
        : 0u;
}
```

The alternative three-coherence-bin configuration must also be representable through compile-time specialization.

### 22.4 Canonical Hash

Use the existing hash ordering.

```hlsl
uint ComputeHash(
    uint angleBin,
    uint strengthBin,
    uint coherenceBin)
{
    return
        (angleBin * RAISR_STRENGTH_BINS
         + strengthBin)
        * RAISR_COHERENCE_BINS
        + coherenceBin;
}
```

For the preferred configuration:

```text
Minimum hash = 0
Maximum hash = 47
```

Verify every possible feature-bin combination.

Do not reorder hash dimensions to improve memory access during Phase 3.

### 22.5 Shared Hash Requirement

Compute one hash per LR pixel.

All four output phases must use that same hash.

The shader must not compute four phase-specific hashes for the V3 path.

V2 and V5 behavior must not accidentally be introduced into the V3 implementation.

## 23. Polyphase Filtering

Apply the selected 5×5 LR-domain filter to the input luminance patch.

Use four FP32 accumulators.

Example:

```hlsl
float4 ApplyPolyphaseFilter(
    LumaPatch patch,
    uint hash)
{
    float4 result = 0.0f;

    uint filterBase =
        hash * RAISR_FILTER_TAPS;

    [unroll]
    for (uint tap = 0;
         tap < RAISR_FILTER_TAPS;
         ++tap)
    {
        float sample = patch.values[tap];

        float4 weights =
            FilterWeights[filterBase + tap];

        result = mad(
            sample,
            weights,
            result);
    }

    return result;
}
```

The intended operation is:

```text
result.x = sum(sample[tap] × weight[hash][tap][0])
result.y = sum(sample[tap] × weight[hash][tap][1])
result.z = sum(sample[tap] × weight[hash][tap][2])
result.w = sum(sample[tap] × weight[hash][tap][3])
```

The result contains four reconstructed luminance values.

### 23.1 Accumulation Precision

Use FP32 accumulators.

Do not use:

```hlsl
min16float4
```

or native 16-bit floating-point accumulation.

Investigate the numerical difference between:

```hlsl
result += sample * weights;
```

and:

```hlsl
result = mad(sample, weights, result);
```

Record compiler contraction behavior and the relevant DXIL instructions.

Do not assume that both expressions produce identical machine instructions or bitwise-identical output across all shader compiler settings.

### 23.2 Output Range

Preserve the raw filtered luminance before clipping.

Diagnostic builds must be able to expose negative or greater-than-one values.

Do not add Neighborhood Clamp or another artifact suppression mechanism during Phase 3.

Apply final output clipping only according to the CPU reference output policy.

## 24. Chrominance Reconstruction

Preserve the selected Phase 2 color reconstruction algorithm.

The initial shader must reproduce:

1. RGB-to-luma/chroma conversion.
2. Phase-specific bilinear chrominance interpolation.
3. Replacement of the interpolated luminance by the filtered luminance.
4. RGB reconstruction.
5. Final output range handling.

### 24.1 Manual Bilinear Sampling

Implement a manual bilinear reference path using integer texture loads.

Example:

```hlsl
float3 SampleBilinearRGB(
    float2 coordinate)
{
    int2 base = int2(floor(coordinate));

    float2 fraction =
        coordinate - float2(base);

    float3 c00 =
        LoadInputColor(base).rgb;

    float3 c10 =
        LoadInputColor(
            base + int2(1, 0)).rgb;

    float3 c01 =
        LoadInputColor(
            base + int2(0, 1)).rgb;

    float3 c11 =
        LoadInputColor(
            base + int2(1, 1)).rgb;

    float3 top =
        lerp(c00, c10, fraction.x);

    float3 bottom =
        lerp(c01, c11, fraction.x);

    return lerp(
        top,
        bottom,
        fraction.y);
}
```

Verify that this operation reproduces the CPU half-pixel sampling convention.

If the CPU implementation interpolates chrominance directly, implement that reference path as well.

### 24.2 Equivalent Luminance Replacement

For compatible linear RGB-to-luma/chroma transforms, the following operation may be mathematically equivalent to preserving interpolated chrominance:

```hlsl
float3 ReplaceLuma(
    float3 baseColor,
    float reconstructedLuma)
{
    float baseLuma =
        ComputeLuma(baseColor);

    float correction =
        reconstructedLuma - baseLuma;

    return baseColor + correction.xxx;
}
```

Do not assume this equivalence for an arbitrary color representation.

Verify the exact color conversion and inverse transformation used by the Phase 2 model.

Use the explicit reference reconstruction path if the equivalence does not hold.

Evaluate this optimization separately from the baseline color implementation.

### 24.3 Chroma Sampling Optimization

The four output phases collectively reference a 3×3 LR neighborhood for bilinear color interpolation.

Where practical, reuse RGB samples across phases.

Do not introduce hardware bilinear sampling into the primary parity path until manual sampling has been validated.

A hardware bilinear variant may be included as an independently selectable experiment.

Measure its numerical differences separately.

## 25. Output Phase Placement

Implement explicit output coordinate mapping.

```hlsl
void StoreOutputBlock(
    uint2 coordinate,
    float4 luma)
{
    uint2 base = coordinate * 2u;

    float3 color0 =
        ReconstructPhaseColor(
            coordinate,
            uint2(0, 0),
            luma.x);

    float3 color1 =
        ReconstructPhaseColor(
            coordinate,
            uint2(1, 0),
            luma.y);

    float3 color2 =
        ReconstructPhaseColor(
            coordinate,
            uint2(0, 1),
            luma.z);

    float3 color3 =
        ReconstructPhaseColor(
            coordinate,
            uint2(1, 1),
            luma.w);

    OutputTexture[base + uint2(0, 0)] =
        float4(color0, 1.0f);

    OutputTexture[base + uint2(1, 0)] =
        float4(color1, 1.0f);

    OutputTexture[base + uint2(0, 1)] =
        float4(color2, 1.0f);

    OutputTexture[base + uint2(1, 1)] =
        float4(color3, 1.0f);
}
```

The example assumes opaque output alpha.

Adapt it to the documented alpha policy.

Every HR output pixel must be written exactly once.

Do not introduce overlapping writes between adjacent LR threads.

No atomics are required for the primary reconstruction operation.

## 26. Compute Shader Entry Point

Implement the primary compute shader using the following logical structure:

```hlsl
#include "RAISRConfig.hlsli"
#include "RAISRCommon.hlsli"
#include "RAISRColor.hlsli"
#include "RAISRInput.hlsli"
#include "RAISRGradient.hlsli"
#include "RAISRStructureTensor.hlsli"
#include "RAISRHash.hlsli"
#include "RAISRFilter.hlsli"
#include "RAISROutput.hlsli"

[numthreads(
    RAISR_GROUP_SIZE_X,
    RAISR_GROUP_SIZE_Y,
    1)]
void CSMain(
    uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint2 coordinate =
        dispatchThreadID.xy;

    if (any(coordinate >= InputSize))
    {
        return;
    }

    LumaPatch patch =
        LoadLumaPatch(int2(coordinate));

    StructureTensor tensor =
        ComputeStructureTensorFromPatch(
            patch,
            int2(coordinate));

    FeatureValues features =
        ComputeFeatures(tensor);

    uint hash =
        QuantizeFeatures(features);

    float4 reconstructedLuma =
        ApplyPolyphaseFilter(
            patch,
            hash);

    StoreOutputBlock(
        coordinate,
        reconstructedLuma);
}
```

This example specifies the required architecture rather than a complete standalone shader.

Implement all required helper functions and ensure successful compilation.

### 26.1 Dispatch Dimensions

For an 8×8 thread group:

```cpp
const uint32_t groupCountX =
    (inputWidth + 7) / 8;

const uint32_t groupCountY =
    (inputHeight + 7) / 8;

commandList->Dispatch(
    groupCountX,
    groupCountY,
    1);
```

Validate non-multiple-of-eight image dimensions.

The initial direct-load implementation may return early for out-of-range threads because it does not use group-wide synchronization.

When groupshared memory is introduced later, revisit early-return behavior to ensure that all required threads reach synchronization barriers.

## 27. Shader Diagnostic Variants

Implement independently selectable diagnostic shader variants.

The primary shader must remain free of unnecessary debug UAV writes.

Prefer compile-time debug modes.

Example:

```text
RAISR_DEBUG_MODE = 0
RAISR_DEBUG_MODE = 1
RAISR_DEBUG_MODE = 2
```

### 27.1 Required Diagnostic Outputs

Support readback of:

- LR luminance.
- Gradient X.
- Gradient Y.
- Structure tensor A.
- Structure tensor B.
- Structure tensor C.
- Dominant eigenvalue.
- Minor eigenvalue.
- Orientation.
- Strength.
- Coherence.
- Angle bin.
- Strength bin.
- Coherence bin.
- Combined feature hash.
- Selected filter coefficients for specified pixels.
- Four raw filtered luminance outputs.
- Reconstructed RGB values.
- Final output values.

Use integer resources for discrete hash and bin outputs where appropriate.

Do not encode integer hash values into normalized color outputs for numerical comparison.

### 27.2 Fixed-Hash Filtering Mode

Implement a diagnostic variant that bypasses feature extraction and reads a known hash map.

Example:

```hlsl
Texture2D<uint> ReferenceHashTexture
    : register(t2);
```

The fixed-hash mode must use the same:

- Input patch loading.
- Coefficient indexing.
- Filtering arithmetic.
- Color reconstruction.
- Phase output placement.

This mode isolates filtering correctness from feature computation differences.

### 27.3 Direct Feature Probe Mode

Provide a small diagnostic shader or entry point that accepts known structure tensors or feature values directly.

Use it to test:

- Analytical eigenvalue computation.
- Orientation calculation.
- Coherence.
- Threshold equality.
- Angle quantization.
- Hash indexing.

This enables focused numerical testing without reconstructing a complete source image for every feature edge case.

## 28. Numerical Validation Strategy

Validation must proceed in stages.

Do not begin by comparing only the final reconstructed RGB images.

### 28.1 Stage A — Resource and Layout Validation

Verify:

- Model loading.
- Buffer sizes.
- Resource binding.
- Constant buffer layout.
- Input texture upload.
- Output texture readback.
- Coefficient indexing.
- Phase ordering.
- Row-pitch handling.

Use simple known-value inputs.

### 28.2 Stage B — Fixed-Hash Filtering

Use a CPU-generated hash map.

Compare the four raw luminance outputs against the CPU reference using exported FP32 coefficients.

This stage must pass before full feature hashing validation.

### 28.3 Stage C — Feature Extraction

Compare:

- Luminance.
- Gradient values.
- Structure tensor components.
- Eigenvalues.
- Orientation.
- Strength.
- Coherence.

Use synthetic diagnostic patterns and independently generated tensor probes.

### 28.4 Stage D — Hash Quantization

Verify:

- Threshold equality.
- Angle wraparound.
- All valid hash combinations.
- Flat-region classification.
- Degenerate orientation behavior.
- Values close to quantization boundaries.

### 28.5 Stage E — Complete Raw Inference

Run the complete V3 shader.

Compare:

- Hash maps.
- Four-phase luminance outputs.
- Final HR luminance.
- Reconstructed RGB.

### 28.6 Stage F — Boundary and Resource Validation

Test:

- Tiny textures.
- Odd dimensions.
- Partial thread groups.
- Image edges.
- Resource-state transitions.
- Repeated dispatches.
- Multiple sequential input images.

Do not advance to performance evaluation until functional correctness has been established.

## 29. Quantization Boundary Sensitivity

The Phase 2 recommendation explicitly identifies structure tensor precision near feature thresholds as an open issue.

Small floating-point differences can cause different feature hashes.

A tiny numerical error in a feature value may therefore produce a significantly larger output difference if a different filter is selected.

Analyze feature errors separately from hash errors.

### 29.1 Threshold Probe Cases

Generate probes around every strength and coherence threshold.

Include:

```text
threshold
next representable FP32 value below threshold
next representable FP32 value above threshold
```

Also include values at controlled larger distances from each threshold.

Validate the CPU and GPU threshold equality conventions.

### 29.2 Angular Boundary Cases

Generate orientations near:

```text
k × PI / ANGLE_BINS
```

for every angle-bin boundary.

Include:

- Angle wraparound.
- Near-zero orientations.
- Nearly isotropic tensors.
- Very small nonzero tensor values.
- Horizontal and vertical gradients.
- Diagonal gradients.

Account for the PI-periodic nature of the dominant gradient orientation.

### 29.3 Hash Mismatch Classification

Classify hash mismatches as:

```text
Angle boundary
Strength boundary
Coherence boundary
Degenerate orientation
Flat-region policy
Unexpected mismatch
```

Record the CPU and GPU feature values for every mismatched pixel.

Calculate the distance to the nearest relevant quantization boundary.

Do not classify all mismatches as expected FP32 differences.

### 29.4 Boundary Sensitivity Policy

Do not introduce arbitrary snapping, epsilon-based threshold shifts, or hash blending to make parity tests pass.

If FP32 precision causes meaningful hash instability:

1. Identify the responsible feature.
2. Measure the frequency.
3. Measure its effect on reconstructed output.
4. Evaluate a numerically equivalent stable formulation separately.
5. Document the proposed change.

Any change that modifies the trained feature classification behavior must be treated as an algorithmic change requiring appropriate validation.

## 30. Numerical Acceptance Criteria

Use initial numerical tolerances appropriate for FP32 shader execution.

The following values are provisional starting targets:

| Comparison | Initial requirement |
|---|---|
| Coefficient binary layout | Exact |
| Phase mapping | Exact |
| Integer hash construction | Exact |
| Direct threshold probes | Exact |
| FP32 input luma | `atol=2e-6`, `rtol=1e-5` |
| Gradient values | `atol=2e-6`, `rtol=1e-5` |
| Tensor components | `atol=2e-6`, `rtol=1e-5` |
| Fixed-hash filtered luma | `atol=1e-5`, `rtol=1e-5` |
| Fixed-hash RGB reconstruction | `atol=2e-5`, `rtol=1e-5` |
| Unambiguous hash probes | Exact |
| Non-finite shader outputs | Zero |

These tolerances are engineering proposals, not measured Phase 2 GPU results.

### 30.1 Relative and Absolute Error

Report:

- Maximum absolute error.
- Mean absolute error.
- Root mean squared error.
- Relative error where meaningful.
- Error percentiles.
- Number of samples exceeding tolerance.

For quantities near zero, use absolute error rather than unstable relative error.

### 30.2 Fixed-Hash Acceptance

For filters with unusually large coefficient norms, account for the expected FP32 accumulation error.

Use coefficient magnitude and input magnitude to investigate rounding error.

Do not simply relax a global tolerance until all tests pass.

Any tolerance adjustment must be documented and justified.

### 30.3 Full-Pipeline Acceptance

For full-pipeline tests:

- Exact hash agreement is required for numerically unambiguous cases.
- Threshold-sensitive mismatches must be classified and reported.
- Unexpected hash mismatches are not acceptable.
- Matching-hash output pixels must satisfy fixed-hash filtering tolerances.
- Complete-image quality differences must be measured.
- No NaN or infinity is permitted.

An initial target of at least 99.9% hash agreement on representative synthetic validation images may be used as an engineering goal.

This target does not waive the requirement to investigate every mismatch category.

## 31. Golden Reference Data

Reuse the Phase 2 golden fixtures.

Extend them where necessary to support GPU validation.

Create:

```text
tests/fixtures/phase3_golden/
├── metadata.json
├── input_lr_rgb.npy
├── input_lr_luma.npy
├── weights_fp32.bin
├── gradient_x.npy
├── gradient_y.npy
├── tensor_abc.npy
├── eigenvalues.npy
├── orientation.npy
├── strength.npy
├── coherence.npy
├── angle_bin.npy
├── strength_bin.npy
├── coherence_bin.npy
├── hash.npy
├── raw_output_phases.npy
├── output_hr_luma.npy
├── output_hr_rgb.npy
├── threshold_probes/
├── boundary_cases/
└── model_fingerprint.txt
```

Include metadata describing:

- Model fingerprint.
- Input dimensions.
- Array dimensions.
- Data types.
- Byte ordering.
- Coefficient layout.
- Coordinate conventions.
- Color representation.
- Reference arithmetic precision.

Generate separate fixtures for:

1. FP64 master model inference.
2. Exported FP32 coefficient inference.
3. Shader-oriented FP32 inference.

Do not regenerate golden fixtures automatically when a GPU test fails.

Golden fixture changes must be intentional and documented.

## 32. Minimal Direct3D 12 Validation Harness

Phase 3 requires enough GPU execution infrastructure to compile, dispatch, and validate the shader.

Do not implement the complete Phase 4 sample application.

The validation harness must support:

- DXGI adapter enumeration.
- Direct3D 12 device creation.
- Compute-capable command queue creation.
- Command allocator and command list creation.
- Root signature creation.
- Compute pipeline state creation.
- Shader bytecode loading.
- Input texture creation.
- Filter buffer creation.
- Output UAV creation.
- Descriptor management.
- Resource uploads.
- Resource transitions.
- Compute dispatch.
- GPU fence synchronization.
- Texture and buffer readback.
- GPU timestamp queries.

Keep the implementation minimal and test-oriented.

### 32.1 Adapter Selection

Support:

```text
--adapter-index
--adapter-name
--warp
```

Use a suitable hardware adapter by default.

WARP may be used for functional validation where supported.

Do not report WARP execution as hardware GPU performance.

Record:

- Adapter name.
- Vendor ID.
- Device ID.
- Driver information where available.
- Dedicated video memory.
- Shader Model support.

### 32.2 Resource-State Management

Validate the required resource states for:

- Texture upload.
- Shader resource reads.
- UAV writes.
- Output texture readback.

Use appropriate Direct3D 12 transition barriers.

Insert UAV ordering barriers where required by the actual sequence of dispatches and resource accesses.

Do not rely on accidental implicit state promotion or decay without documenting it.

Enable the Direct3D 12 debug layer for validation builds where available.

### 32.3 Readback

Respect the actual texture copy footprint.

Do not assume that readback texture rows are tightly packed.

Use Direct3D 12 footprint information when reconstructing CPU image arrays.

Validate:

- Row pitch.
- Image dimensions.
- Bytes per pixel.
- Resource format.
- Buffer offsets.

Save raw FP32 output for numerical comparison.

Do not use PNG output as the sole validation artifact.

## 33. Root Signature and Binding Contract

Define an explicit root signature matching the shader resources.

The baseline interface is:

```text
CBV b0
SRV t0
SRV t1
UAV u0
```

Additional diagnostic resources may be present in diagnostic pipeline variants.

Keep the production-style raw pipeline binding layout minimal.

Document:

- Descriptor types.
- Register indices.
- Register spaces.
- Constant buffer sizes.
- Structured buffer stride.
- Texture formats.
- Required resource states.

### 33.1 Constant Buffer Layout

Define matching C++ and HLSL parameter structures.

Example:

```cpp
struct alignas(16) RAISRParameters
{
    uint32_t inputWidth;
    uint32_t inputHeight;

    uint32_t outputWidth;
    uint32_t outputHeight;

    float invInputWidth;
    float invInputHeight;

    float reserved[2];
};

static_assert(
    sizeof(RAISRParameters) == 32);
```

The constant buffer view allocation must satisfy Direct3D 12 alignment requirements independently of the logical structure size.

Validate field offsets.

Do not use C++ `bool` fields as direct equivalents of HLSL constant-buffer booleans.

Use explicit fixed-width scalar types.

## 34. Shader Compilation

Use DXC to compile HLSL into DXIL.

Provide reproducible build commands.

Example reference compilation:

```powershell
dxc.exe `
    -T cs_6_2 `
    -E CSMain `
    -O3 `
    -Fo build/RAISR.dxil `
    -Fc build/RAISR.asm `
    shaders/RAISR.hlsl
```

Support at least:

- Optimized reference build.
- Debug build.
- Fixed-hash diagnostic build.
- Intermediate-output diagnostic build.

### 34.1 Compiler Configuration

Record:

- DXC version.
- Shader Model.
- Entry point.
- Optimization level.
- Preprocessor definitions.
- Debug information settings.
- Floating-point-related compiler options.
- Shader fingerprint.

Do not enable native 16-bit types as part of the primary numerical baseline.

Do not introduce aggressive approximate-math transformations without evaluating their effects.

A separate strict or contraction-controlled diagnostic build may be used to investigate arithmetic differences.

### 34.2 Compilation Validation

Shader compilation must fail clearly when:

- Required model constants are missing.
- The configuration is unsupported.
- The coefficient layout is incompatible.
- Required shader includes are missing.
- The shader contains compilation errors.

Do not suppress compiler diagnostics.

### 34.3 DXIL Inspection

Inspect the generated shader code for:

- Loop unrolling.
- Texture load operations.
- Structured buffer loads.
- Floating-point multiply-add operations.
- Square root operations.
- `atan2()` lowering.
- Dynamic indexing.
- Local array accesses.
- Output UAV stores.

Do not infer hardware register usage solely from DXIL temporary values.

Vendor-specific disassembly and hardware profiling may be used where available, but are not mandatory for Phase 3 completion.

## 35. Build System

Add a minimal CMake-based C++ and shader build system.

Support:

```text
Debug
Release
```

Example:

```powershell
cmake -S . -B build `
    -DCMAKE_BUILD_TYPE=Release
```

```powershell
cmake --build build --config Release
```

Integrate shader compilation into the build graph.

A shader must be rebuilt when:

- Its HLSL source changes.
- Included HLSL files change.
- Generated model configuration changes.
- Relevant compiler settings change.

Do not require manually copying shader bytecode after every build.

Support locating DXC through a configurable path or the system environment.

Do not hardcode workstation-specific installation directories.

## 36. Command-Line Validation Tool

Provide a noninteractive GPU validation executable.

Proposed executable name:

```text
raisr_gpu_test.exe
```

The final name may be adapted to the repository conventions.

### 36.1 Basic Inference

```powershell
raisr_gpu_test.exe `
    --model outputs/phase2/export/v3_preferred `
    --input tests/fixtures/phase3_golden/input_lr_rgb.npy `
    --output outputs/phase3/result.npy
```

The proposed model directory name is illustrative.

Use the actual exported model identifier.

### 36.2 Fixed-Hash Validation

```powershell
raisr_gpu_test.exe `
    --model outputs/phase2/export/v3_preferred `
    --input tests/fixtures/phase3_golden/input_lr_rgb.npy `
    --hash-map tests/fixtures/phase3_golden/hash.npy `
    --output outputs/phase3/fixed_hash_result.npy `
    --mode fixed-hash
```

### 36.3 Diagnostic Output

```powershell
raisr_gpu_test.exe `
    --model outputs/phase2/export/v3_preferred `
    --input tests/fixtures/phase3_golden/input_lr_rgb.npy `
    --dump-intermediates `
    --output-dir outputs/phase3/debug
```

### 36.4 Numerical Comparison

```powershell
uv run python tools/compare_gpu_reference.py `
    --reference tests/fixtures/phase3_golden `
    --gpu-output outputs/phase3/debug `
    --output outputs/phase3/parity
```

### 36.5 Validation Suite

```powershell
raisr_gpu_test.exe `
    --suite tests/fixtures/phase3_golden `
    --output-dir outputs/phase3/validation
```

Support meaningful error messages, structured output, and nonzero exit codes on failure.

The exact input file format may be adapted to existing tooling, provided lossless FP32 data is preserved.

## 37. Synthetic Validation Images

Reuse the existing synthetic image generator.

At minimum, validate:

- Constant black.
- Constant gray.
- Constant white.
- Horizontal ramps.
- Vertical ramps.
- Diagonal ramps.
- Horizontal edges.
- Vertical edges.
- Diagonal edges.
- Thin lines.
- Subpixel-positioned lines.
- Checkerboard patterns.
- Siemens star.
- Zone plate.
- Impulse patterns.
- Seeded random noise.
- Saturated color boundaries.

Include multiple image dimensions.

Ensure that every required edge case can execute without external dataset downloads.

### 37.1 Filter Layout Diagnostic Models

Create deterministic diagnostic filter banks.

Required examples:

**Center-tap model**

Each phase uses the center LR sample.

**Bilinear model**

Each phase implements its corresponding half-pixel bilinear interpolation filter.

**Phase-identification model**

Each phase produces a distinct known result.

**Impulse-tap model**

One selected tap contributes to the output.

**Hash-identification model**

Different hash buckets contain distinguishable coefficients.

These models are for implementation validation only.

Do not confuse them with trained RAISR models.

## 38. GPU Quality Regression Evaluation

Evaluate the complete HLSL V3 prototype using the Phase 2 synthetic test split when the required artifacts are available.

Use:

- Identical LR inputs.
- Identical HR reference images.
- Identical color conventions.
- Identical metric definitions.
- Identical border-cropping policies.
- Identical output range policies.

Compare:

| Method | Purpose |
|---|---|
| Bilinear | Basic baseline |
| Bicubic | Higher-quality interpolation baseline |
| CPU V0 | Original RAISR reference |
| CPU V1 | Exact conversion reference |
| CPU V2 | Learned quality reference |
| CPU V3 FP64 | Master model reference |
| CPU V3 FP32 coefficients | Export precision reference |
| GPU V3 FP32 | HLSL prototype |

V1 and V2 may remain CPU-only during Phase 3.

Do not require their HLSL implementations merely to complete the numerical baseline for V3.

### 38.1 GPU Implementation Regression Budget

The GPU implementation must not materially reduce the quality of the corresponding CPU V3 model.

Use the following provisional targets on the available synthetic test split:

```text
Mean luma PSNR regression:

    No greater than 0.01 dB

Mean luma SSIM regression:

    No greater than 0.0001
```

Report per-image differences as well as aggregate differences.

These implementation-level targets are separate from the Phase 2 architectural quality budget.

If the original synthetic dataset is unavailable, report that the full synthetic quality comparison could not be reproduced.

Do not fabricate quality results.

## 39. Preliminary GPU Performance Benchmark

After numerical validation passes, implement a preliminary GPU benchmark.

This benchmark establishes the reference performance for future optimization phases.

It is not a production performance certification.

### 39.1 Benchmark Resolutions

| LR Input | HR Output |
|---|---|
| 640×360 | 1280×720 |
| 960×540 | 1920×1080 |
| 1280×720 | 2560×1440 |
| 1920×1080 | 3840×2160 |
| 2560×1440 | 5120×2880 |
| 3840×2160 | 7680×4320 |

The final two resolutions are optional stress tests.

Skip them if device memory or execution environment constraints prevent meaningful measurements.

### 39.2 Timing Method

Use Direct3D 12 GPU timestamp queries.

Measure the compute dispatch using GPU timestamps and the appropriate command queue timestamp frequency.

Do not use CPU wall-clock time as the primary GPU execution-time measurement.

Exclude the following from core shader timing:

- Model loading.
- Pipeline state creation.
- Texture creation.
- Initial resource upload.
- GPU readback.
- Image decoding.
- Image encoding.
- CPU-side metric calculation.

Document whether required resource barriers are included in the reported timing.

### 39.3 Benchmark Protocol

Use an initial benchmark configuration of:

```text
Warm-up iterations: 100

Measured iterations: 500
```

Make both values configurable.

Use a stable measurement sequence.

Avoid reading back the complete output image after every measured dispatch.

Ensure dispatch ordering and resource hazards are handled correctly when reusing UAV resources.

Report:

- Minimum GPU time.
- Median GPU time.
- Mean GPU time.
- 95th percentile GPU time.
- 99th percentile GPU time.
- Output megapixels per second.
- GPU adapter.
- Driver information.
- Shader configuration.
- Input and output resource formats.
- Timestamp frequency.

Where available, record GPU clock and power-state information.

### 39.4 Representative Inputs

Benchmark multiple image types:

- Smooth gradient.
- Flat image.
- Natural image, if available.
- High-frequency texture.
- Synthetic geometry.
- Random noise.
- Mixed-feature image.

Hash-dependent coefficient access patterns may produce different GPU performance depending on image content.

A flat image alone is not a representative benchmark.

### 39.5 Reference Benchmark Only

Do not establish a mandatory GPU execution-time threshold during Phase 3.

Measure the baseline before setting optimization targets.

The original project targets of approximately 0.5 ms for Fast and 0.75 ms for Balanced configurations at 4K output remain aspirational until actual GPU profiling is available.

## 40. Theoretical Operation and Memory Cost

For the preferred 5×5 V3 configuration:

```text
Filter taps per HR output = 25

HR outputs per LR pixel = 4

Filter MACs per LR pixel = 100
```

For 1920×1080 input:

```text
LR pixels = 2,073,600

HR pixels = 8,294,400

Filter MACs = 207,360,000
```

Counting one multiply-add as two floating-point operations:

```text
Filtering FLOPs per frame =
    414,720,000
```

At 60 FPS:

```text
Filtering throughput requirement =
    approximately 24.88 GFLOPS
```

These values exclude:

- Gradient calculation.
- Structure tensor construction.
- Eigenvalue computation.
- Square roots.
- Angle computation.
- Hash quantization.
- Memory access.
- Color reconstruction.
- Output writes.

### 40.1 Coefficient Access

Each LR pixel logically reads:

```text
25 float4 coefficient values

25 × 16 bytes = 400 bytes
```

For a 1080p LR input, the logical coefficient read volume is:

```text
829,440,000 bytes per frame
```

This is not an estimate of external VRAM traffic.

The entire preferred coefficient table is only 18.75 KiB, so actual memory traffic depends on cache behavior, hash distribution, hardware architecture, and compiler behavior.

Do not equate logical shader loads with external memory bandwidth.

### 40.2 Output Write Cost

For 4K output:

```text
8,294,400 pixels
```

With RGBA32F output:

```text
8,294,400 × 16 bytes
= 132,710,400 bytes
```

The theoretical raw output write volume is approximately:

```text
126.56 MiB per frame
```

This high-precision validation format may significantly influence benchmark results.

Report the resource format together with every timing result.

Future performance comparisons must distinguish shader optimizations from output-format changes.

## 41. Preparation for Groupshared Memory Optimization

Do not implement the final groupshared memory architecture in Phase 3.

Document the expected future design.

For an 8×8 thread group with a two-pixel halo:

```text
Core dimensions = 8×8

Tile dimensions = 12×12

Tile samples = 144

FP32 luma storage = 576 bytes
```

The theoretical cooperative input loading rate is:

```text
144 / 64 = 2.25 samples per LR pixel
```

This excludes chrominance, intermediate gradients, and structure tensor storage.

The actual GPU benefit remains unmeasured.

### 41.1 Future Group-Shared Design Candidates

Document the following candidates for Phase 6:

- Shared luminance tile only.
- Shared luminance and gradient fields.
- Shared gradient-product fields.
- Shared luminance and color tiles.
- Direct texture-cache implementation.

Each design may trade:

- Texture load count.
- Shared-memory access count.
- Synchronization cost.
- Register pressure.
- Occupancy.
- Redundant feature computation.

Preserve the Phase 3 direct-load shader as the baseline for these comparisons.

## 42. Natural-Image Validation Gate

Phase 3 must not remove the production-quality approval requirement established during Phase 2.

When suitable datasets become available, execute the required Phase 2 validation stages on natural images.

The Phase 2 recommendation specifically identifies:

```text
Stages C, G, I, K, and J
```

Use the actual stage definitions from the completed Phase 2 repository and report.

If these identifiers differ from the original Phase 2 instruction document, resolve them using the implemented experiment definitions.

Do not invent a meaning for an undocumented stage.

### 42.1 Required Future Datasets

Support natural-image training data comparable to:

- DIV2K.
- Flickr2K.

Use independent external evaluation datasets such as:

- Set5.
- Set14.
- BSD100.
- Urban100.
- Manga109.

Do not train or tune thresholds on external test images.

### 42.2 Required Future Comparisons

Include:

- Unregularized V0.
- Regularized V0.
- V2 learned candidate.
- V3 8×3×2.
- V3 12×3×2.
- V3 24×3×3.

Investigate whether the reduced-hash configuration remains preferable with substantially more training data.

Recalibrate thresholds using training data only.

Freeze thresholds and regularization settings before final external evaluation.

### 42.3 Phase 3 Completion Policy

The absence of natural-image datasets must not prevent completion of the HLSL numerical prototype.

However, it must prevent:

- Production model approval.
- General-purpose quality superiority claims.
- Production distribution.
- Final commitment to a specific hash layout.

Keep the model-loading interface capable of accepting future retrained models with compatible configurations.

## 43. Automated Tests

Preserve all existing CPU tests.

Add GPU-related tests in independently selectable categories.

### 43.1 Mandatory CPU Tests

- Existing Phase 0 tests.
- Existing Phase 1 tests.
- Existing Phase 2 tests.
- Model metadata validation.
- Shader configuration generation.
- Coefficient binary verification.
- Golden fixture generation.
- Numerical comparison tooling.

### 43.2 Shader Compilation Tests

Compile:

- Preferred V3 configuration.
- Alternative V3 hash configuration.
- Full-hash V3 configuration.
- Fixed-hash diagnostic variant.
- Intermediate-output diagnostic variant.

Do not require GPU access for shader compilation tests.

### 43.3 GPU Functional Tests

Verify:

- Resource creation.
- Model upload.
- Input texture loading.
- Output texture creation.
- Dispatch.
- GPU synchronization.
- Readback.
- Fixed-hash filtering.
- Feature extraction.
- Hash quantization.
- Color reconstruction.
- Output phase placement.
- Boundary handling.

### 43.4 GPU Numerical Tests

Verify:

- Golden fixture parity.
- All hash-bin combinations.
- Threshold equality.
- Threshold-sensitive behavior.
- Constant-image reconstruction.
- Bilinear diagnostic filter equivalence.
- Random input reconstruction.
- No non-finite output values.

### 43.5 Hardware Availability

GPU execution tests must clearly report whether suitable hardware is available.

Use explicit statuses:

```text
PASS
FAIL
SKIPPED_NO_GPU
SKIPPED_UNSUPPORTED_SHADER_MODEL
SKIPPED_MISSING_MODEL
NOT_EXECUTED
```

A skipped GPU test must not be counted as a successful GPU validation.

## 44. Continuous Integration

Extend the existing CI configuration where practical.

Required validation categories:

| Platform | Required validation |
|---|---|
| Windows | Python tests, C++ build, shader compilation |
| Linux | Python tests and portable tooling |
| Windows GPU runner | GPU execution and numerical tests, when available |

Hosted CI runners may not provide a suitable hardware GPU.

Do not require hardware-specific GPU benchmarks on ordinary CPU-only runners.

If a WARP validation path is supported, identify it explicitly as software execution.

Preserve the distinction between:

- Shader compilation success.
- GPU functional execution.
- Hardware GPU numerical validation.
- Hardware GPU performance measurement.

Phase 2 added Linux CI but did not execute it.

Do not claim Linux compatibility until actual Linux test results are available.

## 45. Output Artifacts

Generate the following artifact structure:

```text
outputs/phase3/
├── audit/
│   ├── model_summary.json
│   └── environment.json
├── shaders/
│   ├── reference.dxil
│   ├── reference.asm
│   ├── fixed_hash.dxil
│   └── compilation_report.json
├── validation/
│   ├── summary.json
│   ├── fixed_hash_errors.csv
│   ├── feature_errors.csv
│   ├── hash_mismatches.csv
│   ├── threshold_probes.csv
│   ├── boundary_results.csv
│   └── output_errors.csv
├── quality/
│   ├── metrics.csv
│   ├── comparison.json
│   ├── images/
│   └── error_maps/
├── benchmarks/
│   ├── gpu_times.csv
│   ├── gpu_summary.json
│   ├── adapter.json
│   └── cost_model.json
└── report.md
```

Record only results obtained from executed tests and benchmarks.

Do not generate placeholder timing measurements or fabricated quality metrics.

## 46. Documentation Requirements

### 46.1 `docs/shader_architecture.md`

Document:

- V3 execution architecture.
- One-thread-per-LR-pixel mapping.
- Shared feature hashing.
- Four-phase filtering.
- Filter coefficient layout.
- Luminance patch loading.
- Structure tensor computation.
- Feature quantization.
- Color reconstruction.
- Intermediate-free raw pipeline.

### 46.2 `docs/shader_model_format.md`

Document:

- Model export format.
- Metadata requirements.
- Coefficient binary format.
- Byte ordering.
- Coefficient precision.
- Structured buffer stride.
- Shader configuration generation.
- Model compatibility validation.

### 46.3 `docs/shader_integration.md`

Document:

- HLSL entry point.
- Required shader model.
- Shader resource bindings.
- Root signature.
- Constant buffer layout.
- Input and output texture formats.
- Dispatch dimensions.
- Resource-state requirements.
- Color-space assumptions.
- Boundary semantics.

### 46.4 `docs/shader_numerical_validation.md`

Document:

- CPU reference modes.
- Golden fixtures.
- Fixed-hash validation.
- Feature validation.
- Hash mismatch classification.
- Threshold probes.
- Numerical tolerances.
- Floating-point limitations.
- GPU readback procedures.

### 46.5 README

Update the README with:

- Phase 3 prototype status.
- Build prerequisites.
- CMake build commands.
- Shader compilation commands.
- Model loading instructions.
- GPU validation commands.
- Benchmark commands.
- Known limitations.
- Natural-image production approval gate.

## 47. Phase 3 Report

Create:

```text
docs/phase3_report.md
```

The report must contain:

1. Executive summary.
2. Phase 2 model selection.
3. Model fingerprint.
4. Actual shader configuration.
5. Implementation summary.
6. Repository changes.
7. Shader resource layout.
8. Model coefficient layout.
9. Feature extraction implementation.
10. Boundary handling implementation.
11. CPU/GPU fixed-hash comparison.
12. Structure tensor numerical comparison.
13. Eigenvalue numerical comparison.
14. Feature quantization results.
15. Hash mismatch analysis.
16. Threshold sensitivity analysis.
17. Color reconstruction results.
18. Full-pipeline numerical comparison.
19. Synthetic image-quality results.
20. GPU benchmark results.
21. Logical operation and memory cost.
22. DXIL inspection results.
23. Test results.
24. Windows validation status.
25. Linux validation status.
26. Natural-image validation status.
27. Known limitations.
28. Unresolved issues.
29. Recommendations for Phase 4.
30. Recommended future optimization priorities.

Include an explicit table separating:

```text
Measured results
Theoretical calculations
Expected future improvements
Unexecuted experiments
```

Do not present theoretical improvements as measured hardware performance.

## 48. Implementation Constraints

Follow these constraints throughout Phase 3:

- Preserve Phase 0 through Phase 2 reference implementations.
- Use the selected exported Phase 2 model.
- Preserve exact feature definitions.
- Preserve exact threshold conventions.
- Preserve exact coefficient ordering.
- Preserve pixel-center conventions.
- Preserve phase mapping.
- Preserve color representation.
- Preserve boundary semantics.
- Use FP32 shader arithmetic.
- Avoid hidden clipping.
- Avoid undocumented epsilon values.
- Avoid uninitialized shader variables.
- Avoid out-of-bounds resource accesses.
- Avoid unsigned coordinate underflow.
- Avoid unnecessary HR intermediate textures.
- Avoid unnecessary GPU synchronization.
- Avoid premature FP16 conversion.
- Avoid approximate angle computation.
- Avoid unvalidated coherence simplifications.
- Avoid vendor-specific dependencies.
- Avoid hardcoded machine-specific paths.
- Avoid unsupported performance claims.

Prioritize a trustworthy reference implementation over aggressive optimization.

## 49. Acceptance Criteria

### 49.1 Model and Build Infrastructure

- [ ] The existing CPU test suites pass.
- [ ] The preferred Phase 2 model is identified.
- [ ] The model fingerprint is recorded.
- [ ] FP32 model coefficients are loaded correctly.
- [ ] Model metadata is validated.
- [ ] Shader configuration is generated correctly.
- [ ] Incompatible models are rejected.
- [ ] The HLSL reference shader compiles successfully.
- [ ] Diagnostic shader variants compile successfully.
- [ ] The C++ validation harness builds successfully.

### 49.2 HLSL Functionality

- [ ] One thread processes one LR pixel.
- [ ] One feature hash is computed per LR pixel.
- [ ] The validated LR gradient operator is implemented.
- [ ] Structure tensor computation is implemented.
- [ ] Analytical eigenvalue computation is implemented.
- [ ] Original angle, strength, and coherence definitions are preserved.
- [ ] Exported thresholds are used.
- [ ] Hash indices are valid.
- [ ] The 5×5 polyphase filter is implemented.
- [ ] Four phase-specific accumulators are used.
- [ ] Four HR output pixels are generated.
- [ ] Color reconstruction is implemented.
- [ ] Boundary handling matches the reference.
- [ ] Raw inference requires one compute dispatch.
- [ ] No initially upscaled HR luminance intermediate is allocated.

### 49.3 Numerical Validation

- [ ] Coefficient indexing tests pass.
- [ ] Phase ordering tests pass.
- [ ] Fixed-hash filtering tests pass.
- [ ] Gradient comparison tests pass.
- [ ] Structure tensor comparison tests pass.
- [ ] Eigenvalue comparison tests pass.
- [ ] Direct threshold probes pass.
- [ ] Unambiguous hash tests pass.
- [ ] Threshold-sensitive mismatches are classified.
- [ ] No unexpected hash mismatches remain unresolved.
- [ ] Boundary tests pass.
- [ ] Color reconstruction tests pass.
- [ ] No NaN or infinity is produced.
- [ ] CPU/GPU output differences are measured.

### 49.4 GPU Execution

- [ ] The validation harness executes the shader on a supported GPU.
- [ ] Input texture upload is validated.
- [ ] Coefficient buffer upload is validated.
- [ ] Output texture readback is validated.
- [ ] Resource-state transitions are correct.
- [ ] Repeated dispatches execute correctly.
- [ ] Partial thread groups execute correctly.
- [ ] GPU timestamps are collected.
- [ ] Preliminary benchmark results are recorded.

If suitable GPU hardware is unavailable, mark hardware execution acceptance as blocked.

Do not mark Phase 3 GPU validation complete based only on shader compilation.

### 49.5 Documentation

- [ ] Shader architecture is documented.
- [ ] Model format is documented.
- [ ] Shader integration requirements are documented.
- [ ] Numerical validation procedures are documented.
- [ ] Golden fixtures are documented.
- [ ] Benchmark methodology is documented.
- [ ] The Phase 3 report is complete.
- [ ] Production approval limitations remain explicit.

## 50. Completion Policy

Distinguish three completion states.

### 50.1 Shader Implementation Complete

The HLSL source is implemented, shader compilation succeeds, and the CPU-side model and fixture infrastructure is operational.

GPU execution may remain blocked by hardware availability.

### 50.2 GPU Reference Prototype Validated

The shader has executed on a supported hardware GPU.

Mandatory fixed-hash, feature, hash, filtering, color, and boundary tests pass.

Numerical differences are measured and documented.

The reference GPU benchmark is operational.

This is the primary Phase 3 completion target.

### 50.3 Production Candidate Approved

The required natural-image validation has been completed.

The selected trained model satisfies independent image-quality and artifact requirements.

Production-oriented performance validation has been performed.

This completion state is not required for Phase 3 and must not be claimed based on synthetic validation alone.

## 51. Preparation for Phase 4

Phase 4 will implement the Direct3D 12 validation and visualization application.

Preserve reusable components for:

- Model loading.
- Shader compilation.
- Shader configuration.
- Pipeline state creation.
- Resource binding.
- Compute dispatch.
- GPU timing.
- Debug output.
- Output texture access.

The Phase 4 application should be able to consume the Phase 3 HLSL implementation without rewriting its mathematical core.

Prepare integration interfaces suitable for future:

- Interactive image comparison.
- Zoomed detail inspection.
- Runtime model selection.
- GPU timing display.
- Hash map visualization.
- Structure tensor visualization.
- Bilinear and bicubic baseline comparison.
- Image quality inspection.
- RenderDoc capture analysis.

Do not implement the complete interactive application during Phase 3.

## 52. Preparation for Subsequent Optimization Phases

Preserve the Phase 3 reference shader as a permanent comparison baseline.

Future phases will investigate the following changes independently.

| Phase | Optimization |
|---|---|
| Phase 4 | Direct3D 12 validation application |
| Phase 5 | Filter size and hash-count optimization |
| Phase 6 | Groupshared memory and tile reuse |
| Phase 7 | FP16 coefficient storage and memory layout |
| Phase 8 | Feature extraction and hash acceleration |
| Phase 9 | Artifact suppression |
| Phase 10 | Game-rendered dataset training |
| Phase 11 | Temporal stability evaluation |
| Phase 12 | Arbitrary scaling ratios |
| Phase 13 | Benchmarking, SDK, and documentation |

Every future optimization must be evaluated against the validated FP32 reference shader.

Do not replace the reference implementation with an optimized variant.

## 53. Final Deliverables

At the end of Phase 3, provide:

1. HLSL V3 reference compute shader.
2. Modular HLSL include files.
3. FP32 coefficient buffer implementation.
4. C++ model loader.
5. Model metadata validator.
6. Shader configuration generator.
7. Reproducible DXC compilation workflow.
8. Minimal Direct3D 12 GPU validation harness.
9. Fixed-hash filtering diagnostic shader.
10. Feature extraction diagnostic shader.
11. Intermediate-output diagnostic shader.
12. CPU-to-GPU numerical comparison tools.
13. GPU golden fixtures.
14. Threshold sensitivity probes.
15. Boundary validation cases.
16. Shader compilation tests.
17. GPU functional and numerical tests.
18. Synthetic quality comparison results, where available.
19. Preliminary GPU benchmark results, where executable.
20. Generated DXIL inspection artifacts.
21. Technical documentation.
22. Phase 3 implementation report.
23. Phase 4 integration recommendations.

The final report must clearly identify completed work, actual GPU measurements, numerical validation results, unavailable hardware or datasets, deferred optimizations, and unresolved issues.

The Phase 3 deliverable is a validated HLSL reference prototype, not a production-approved RAISR implementation.

Do not begin Phase 4 until the mandatory Phase 3 numerical and functional requirements have been satisfied or remaining blockers have been explicitly documented and reviewed.
