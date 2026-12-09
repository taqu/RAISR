# Phase 6 — Groupshared Memory Optimization and Inter-thread Computation Reuse

## 1. Objective

Optimize the Phase 5 RAISR candidate shaders through cooperative input loading, Groupshared memory, gradient reuse, gradient-product reuse, and structure tensor aggregation optimization.

The primary objective is to reduce measured GPU execution time without changing the trained reconstruction models or their mathematical feature definitions.

Phase 6 must establish which shared-memory architecture and thread group configuration provide the best practical performance for each selected model.

Optimize:

- Redundant input texture loads.
- Repeated RGB-to-luminance conversion.
- Repeated chrominance sampling.
- Redundant gradient computation.
- Redundant gradient-product computation.
- Structure tensor aggregation.
- Groupshared memory utilization.
- Synchronization overhead.
- Register pressure.
- Thread group occupancy.
- Memory access patterns.
- Complete reconstruction dispatch time.

Preserve the validated Phase 5 direct-load shaders as independent performance and numerical references.

Do not assume that Groupshared memory is inherently faster than texture-cache-based direct loading.

All performance conclusions must be supported by actual hardware measurements.

## 2. Existing Implementation Status

Review the following documents and artifacts:

- `docs/phase3_report.md`
- `docs/phase4_report.md`
- `docs/phase4_5_report.md`
- `docs/phase5_report.md`
- `docs/phase5_benchmark_contract.md`
- `docs/phase6_recommendation.md`, if available.
- `outputs/phase5/final/selected_profiles.json`
- `outputs/phase5/final/phase6_candidates.json`
- Phase 5 joint-search results.
- Phase 5 GPU validation fixtures.
- `scripts/Run-Phase5GpuValidation.ps1`

Inspect the actual repository before beginning implementation.

Do not assume that every previously proposed component has been implemented.

### 2.1 Phase 5 Completion Status

The latest available completion message reported:

```text
CPU_ARCHITECTURE_EVALUATION_COMPLETE

GPU_EXECUTION_PACKAGE_READY
```

Reported CPU results include:

- J0–J10 joint configuration search completed.
- S0–S4 solver comparison completed.
- S3, bilinear-prior regularization with DC constraint, selected.
- Approximately 0.013 dB PSNR spread between solver candidates.
- FP64 DC constraint residual below 1e-13.
- FP32 export DC residual below 3.6e-7.
- Paired bootstrap confidence intervals generated.
- CPU quality-versus-complexity Pareto frontier generated.
- J0, J3, J7, J9, and J10 selected for further investigation.

The latest report did not establish completed hardware GPU validation.

Verify whether hardware execution has occurred since that report.

Do not treat schema-ready CSV files, generated fixtures, or workstation execution scripts as measured GPU results.

### 2.2 Historical GPU Reference

The Phase 3 and Phase 4 reports established an approximately 0.64 ms direct-load RAISR execution time on an RTX 4060 Ti for:

```text
LR input:     1920 × 1080
HR output:    3840 × 2160
Resource format: RGBA32F
Thread group: 8 × 8
Queue:        Compute
```

These results belong to the historical model and benchmark environment.

Do not treat them as measured baselines for newly trained Phase 5 candidates.

Reproduce the relevant direct-load baseline using the actual selected model, shader, resource formats, and hardware.

## 3. Phase 6.0 — Mandatory Readiness Audit

Create:

```text
docs/phase6_initial_audit.md
```

Record:

- Actual repository revision.
- Current build status.
- Available trained model packages.
- Model fingerprints.
- Available shader specializations.
- Phase 5 numerical validation status.
- Phase 5 GPU benchmark status.
- Phase 4.5 format validation status.
- Benchmark contract revision.
- Available hardware adapters.
- Existing regression test results.
- Remaining blockers.

### 3.1 Hardware Readiness

If Phase 5 hardware validation remains incomplete, execute the existing workstation validation procedure:

```powershell
.\scripts\Run-Phase5GpuValidation.ps1
```

Inspect the actual script and its supported arguments before execution.

Complete:

1. Phase 4.5 resource-format validation.
2. Bandwidth diagnostic benchmarks.
3. Direct-load reference reproduction.
4. Candidate-specific GPU numerical validation.
5. Candidate-specific direct-load performance measurements.
6. Benchmark contract finalization.

These measurements are prerequisites for claiming a Phase 6 GPU speedup.

### 3.2 CPU Development Independence

If hardware GPU execution is unavailable, the following work may proceed:

- Shared-memory architecture implementation.
- CPU simulation of tile indexing.
- Cooperative loading validation.
- Boundary semantics tests.
- Shader configuration generation.
- Shader compilation, when DXC is available.
- GPU fixture preparation.
- Benchmark automation.

Do not block implementation tasks that do not require hardware execution.

However, do not claim successful GPU numerical validation or measured performance improvement without actual execution.

### 3.3 Model Freeze

Freeze the Phase 5 candidate coefficients and thresholds before implementing shared-memory variants.

Do not:

- Retrain filters.
- Change feature thresholds.
- Modify regularization parameters.
- Change sparse support geometry.
- Normalize coefficients after loading.
- Change phase-specific coefficients.

Phase 6 is a shader implementation optimization phase, not a model training phase.

## 4. Selected Model Architectures

Use the actual Phase 5 candidate manifest as the authoritative source.

The expected candidate set is:

| Candidate | Filter Support | Taps | Angle | Strength | Coherence | Hashes |
|---|---|---:|---:|---:|---:|---:|
| J0 | S25 | 25 | 8 | 3 | 2 | 48 |
| J3 | D13 | 13 | 8 | 3 | 2 | 48 |
| J7 | D13 | 13 | 8 | 1 | 1 | 8 |
| J9 | D13 | 13 | 1 | 1 | 1 | 1 |
| J10 | S9 | 9 | 1 | 1 | 1 | 1 |

If the actual manifest differs, document the difference and use the validated manifest.

### 4.1 J0 — Full Adaptive Reference

J0 retains the complete feature extraction pipeline:

```text
Luminance
Gradient
Structure tensor
Orientation
Strength
Coherence
Hash selection
25-tap polyphase filtering
Color reconstruction
```

Use J0 as the primary architecture for investigating gradient and structure tensor reuse.

### 4.2 J3 — Sparse Adaptive

J3 retains all adaptive features but uses a 13-tap diamond filter.

Use J3 to investigate whether shared-memory optimization remains beneficial after reducing filtering arithmetic.

### 4.3 J7 — Orientation-Adaptive

J7 uses a 13-tap diamond filter and orientation-dependent filtering.

Strength-dependent and coherence-dependent selection are disabled.

Preserve the validated orientation degeneracy policy.

Do not remove calculations that remain necessary for that policy.

### 4.4 J9 — Non-Adaptive Diamond

J9 uses a single learned four-phase filter bank with 13 active taps.

No adaptive feature extraction is required.

Use J9 to investigate pure input-sample reuse without gradient and tensor computation.

### 4.5 J10 — Non-Adaptive 3×3

J10 uses nine active taps and one shared hash.

Use J10 to investigate a minimum-complexity shared-memory reconstruction architecture.

Its expected input halo is one pixel, subject to verification of all enabled filtering and chrominance operations.

## 5. Scope

### 5.1 In Scope

- Groupshared luminance tiles.
- Groupshared RGB or YCbCr tiles.
- Cooperative tile loading.
- Shared gradient fields.
- Shared gradient-product fields.
- Shared structure tensor aggregation.
- Separable Gaussian aggregation where mathematically equivalent.
- Compile-time thread group specialization.
- Compile-time shared-memory layout specialization.
- Groupshared memory padding experiments.
- Synchronization optimization.
- Register-pressure reduction.
- Dense and sparse filter compatibility.
- Feature-disabled model compatibility.
- CPU/GPU numerical validation.
- Shader instruction analysis.
- GPU hardware profiling.
- Performance benchmark automation.
- Per-model shared-memory architecture selection.

### 5.2 Out of Scope

Do not implement:

- FP16 filter coefficient storage.
- FP16 Groupshared storage.
- FP16 feature arithmetic.
- FP16 filtering accumulation.
- Integer coefficient quantization.
- Approximate orientation hashing.
- Approximate eigenvalue computation.
- Approximate coherence computation.
- Filter symmetry compression.
- Dynamic filter blending.
- Production artifact suppression.
- Temporal reconstruction.
- Arbitrary scaling ratios.
- HDR processing.
- Model retraining.

Wave-level optimization may be investigated in a subsequent dedicated phase or extension.

Do not introduce wave intrinsics into the primary Phase 6 comparison.

Maintain FP32 arithmetic and FP32 Groupshared values.

Previously validated RGBA16F or RGBA8 texture storage remains permitted.

Texture storage precision must remain independent of arithmetic precision.

## 6. Implementation Sequence

Execute Phase 6 in the following order:

```text
6.0  Readiness audit and direct-load baseline

6.1  Shared-memory support and cooperative loading

6.2  Shared luminance tile implementation

6.3  Shared color tile implementation

6.4  Shared gradient field implementation

6.5  Shared gradient-product field implementation

6.6  Separable structure tensor aggregation

6.7  Fused shared-memory pipeline

6.8  Thread group and memory layout optimization

6.9  Numerical validation and hardware profiling

6.10 Architecture selection and Phase 7 preparation
```

Validate and benchmark each optimization independently before combining it with subsequent optimizations.

Do not implement only one fully optimized shader without intermediate comparison variants.

## 7. Repository Structure

Extend the existing repository using the following proposed structure:

```text
RAISR/
├── configs/
│   └── phase6/
│       ├── variants/
│       ├── thread_groups/
│       └── experiments/
├── shaders/
│   ├── RAISR.hlsl
│   ├── RAISRShared.hlsl
│   ├── RAISRSharedConfig.hlsli
│   ├── RAISRSharedInput.hlsli
│   ├── RAISRSharedGradient.hlsli
│   ├── RAISRSharedTensor.hlsli
│   ├── RAISRSharedFilter.hlsli
│   ├── RAISRSharedColor.hlsli
│   ├── RAISRSharedDebug.hlsli
│   └── generated/
├── runtime/
│   ├── include/
│   └── src/
├── experiments/
│   └── phase6/
│       ├── run_variant_search.py
│       ├── run_thread_group_search.py
│       ├── run_layout_search.py
│       └── select_shared_variants.py
├── tools/
│   ├── analyze_shared_memory.py
│   ├── inspect_shader_variants.py
│   └── compare_phase6_results.py
├── scripts/
│   └── Run-Phase6GpuValidation.ps1
├── tests/
│   ├── unit/
│   │   └── phase6/
│   ├── integration/
│   └── gpu/
├── outputs/
│   └── phase6/
└── docs/
    ├── phase6_initial_audit.md
    ├── shared_memory_architecture.md
    ├── cooperative_tile_loading.md
    ├── shared_gradient_optimization.md
    ├── thread_group_optimization.md
    ├── phase7_recommendation.md
    └── phase6_report.md
```

Adapt the structure to existing repository conventions.

Reuse existing feature, filter, color, and output implementations wherever possible.

Do not create independent mathematical implementations that unnecessarily diverge from the validated reference.

## 8. Optimization Variant Registry

Maintain the following independently executable variants.

| Variant | Description |
|---|---|
| G0 | Existing direct-load reference |
| G1 | Shared luminance tile |
| G2 | Shared RGB or YCbCr input tile |
| G3 | Shared gradient field |
| G4 | Shared gradient-product field |
| G5 | Separable tensor aggregation |
| G6 | Selected fused shared-memory pipeline |

Each variant must have:

- Unique variant identifier.
- Explicit configuration.
- Shader fingerprint.
- Model compatibility information.
- Thread group dimensions.
- Groupshared memory allocation size.
- Numerical validation status.
- Hardware benchmark results where available.

G0 must remain unchanged.

A variant must be independently selectable through the headless runtime.

Do not use runtime branching inside one shader to switch between major optimization architectures during primary benchmarking.

Prefer compile-time specialization.

## 9. Execution Mapping

Preserve the existing execution model:

```text
One GPU thread:
    One LR pixel
    Four HR output pixels
```

Preserve the established phase mapping:

```text
P0 = (2x,     2y)
P1 = (2x + 1, 2y)
P2 = (2x,     2y + 1)
P3 = (2x + 1, 2y + 1)
```

The dispatch dimensions must be calculated from LR dimensions:

```cpp
const uint32_t groupCountX =
    (inputWidth + groupSizeX - 1) / groupSizeX;

const uint32_t groupCountY =
    (inputHeight + groupSizeY - 1) / groupSizeY;
```

The primary reference thread group remains 8×8.

Do not change execution mapping and shared-memory architecture simultaneously in the initial comparisons.

## 10. Input Halo Calculation

Calculate input halo from the actual active operations.

Define:

```text
R_filter:
    Maximum active filter tap radius

R_gradient:
    Gradient operator radius

R_tensor:
    Structure tensor aggregation radius

R_feature:
    R_gradient + R_tensor

R_color:
    Chroma reconstruction sampling radius
```

The complete required symmetric input halo is:

```text
R_input =
    max(R_filter, R_feature, R_color)
```

Only include feature support when feature extraction is active.

For the existing centered-difference gradient and 3×3 tensor window:

```text
R_gradient = 1
R_tensor   = 1
R_feature  = 2
```

Expected candidate requirements:

| Candidate | Filter Radius | Feature Radius | Color Radius | Input Halo |
|---|---:|---:|---:|---:|
| J0 | 2 | 2 | 1 | 2 |
| J3 | 2 | 2 | 1 | 2 |
| J7 | 2 | 2 | 1 | 2 |
| J9 | 2 | 0 | 1 | 2 |
| J10 | 1 | 0 | 1 | 1 |

Verify these values against actual model definitions and sampling behavior.

Do not assume that every model requires the same halo.

If support is asymmetric in future configurations, calculate left, right, top, and bottom halo requirements independently.

## 11. Shared Tile Dimensions

For a symmetric input halo:

```text
TileWidth =
    GroupWidth + 2 × InputHalo

TileHeight =
    GroupHeight + 2 × InputHalo
```

For the standard 8×8 group and halo two:

```text
TileWidth  = 12
TileHeight = 12
TileSize   = 144 samples
```

FP32 luminance storage requires:

```text
144 × 4 = 576 bytes
```

For J10 with halo one:

```text
TileWidth  = 10
TileHeight = 10
TileSize   = 100 samples
```

FP32 luminance storage requires:

```text
100 × 4 = 400 bytes
```

Generate tile dimensions at compile time from model and shader configuration.

Do not hardcode a 12×12 tile for all candidates.

## 12. Cooperative Tile Loading

Implement cooperative input loading using all threads in the group.

Use the linear group thread index:

```hlsl
uint threadIndex : SV_GroupIndex;
```

Example:

```hlsl
#define GROUP_WIDTH   RAISR_GROUP_SIZE_X
#define GROUP_HEIGHT  RAISR_GROUP_SIZE_Y

#define GROUP_THREADS \
    (GROUP_WIDTH * GROUP_HEIGHT)

#define TILE_WIDTH \
    (GROUP_WIDTH + 2 * RAISR_INPUT_HALO)

#define TILE_HEIGHT \
    (GROUP_HEIGHT + 2 * RAISR_INPUT_HALO)

#define TILE_ELEMENTS \
    (TILE_WIDTH * TILE_HEIGHT)

groupshared float SharedLuma[TILE_ELEMENTS];
```

Conceptual loading implementation:

```hlsl
void LoadSharedLumaTile(
    uint2 groupID,
    uint groupIndex)
{
    int2 groupOrigin =
        int2(groupID) *
        int2(GROUP_WIDTH, GROUP_HEIGHT);

    for (uint i = groupIndex;
         i < TILE_ELEMENTS;
         i += GROUP_THREADS)
    {
        uint tileX = i % TILE_WIDTH;
        uint tileY = i / TILE_WIDTH;

        int2 sourceCoord =
            groupOrigin
            + int2(tileX, tileY)
            - int2(
                RAISR_INPUT_HALO,
                RAISR_INPUT_HALO);

        sourceCoord = clamp(
            sourceCoord,
            int2(0, 0),
            int2(InputSize) - int2(1, 1));

        float4 rgba =
            InputTexture.Load(
                int3(sourceCoord, 0));

        SharedLuma[i] =
            ComputeLuminance(rgba.rgb);
    }
}
```

Adapt this example to the validated input and color conversion implementation.

Do not introduce a new luminance definition.

### 12.1 Loading Requirements

Every logical tile element must be initialized before being consumed.

Ensure:

- No missing tile elements.
- No unintended overlapping writes.
- No out-of-bounds resource accesses.
- No out-of-bounds Groupshared accesses.
- Correct signed coordinate arithmetic.
- Correct image boundary extension.

Use signed coordinates before clamping.

Do not subtract halo offsets from unsigned coordinates.

### 12.2 Cooperative Load Distribution

For an 8×8 group and a 12×12 tile:

```text
Threads:       64
Tile elements: 144
```

A linear strided loading scheme distributes:

```text
48 threads:
    2 elements each

16 threads:
    3 elements each
```

Record the actual cooperative load distribution.

The arithmetic above describes the conceptual schedule, not measured texture memory transactions.

## 13. Synchronization and Partial Thread Groups

This section is mandatory.

The direct-load reference may return immediately for threads whose LR coordinates are outside the image.

A Groupshared shader cannot retain that early-return behavior before required group synchronization.

Incorrect:

```hlsl
if (any(dispatchThreadID.xy >= InputSize))
{
    return;
}

LoadSharedTile();

GroupMemoryBarrierWithGroupSync();
```

Some threads may exit before other threads reach the barrier.

This can produce undefined synchronization behavior.

### 13.1 Required Execution Structure

Use a group-uniform sequence:

```hlsl
[numthreads(
    RAISR_GROUP_SIZE_X,
    RAISR_GROUP_SIZE_Y,
    1)]
void CSMain(
    uint3 groupID : SV_GroupID,
    uint3 groupThreadID : SV_GroupThreadID,
    uint3 dispatchThreadID : SV_DispatchThreadID,
    uint groupIndex : SV_GroupIndex)
{
    bool active =
        all(dispatchThreadID.xy < InputSize);

    LoadSharedLumaTile(
        groupID.xy,
        groupIndex);

    GroupMemoryBarrierWithGroupSync();

    // Additional cooperative stages,
    // if required by the selected variant.

    // All required group barriers must
    // be reached by every group thread.

    if (!active)
    {
        return;
    }

    // Thread-local reconstruction.

    // Write the four HR output pixels.
}
```

The final inactive-thread return is allowed only after the last required group synchronization.

If a later stage introduces another group barrier, move the inactive-thread return accordingly.

### 13.2 Barrier Requirements

Use:

```hlsl
GroupMemoryBarrierWithGroupSync();
```

for producer-consumer dependencies between threads accessing Groupshared memory.

Do not use a memory barrier without the required execution synchronization.

Do not rely on implicit wave lockstep behavior.

Do not place group synchronization inside a branch whose condition differs between threads.

### 13.3 Mandatory Partial Group Tests

Test:

```text
1 × 1
1 × 7
7 × 1
3 × 3
7 × 7
8 × 8
9 × 9
13 × 17
17 × 13
```

Also test dimensions immediately above and below every supported thread group size.

Validate all image corners and partial groups.

Use timeouts and device-removal diagnostics in hardware tests.

## 14. G1 — Shared Luminance Tile

Implement the first shared-memory variant using FP32 luminance storage.

The pipeline is:

```text
Cooperative RGB texture loading

RGB-to-luminance conversion

Groupshared luminance tile

Group synchronization

Thread-local gradient computation

Thread-local structure tensor

Thread-local hash selection

Shared-tile polyphase filtering

Existing chrominance reconstruction

Final output
```

Do not change feature mathematics.

Do not change the filter coefficient layout.

### 14.1 Shared Luminance Access

Implement an explicit local-coordinate accessor:

```hlsl
float LoadSharedLuma(int2 tileCoord)
{
    uint index =
        uint(tileCoord.y) * SHARED_LUMA_STRIDE
        + uint(tileCoord.x);

    return SharedLuma[index];
}
```

All callers must provide coordinates within the initialized tile region.

Validate this through CPU indexing tests and GPU diagnostic fixtures.

The local center coordinate is:

```hlsl
int2 localCenter =
    int2(groupThreadID.xy)
    + int2(
        RAISR_INPUT_HALO,
        RAISR_INPUT_HALO);
```

For each active filter tap:

```hlsl
float sample =
    LoadSharedLuma(
        localCenter + tapOffset);
```

### 14.2 Feature and Filter Reuse

Both feature extraction and polyphase filtering must use the same shared luminance neighborhood where mathematically appropriate.

Do not load a second independent 5×5 luminance patch for filtering.

### 14.3 Expected Benefits

Theoretical benefits include:

- Fewer redundant texture load requests.
- Fewer repeated RGB-to-luminance conversions.
- Potentially lower local patch register pressure.

Potential disadvantages include:

- Groupshared load and store instructions.
- Group synchronization.
- Cooperative loading imbalance.
- Memory bank conflicts.
- Reduced occupancy.

Measure the actual net effect.

## 15. G2 — Shared Color Tile

G1 shares only luminance.

The existing color reconstruction may still read input RGB values to reconstruct chrominance.

Investigate whether sharing color information improves complete reconstruction time.

Implement the following candidate layouts.

### 15.1 G2-A — Shared RGB

```hlsl
groupshared float3 SharedRGB[TILE_ELEMENTS];
```

Cooperatively load RGB values into Groupshared memory.

Derive luminance and chrominance from shared RGB samples.

This may reduce texture loads but can retain repeated color conversions.

### 15.2 G2-B — Shared YCbCr

```hlsl
groupshared float3 SharedYCbCr[TILE_ELEMENTS];
```

Perform the validated RGB-to-YCbCr conversion during cooperative loading.

Reuse:

- Y for feature extraction.
- Y for polyphase filtering.
- Cb and Cr for bilinear chrominance reconstruction.

Preserve the exact established color transformation and chrominance offsets.

### 15.3 G2-C — Separate Component Arrays

```hlsl
groupshared float SharedY[TILE_ELEMENTS];

groupshared float SharedCb[TILE_ELEMENTS];

groupshared float SharedCr[TILE_ELEMENTS];
```

Evaluate structure-of-arrays storage against array-of-structures storage.

Do not assume either layout is universally faster.

### 15.4 G2-D — Separate Luma and Chroma Support

The chrominance path may require a smaller neighborhood than the luminance path.

Investigate:

```text
Luminance tile:
    Group dimensions + luminance halo

Chrominance tile:
    Group dimensions + chrominance halo
```

Where possible, reuse color values already loaded for luminance computation.

Avoid redundant texture loads merely to populate two overlapping shared tiles.

This variant is secondary to G2-B and G2-C.

### 15.5 Numerical Requirements

Moving color conversion before bilinear chrominance interpolation is valid only when the mathematical transformation and actual rounding policy remain compatible.

Preserve the direct-load numerical contract.

Do not introduce sRGB conversion or a different YCbCr matrix.

Do not clip intermediate luminance or chrominance.

Compare raw reconstructed luminance and final RGB separately.

## 16. Boundary Semantics

Preserving image boundary behavior is a critical Phase 6 requirement.

The existing feature pipeline may apply boundary handling at multiple stages:

1. Input luminance sampling.
2. Gradient evaluation.
3. Gradient-field sampling.
4. Structure tensor aggregation.

Do not assume that computing gradients over an extended, clamped luminance tile automatically reproduces the existing gradient-field boundary policy.

For example, these operations are generally different:

```text
A. Compute a gradient at an out-of-image coordinate
   using individually clamped luminance samples.

B. Clamp the gradient coordinate first, then compute
   the gradient at the resulting valid image coordinate.
```

Inspect the original CPU and HLSL implementations to determine the established semantics.

### 16.1 Required Coordinate Handling

If the reference clamps gradient-field coordinates before evaluating the gradient:

```hlsl
int2 validGradientCoord =
    clamp(
        requestedGradientCoord,
        int2(0, 0),
        int2(InputSize) - int2(1, 1));
```

Evaluate the gradient at `validGradientCoord` using the existing luminance boundary behavior.

Do not accidentally evaluate the gradient at `requestedGradientCoord`.

Ensure that the required luminance samples are available in the cooperative tile.

For far-outside positions in a partial group whose clamped gradient neighborhood lies outside that group's tile, do not perform an invalid local access.

Either:

- Initialize only the gradient elements that can be consumed by valid output threads and safely initialize unused elements; or
- Use an explicitly validated reference sampling fallback for those positions.

All threads must still reach required group barriers.

### 16.2 Boundary Validation

Create stage-specific fixtures for:

- Left image edge.
- Right image edge.
- Top image edge.
- Bottom image edge.
- Four image corners.
- One-pixel-wide images.
- One-pixel-high images.
- Images smaller than the feature neighborhood.
- Partial thread groups.

Compare:

```text
Luminance
Gradient X
Gradient Y
Gradient products
Tensor A
Tensor B
Tensor C
Selected hash
Raw output
Final RGB
```

An optimized shader that agrees only in the image interior is not acceptable.

## 17. G3 — Shared Gradient Field

The standard RAISR feature extractor evaluates gradients at each position in a local tensor window.

For a 3×3 tensor window, every LR output thread logically requires nine gradient evaluations.

Adjacent threads reuse many of the same gradient positions.

Implement a shared gradient field.

### 17.1 Gradient Tile Dimensions

Define:

```text
GradientWidth =
    GroupWidth + 2 × TensorRadius

GradientHeight =
    GroupHeight + 2 × TensorRadius
```

For an 8×8 group and tensor radius one:

```text
GradientWidth  = 10
GradientHeight = 10
GradientCount  = 100
```

The luminance tile remains 12×12 when the gradient radius is one.

### 17.2 Gradient Storage

Initial layout:

```hlsl
groupshared float2 SharedGradient[
    GRADIENT_ELEMENTS
];
```

Store:

```text
X = Gx
Y = Gy
```

Alternative layout:

```hlsl
groupshared float SharedGradientX[
    GRADIENT_ELEMENTS
];

groupshared float SharedGradientY[
    GRADIENT_ELEMENTS
];
```

Compare the layouts only after the primary implementation has been validated.

### 17.3 Cooperative Gradient Computation

Conceptual implementation:

```hlsl
void ComputeSharedGradientField(
    uint2 groupID,
    uint groupIndex)
{
    for (uint i = groupIndex;
         i < GRADIENT_ELEMENTS;
         i += GROUP_THREADS)
    {
        uint gx = i % GRADIENT_WIDTH;
        uint gy = i / GRADIENT_WIDTH;

        // Resolve the exact gradient coordinates
        // and reference boundary semantics.

        int2 lumaCenter =
            ResolveGradientLumaCenter(
                groupID,
                int2(gx, gy));

        float2 gradient =
            ComputeReferenceGradientFromSharedLuma(
                lumaCenter);

        SharedGradient[i] = gradient;
    }
}
```

The actual implementation must preserve the reference gradient operator, scale, coordinate convention, and boundary policy.

### 17.4 Synchronization Sequence

```text
Load shared luminance tile

Barrier 1

Compute shared gradient field

Barrier 2

Thread-local tensor aggregation

Thread-local hash selection

Polyphase reconstruction
```

Every group thread must participate in both barriers.

### 17.5 Theoretical Gradient Reuse

For an 8×8 group:

```text
Direct logical gradient evaluations:
    64 × 9 = 576

Shared gradient evaluations:
    10 × 10 = 100
```

This represents an approximately 82.6% reduction in logical gradient evaluations for an interior group.

Actual instruction savings depend on the reference shader's existing optimization and compiler-generated code.

Measure rather than assume the reduction.

## 18. G4 — Shared Gradient-Product Field

A structure tensor requires the following gradient products:

```text
Gxx = Gx × Gx

Gxy = Gx × Gy

Gyy = Gy × Gy
```

Computing a shared gradient field removes repeated gradient calculations but may still require each output thread to compute gradient products independently.

Implement a variant that computes gradient products once per shared gradient position.

### 18.1 Product Storage

Initial layout:

```hlsl
groupshared float3 SharedGradientProducts[
    GRADIENT_ELEMENTS
];
```

Store:

```text
X = Gxx
Y = Gxy
Z = Gyy
```

Alternative layout:

```hlsl
groupshared float SharedGxx[
    GRADIENT_ELEMENTS
];

groupshared float SharedGxy[
    GRADIENT_ELEMENTS
];

groupshared float SharedGyy[
    GRADIENT_ELEMENTS
];
```

### 18.2 Fused Gradient and Product Generation

Compute gradients and their products in the same cooperative stage.

Conceptual implementation:

```hlsl
float2 gradient =
    ComputeReferenceGradientFromSharedLuma(
        lumaCenter);

float gx = gradient.x;
float gy = gradient.y;

SharedGradientProducts[i] =
    float3(
        gx * gx,
        gx * gy,
        gy * gy);
```

Do not allocate a separate shared gradient field unless another enabled operation requires it.

The gradient values may remain thread-local during product generation.

### 18.3 Tensor Aggregation

For every valid output thread:

```hlsl
float3 tensor = 0.0f;

[unroll]
for (int y = -TENSOR_RADIUS;
     y <= TENSOR_RADIUS;
     ++y)
{
    [unroll]
    for (int x = -TENSOR_RADIUS;
         x <= TENSOR_RADIUS;
         ++x)
    {
        float3 products =
            LoadSharedGradientProducts(
                gradientCenter + int2(x, y));

        float weight =
            GetReferenceTensorWeight(x, y);

        tensor += weight * products;
    }
}
```

Preserve the reference Gaussian coefficients and summation convention where practical.

### 18.4 Theoretical Work Reduction

For an 8×8 group:

```text
Direct gradient-product positions:
    64 × 9 = 576

Shared gradient-product positions:
    100
```

Assuming three multiplications per position:

```text
Direct:
    576 × 3 = 1728 multiplications

Shared:
    100 × 3 = 300 multiplications
```

These counts exclude tensor weighting and aggregation.

Inspect actual DXIL before making instruction-count claims.

### 18.5 Synchronization

The G4 architecture should initially require only two cooperative synchronization stages:

```text
Load luminance

Barrier

Compute gradients and products

Barrier

Aggregate tensor and reconstruct
```

Do not unnecessarily separate gradient computation and gradient-product computation into independently synchronized stages.

## 19. G5 — Separable Structure Tensor Aggregation

The existing structure tensor uses a weighted neighborhood of gradient products.

If the exact configured 2D Gaussian kernel is separable, investigate horizontal and vertical aggregation.

Do not assume separability solely because the window is described as Gaussian.

Verify the actual configured coefficients.

### 19.1 Mathematical Eligibility

A separable tensor weighting kernel satisfies:

```text
K(x, y) = Kx(x) × Ky(y)
```

For a 3×3 window:

```text
Tensor =
    sum_y(
        Ky(y) ×
        sum_x(
            Kx(x) ×
            GradientProducts(x, y)))
```

Compare the reconstructed 2D coefficients with the original reference coefficients.

If separability is not supported within the established numerical contract, retain direct 2D aggregation.

Do not replace the existing kernel with an approximate separable kernel during Phase 6.

### 19.2 Horizontal Intermediate Field

For an 8×8 group and a 3×3 tensor window:

```text
Gradient-product field:
    10 × 10

Horizontal aggregation field:
    8 × 10

Final tensor field:
    8 × 8
```

Store the horizontal intermediate:

```hlsl
groupshared float3 SharedTensorHorizontal[
    HORIZONTAL_ELEMENTS
];
```

Compute horizontal aggregation cooperatively.

After synchronization, each output thread performs vertical aggregation.

### 19.3 Synchronization Sequence

```text
Load shared luminance

Barrier 1

Compute shared gradient products

Barrier 2

Compute horizontal tensor aggregation

Barrier 3

Compute vertical tensor aggregation

Compute hash

Apply filter
```

### 19.4 Arithmetic Comparison

For the 8×8 example:

```text
Direct 3×3 aggregation:
    64 × 9 = 576 weighted vector contributions

Shared horizontal aggregation:
    80 × 3 = 240 contributions

Vertical aggregation:
    64 × 3 = 192 contributions

Total separable:
    432 contributions
```

This is a theoretical reduction of 25% relative to direct 2D aggregation after gradient products are shared.

However, the separable implementation adds:

- Intermediate storage.
- Groupshared loads and stores.
- Additional synchronization.
- Different floating-point operation ordering.

For a small 3×3 window, the additional synchronization may exceed the arithmetic benefit.

Do not make G5 the default without actual measurements.

### 19.5 Numerical Validation

Compare tensor components before quantization.

Investigate hash transitions caused by changed floating-point accumulation order.

Use the existing numerical acceptance policy.

Do not introduce threshold snapping or modify trained thresholds.

If the numerical behavior or GPU performance is unacceptable, retain G4.

## 20. Feature-Specific Shared Architectures

Do not execute unnecessary shared-memory stages for feature-disabled configurations.

### 20.1 Full Adaptive Models

For J0 and J3, evaluate:

```text
G0
G1
G2
G3
G4
G5, when mathematically eligible
G6
```

### 20.2 Orientation-Only Models

For J7, evaluate the same applicable shared feature variants.

Preserve:

```text
Tensor A
Tensor B
Tensor C
Orientation calculation
Validated degeneracy policy
```

Do not calculate strength or coherence solely because they exist in the generic implementation.

If orientation degeneracy requires additional mathematical quantities, preserve those exact dependencies.

### 20.3 Non-Adaptive Models

For J9 and J10:

```text
Shared luminance or shared color tile

Group synchronization

Fixed polyphase filtering

Color reconstruction
```

Do not allocate:

- Shared gradient fields.
- Shared gradient-product fields.
- Shared tensor fields.
- Unused feature intermediates.

Do not execute corresponding synchronization stages.

Evaluate:

```text
G0
G1
G2
G6 non-adaptive specialization
```

Use compile-time feature flags.

Do not benchmark meaningless G3–G5 variants for models that do not use gradients or tensors.

## 21. Shared-Memory Capacity Model

Calculate Groupshared memory requirements for every variant.

For a group of width `W`, height `H`, input halo `R`, and tensor radius `Rt`:

```text
L = (W + 2R) × (H + 2R)

G = (W + 2Rt) × (H + 2Rt)
```

The unpadded logical storage requirements are:

```text
Shared luminance:
    4 × L bytes

Shared RGB or YCbCr:
    12 × L bytes

Shared gradient:
    8 × G bytes

Shared gradient products:
    12 × G bytes
```

For separable horizontal aggregation:

```text
HorizontalElements =
    W × (H + 2Rt)

HorizontalBytes =
    12 × HorizontalElements
```

### 21.1 Standard 8×8 Example

For input halo two and tensor radius one:

| Allocation | Logical Size |
|---|---:|
| Luminance tile | 576 B |
| RGB or YCbCr tile | 1,728 B |
| Gradient field | 800 B |
| Gradient-product field | 1,200 B |
| Horizontal tensor field | 960 B |

Example combined allocations:

| Variant | Logical Shared Storage |
|---|---:|
| G1: Luma | 576 B |
| G2: YCbCr | 1,728 B |
| G3: Luma + Gradient | 1,376 B |
| G4: Luma + Products | 1,776 B |
| G5: Luma + Products + Horizontal | 2,736 B |

These are theoretical unpadded storage sizes.

Actual compiled allocation may differ because of layout, padding, alignment, implementation details, and compiler behavior.

### 21.2 Device and Compiler Limits

Validate:

- Supported shader model.
- Thread group size limits.
- Actual compiled Groupshared allocation.
- Applicable Groupshared memory limits.
- Device capability requirements.

Reject unsupported variants.

Do not assume theoretical resource usage guarantees a particular occupancy.

Hardware register allocation and resident thread group limits must be measured or obtained from appropriate tooling.

## 22. Thread Group Optimization

Begin with 8×8 groups for all primary architecture comparisons.

After identifying promising shared-memory variants, evaluate:

```text
8 × 4
4 × 8
8 × 8
16 × 4
4 × 16
16 × 8
8 × 16
16 × 16
32 × 4
32 × 8
```

The mandatory primary search set is:

```text
8 × 8
16 × 8
8 × 16
16 × 16
```

Other dimensions are secondary candidates.

### 22.1 Theoretical Tile Efficiency

For halo two:

| Group | Threads | Luma Tile | Luma Samples/Thread |
|---|---:|---:|---:|
| 8×8 | 64 | 12×12 | 2.2500 |
| 16×8 | 128 | 20×12 | 1.8750 |
| 8×16 | 128 | 12×20 | 1.8750 |
| 16×16 | 256 | 20×20 | 1.5625 |

For halo one:

| Group | Threads | Luma Tile | Luma Samples/Thread |
|---|---:|---:|---:|
| 8×8 | 64 | 10×10 | 1.5625 |
| 16×8 | 128 | 18×10 | 1.40625 |
| 8×16 | 128 | 10×18 | 1.40625 |
| 16×16 | 256 | 18×18 | 1.265625 |

Larger groups reduce theoretical halo overhead per thread.

However, they may also increase:

- Groupshared allocation per group.
- Synchronization costs.
- Register pressure.
- Scheduling granularity.
- Partial-group inefficiency.
- Occupancy limitations.

Do not select the largest group solely because its halo ratio is smallest.

### 22.2 Shape Comparison

Compare horizontal and vertical group shapes independently.

For example:

```text
16 × 8

8 × 16
```

Both have 128 threads and the same unpadded symmetric tile sample count.

They may nevertheless produce different memory access, execution scheduling, and output-store behavior.

Measure both.

## 23. Cooperative Loading Strategy Search

Evaluate loading strategies only after the primary linear implementation passes numerical validation.

### 23.1 L0 — Linear Strided Loading

```hlsl
for (uint i = groupIndex;
     i < TILE_ELEMENTS;
     i += GROUP_THREADS)
{
    LoadTileElement(i);
}
```

This is the mandatory baseline.

### 23.2 L1 — Core and Halo Loading

Each thread loads its corresponding core luminance sample.

Selected threads cooperatively load:

- Left halo.
- Right halo.
- Top halo.
- Bottom halo.
- Corner halo regions.

Avoid duplicate writes and missing halo elements.

Do not place required group synchronization inside conditional loading branches.

### 23.3 L2 — Row-Oriented Loading

Investigate a row-oriented loading schedule intended to produce contiguous X-coordinate accesses.

Compare actual generated instructions and performance.

### 23.4 L3 — Generated Compile-Time Load Schedule

Optionally generate a small fixed loading schedule for selected group and tile dimensions.

The compiler may eliminate unnecessary integer division, modulo, or loop-control operations.

Do not manually duplicate a large number of fragile dimension-specific implementations.

Generate and validate the schedule from common configuration data.

## 24. Groupshared Memory Layout Optimization

Investigate memory layouts after establishing a working shared-memory reference.

### 24.1 Array of Structures

Examples:

```hlsl
groupshared float2 SharedGradient[COUNT];

groupshared float3 SharedProducts[COUNT];
```

### 24.2 Structure of Arrays

Examples:

```hlsl
groupshared float SharedGx[COUNT];

groupshared float SharedGy[COUNT];
```

and:

```hlsl
groupshared float SharedGxx[COUNT];

groupshared float SharedGxy[COUNT];

groupshared float SharedGyy[COUNT];
```

### 24.3 Padded Row Stride

Investigate:

```text
Padding = 0
Padding = 1
Padding = 2
Padding = 4
```

Example:

```hlsl
#define SHARED_LUMA_STRIDE \
    (TILE_WIDTH + RAISR_SHARED_PADDING)

groupshared float SharedLuma[
    SHARED_LUMA_STRIDE * TILE_HEIGHT
];
```

The logical coordinate width remains `TILE_WIDTH`.

Padding must not modify spatial coordinate calculations.

Do not read uninitialized padding elements.

### 24.4 Bank Conflict Investigation

Use hardware profiling counters when available.

Do not declare a particular stride bank-conflict-free solely from theoretical bank-count assumptions.

Actual behavior depends on:

- GPU architecture.
- Access width.
- Compiler lowering.
- Wave execution width.
- Access pattern.
- Shared-memory organization.

Select padding and layout based on actual measured performance.

Avoid increasing shared-memory usage without evidence of a benefit.

## 25. Register Pressure Optimization

The original direct-load implementation may materialize a luminance patch in thread-local storage.

The shared-memory implementation should avoid unnecessarily copying the complete tile neighborhood into a large per-thread array.

Prefer:

```hlsl
float4 result = 0.0f;

[unroll]
for (uint tap = 0;
     tap < RAISR_FILTER_TAPS;
     ++tap)
{
    float sample =
        LoadSharedLuma(
            localCenter
            + RAISR_TAP_OFFSETS[tap]);

    float4 weight =
        FilterWeights[
            hash * RAISR_FILTER_TAPS + tap];

    result = mad(sample, weight, result);
}
```

Evaluate:

- Fully unrolled filtering.
- Compiler-selected loop handling.
- Explicit generated tap expressions.

Preserve coefficient ordering and numerical behavior within the established tolerances.

Do not reduce register pressure by changing filtering precision.

Do not infer physical register counts solely from DXIL temporary values.

Use vendor-specific shader profiling information where available.

## 26. Sparse Filter Compatibility

Support explicit active tap offsets from the Phase 5 model format.

The shared-memory filter must not assume a dense square kernel.

Use:

```text
weights[hash][active_tap][phase]
```

Preserve:

- Active tap count.
- Canonical tap ordering.
- Signed tap offsets.
- Sparse support geometry.
- Four-phase coefficient layout.

For D13, execute only the 13 active filtering taps.

For S9, execute only the nine active filtering taps.

Do not expand sparse runtime weights to a zero-padded 5×5 buffer.

The shared input tile may still contain values required by feature extraction even when those positions are not used by the filter.

## 27. Chrominance Reconstruction

Preserve the established half-pixel bilinear chrominance reconstruction.

For the output phases:

```text
P0: (-0.25, -0.25)
P1: (+0.25, -0.25)
P2: (-0.25, +0.25)
P3: (+0.25, +0.25)
```

The shared color variant must reconstruct chrominance using the same LR samples and interpolation weights as the direct-load reference.

Do not introduce:

- Different interpolation coordinates.
- Hardware sampler approximation without validation.
- Chroma sharpening.
- Chroma filtering by the learned luma coefficients.
- Intermediate chroma clipping.

Preserve final output behavior:

```text
Raw filtered luminance

Bilinearly reconstructed chrominance

YCbCr-to-RGB conversion

Final RGB saturation

Alpha = 1
```

Validate all four phases independently.

## 28. G6 — Fused Shared-Memory Pipeline

After G1–G5 have been evaluated, construct selected fused variants.

A potential adaptive architecture is:

```text
Cooperative YCbCr loading

Barrier

Cooperative gradient-product generation

Barrier

Thread-local tensor aggregation

Thread-local hash selection

Sparse or dense polyphase filtering

Shared chrominance reconstruction

Final output
```

A potential non-adaptive architecture is:

```text
Cooperative YCbCr loading

Barrier

Fixed polyphase filtering

Shared chrominance reconstruction

Final output
```

Do not assume that the most complex shared-memory implementation is the fastest.

The selected G6 configuration may use:

- Shared luminance rather than shared color.
- Direct tensor aggregation rather than separable aggregation.
- No additional shared feature field.
- A smaller thread group.
- A different cooperative loading strategy.

Choose using measured evidence.

### 28.1 Shared Allocation Lifetime

Investigate reuse of Groupshared allocations only when data lifetimes do not overlap.

Luminance values remain necessary for final filtering and may also be needed for chrominance reconstruction depending on the layout.

Do not overwrite shared luminance or color data before all consumers finish.

If aliasing shared storage between stages, establish the required synchronization and lifetime guarantees.

Do not introduce unsafe memory aliasing merely to reduce declared storage size.

### 28.2 Synchronization Minimization

Remove a barrier only after proving that no inter-thread producer-consumer dependency requires it.

Do not remove barriers based solely on successful execution on one GPU.

Correct synchronization must not depend on an assumed wave width or execution order.

## 29. Shader Configuration

Extend the existing shader specialization configuration.

Example:

```hlsl
#define RAISR_USE_GROUPSHARED       1

#define RAISR_SHARED_VARIANT        4

#define RAISR_GROUP_SIZE_X          8
#define RAISR_GROUP_SIZE_Y          8

#define RAISR_INPUT_HALO            2
#define RAISR_TENSOR_RADIUS         1
#define RAISR_GRADIENT_RADIUS       1

#define RAISR_SHARED_COLOR_MODE     0
#define RAISR_SHARED_LAYOUT         0
#define RAISR_SHARED_PADDING        0

#define RAISR_FILTER_TAPS          13

#define RAISR_ANGLE_BINS            8
#define RAISR_STRENGTH_BINS         3
#define RAISR_COHERENCE_BINS        2
```

These values are illustrative.

Generate actual definitions from validated model metadata and the selected shader variant.

### 29.1 Compile-Time Feature Selection

Use compile-time conditions to remove unused stages.

For example:

```hlsl
#if RAISR_HAS_ADAPTIVE_FEATURES

    // Generate feature data.

#endif
```

Non-adaptive models must not declare unnecessary Groupshared feature arrays.

The generated DXIL must be inspected to verify that unnecessary operations were eliminated.

### 29.2 Specialization Identity

Include:

- Model feature configuration.
- Active tap offsets.
- Shared-memory variant.
- Thread group dimensions.
- Input halo.
- Tensor radius.
- Gradient radius.
- Shared-memory layout.
- Shared-memory stride.
- Color storage mode.
- Cooperative loading strategy.
- Compiler options.
- Shader source fingerprint.

Do not reuse an incompatible cached pipeline.

## 30. Runtime Integration

Extend the existing headless runtime and `raisr::Upscaler` interface.

Allow independent selection of:

- Model.
- Shader variant.
- Thread group dimensions.
- Input format.
- Output format.
- Benchmark timing mode.

Example workload configuration:

```toml
[[workloads]]
name = "j3_g4_8x8"

model = "outputs/phase5/models/j3"
variant = "shared_gradient_products"

group_size_x = 8
group_size_y = 8

input_format = "rgba16f"
output_format = "rgba16f"

input_width = 1920
input_height = 1080

warmup = 100
iterations = 500
repetitions = 3
```

The resource format values above are illustrative.

Use the actual frozen benchmark contract for primary comparisons.

### 30.1 Dispatch Validation

The runtime must derive dispatch dimensions from the selected shader's thread group dimensions.

Do not retain hardcoded 8×8 dispatch calculations when running 16×8 or 16×16 variants.

Validate the runtime configuration against compiled shader metadata.

Reject mismatched configurations.

### 30.2 Runtime Restrictions

Do not:

- Compile shaders inside measured dispatch intervals.
- Reload model coefficients between measured iterations.
- Allocate Groupshared-related GPU resources per dispatch unnecessarily.
- Introduce intermediate textures for shared feature data.
- Add additional compute passes to the primary single-dispatch architecture.

Groupshared feature data must remain local to the thread group.

## 31. Numerical Reference Strategy

Maintain the following comparison levels.

### R-CPU

The existing CPU model-specific reference.

Use it to validate mathematical reconstruction.

### R-GPU

The corresponding Phase 5 direct-load FP32 shader.

Use it to isolate numerical changes introduced by shared-memory optimization.

### G-GPU

The Phase 6 shared-memory variant using identical model coefficients and feature definitions.

Compare G-GPU against both references where applicable.

Do not compare a Phase 6 candidate against an unrelated Phase 5 model.

## 32. Stage-by-Stage GPU Validation

Provide diagnostic variants that export:

```text
Loaded luminance tile

Loaded RGB or YCbCr tile

Shared gradients

Shared gradient products

Horizontal tensor aggregation

Final structure tensor

Selected hash

Raw reconstructed luminance

Final RGB output
```

Diagnostic execution is separate from performance measurements.

For shared fields that overlap across groups, export:

- Core per-pixel results; or
- Group-specific tile dumps with explicit coordinates.

Do not allow overlapping diagnostic writes to introduce data races.

Validate diagnostic output against matching CPU references.

## 33. Fixed-Hash Validation

Before validating complete adaptive inference, test filtering using externally supplied fixed hash maps.

This isolates:

- Cooperative input loading.
- Shared-memory indexing.
- Sparse tap mapping.
- Coefficient indexing.
- Phase placement.
- Chroma reconstruction.
- Output storage.

Validate every mandatory shared-memory architecture.

Use diagnostic models that activate one tap or one phase at a time.

Test image corners and partial groups.

Do not proceed to full-pipeline performance benchmarks while fixed-hash correctness remains unresolved.

## 34. Feature Validation

Compare optimized feature values against the corresponding direct-load reference.

Report:

- Gradient X error.
- Gradient Y error.
- Gradient-product errors.
- Tensor A/B/C errors.
- Orientation error.
- Strength error, where active.
- Coherence error, where active.
- Per-pixel hash agreement.

For J7, compare only active feature values and quantities required by the degeneracy policy.

For J9 and J10, verify that the selected hash is always zero.

### 34.1 Hash Boundary Behavior

The historical reference exhibited orientation-boundary hash mismatches on adversarial fixtures.

Phase 6 must not conceal existing discrepancies.

Distinguish:

- Historical CPU-versus-GPU boundary mismatches.
- New direct-load-versus-shared-memory mismatches.
- Mismatches caused by separable aggregation order.
- Unexpected feature calculation defects.

For every newly introduced mismatch, record:

- Pixel coordinate.
- Reference feature values.
- Optimized feature values.
- Reference hash.
- Optimized hash.
- Distance from the relevant threshold.
- Reconstruction impact.

Do not introduce threshold offsets, snapping, or approximate hashing to force agreement.

### 34.2 Acceptance Policy

Freeze numerical acceptance criteria before evaluating final variants.

For optimizations preserving operation order and feature mathematics, target exact hash-map agreement with the direct-load reference.

Require exact classification away from numerical feature boundaries.

If an intentionally reordered aggregation path creates classified boundary differences, evaluate it under a separately documented acceptance policy.

Do not relax an existing acceptance criterion after observing a failed result merely to approve a faster variant.

## 35. Complete Reconstruction Validation

Evaluate:

- Raw luminance parity.
- Final RGB parity.
- Maximum absolute error.
- Mean absolute error.
- RMSE.
- PSNR difference.
- SSIM difference.
- Per-phase error.
- Boundary-specific error.
- Constant-input response.
- Affine ramp response where applicable.

Preserve the existing validated Phase 3 and Phase 5 tolerances where applicable.

Initial regression targets for matching-hash RGBA32F inference may include:

```text
Raw luma:
    atol = 1e-5
    rtol = 1e-5

Final RGB:
    atol = 2e-5
    rtol = 1e-5
```

Use the actual established project contract when it is more specific.

These are proposed starting values, not permission to replace previously validated requirements.

### 35.1 Practical Resource Formats

For RGBA16F or RGBA8 inputs, use CPU reference inputs with equivalent storage quantization.

For lower-precision output formats, account for the defined storage conversion.

Do not classify expected storage quantization as shared-memory numerical regression.

## 36. Synthetic and Natural-Image Workloads

Reuse existing Phase 5 fixtures.

Include:

- Constant luminance.
- Saturated colors.
- Horizontal and vertical gradients.
- Diagonal gradients.
- Slanted edges.
- Checkerboards.
- Siemens stars.
- Zone plates.
- Thin lines.
- Impulses.
- Repeating textures.
- Random noise.
- Mixed synthetic scenes.
- Small images.
- Odd dimensions.

When natural images or rendered images are available, include representative examples.

Do not require natural-image dataset availability to validate mathematical equivalence between direct-load and shared-memory implementations.

Natural-image production-quality approval remains a separate unresolved gate.

## 37. GPU Benchmark Protocol

Use the frozen Phase 5 benchmark contract.

Maintain identical:

- GPU adapter.
- Driver.
- Model fingerprint.
- Input image.
- Input dimensions.
- Output dimensions.
- Input format.
- Output format.
- Queue type.
- Timing boundaries.
- Barrier policy.
- Resource reuse policy.
- Warm-up procedure.

The intended primary comparison is:

```text
Phase 5 direct-load shader

versus

Phase 6 Groupshared shader
```

Only the intended shader implementation parameter may change.

### 37.1 Primary Resolution

```text
LR input:
    1920 × 1080

HR output:
    3840 × 2160
```

### 37.2 Additional Resolutions

Evaluate finalists at:

```text
640 × 360   → 1280 × 720

960 × 540   → 1920 × 1080

1280 × 720  → 2560 × 1440

1920 × 1080 → 3840 × 2160
```

Optionally evaluate:

```text
2560 × 1440 → 5120 × 2880

3840 × 2160 → 7680 × 4320
```

Use higher resolutions only when supported by the hardware and available memory.

### 37.3 Benchmark Repetitions

Preserve the frozen contract.

If the established defaults remain:

```text
Warm-up dispatches:       100

Measured dispatches:      500

Independent repetitions:  3
```

use those values for primary comparisons.

For inexpensive screening experiments, a shorter benchmark is acceptable if clearly identified.

Rebenchmark finalists using the complete protocol.

### 37.4 Performance Metrics

Report:

- Minimum GPU time.
- Median GPU time.
- Mean GPU time.
- Standard deviation.
- p1.
- p95.
- p99.
- Output megapixels per second.
- Speedup relative to the corresponding G0 reference.
- Relative execution-time reduction.
- Independent-run variability.

Calculate:

```text
Speedup =
    G0_time / Optimized_time
```

and:

```text
TimeReduction =
    1 - Optimized_time / G0_time
```

Do not compare timing results obtained from different resource formats or GPUs as a direct architectural speedup.

## 38. Benchmark Experiment Matrix

Use a staged search to avoid an unnecessarily large Cartesian product.

### Stage A — Direct-Load Baseline

Benchmark:

```text
J0 / G0
J3 / G0
J7 / G0
J9 / G0
J10 / G0
```

Use the existing 8×8 group.

### Stage B — Input Sharing

Evaluate:

```text
J0 / G1
J3 / G1
J7 / G1
J9 / G1
J10 / G1
```

Then evaluate selected G2 color-sharing variants.

Keep thread group size fixed.

### Stage C — Gradient Reuse

Evaluate:

```text
J0 / G3
J3 / G3
J7 / G3
```

Use the validated shared luminance implementation.

### Stage D — Gradient-Product Reuse

Evaluate:

```text
J0 / G4
J3 / G4
J7 / G4
```

Compare against G1 and G3.

### Stage E — Tensor Aggregation

Where the reference tensor kernel is separable, evaluate:

```text
J0 / G5
J3 / G5
J7 / G5
```

Compare against G4.

### Stage F — Thread Group Search

For shortlisted architectures, evaluate:

```text
8×8
16×8
8×16
16×16
```

Add secondary group configurations where justified.

Also evaluate corresponding G0 shaders at the same group sizes.

Separate thread group improvements from Groupshared memory improvements.

### Stage G — Layout Search

Evaluate:

- Array of structures.
- Structure of arrays.
- Selected padding values.
- Cooperative loading strategies.

Use the most promising architectures from earlier stages.

### Stage H — Fused Pipeline

Construct G6 candidates using measured findings.

### Stage I — Final Validation

Revalidate numerical correctness of each selected G6 variant.

Execute full benchmark repetitions.

Generate final performance results.

## 39. Bandwidth-Limitation Analysis

Retain the Phase 4.5 diagnostic workloads:

```text
WriteOnly

ReadAndReplicate

Nearest

Bilinear

Bicubic

FixedHashRAISR

FullRAISR
```

Use them to interpret measured shared-memory performance.

A workload may remain output-bandwidth-limited even after substantial reductions in feature arithmetic.

Do not interpret a lack of GPU time improvement as proof that arithmetic reuse failed.

Likewise, do not claim reduced arithmetic is a practical speedup without measured timing evidence.

### 39.1 Full Reconstruction Priority

Use complete reconstruction dispatch time as the primary practical metric.

Diagnostic shaders may help reveal:

- Feature computation cost.
- Filter computation cost.
- Input load behavior.
- Output storage limitations.

Do not replace complete inference timing with a diagnostic shader timing when selecting a practical production architecture.

### 39.2 Input Texture Cache

Investigate whether G0 already benefits significantly from texture cache reuse.

Groupshared memory may reduce logical texture load instructions without proportionally reducing physical memory traffic.

Report hardware cache and throughput counters where available.

Do not describe theoretical tile reuse as measured VRAM traffic reduction.

## 40. Hardware Profiling

Where supported, investigate:

- GPU execution time.
- Texture load instruction count.
- Groupshared load and store instructions.
- Shared-memory bank conflicts.
- Register usage.
- Occupancy.
- Resident thread groups.
- Synchronization stalls.
- Memory throughput.
- Cache utilization.
- Arithmetic utilization.
- Instruction scheduling.
- Output-store behavior.

Use appropriate vendor-specific profiling tools.

RenderDoc and PIX may be used for resource and dispatch verification.

Do not require every profiling tool to be available.

Record unavailable counters explicitly.

### 40.1 Profiling Restrictions

Profiling runs may have different performance characteristics from ordinary benchmark runs.

Keep profiling measurements separate from primary benchmark timing.

Do not mix:

```text
Normal execution

Debug-layer execution

Graphics capture execution

Hardware-counter profiling execution
```

in one performance comparison series.

## 41. Shader Instruction Analysis

Inspect DXIL for representative variants.

Record:

- Texture loads.
- Groupshared loads.
- Groupshared stores.
- Group synchronization operations.
- Floating-point multiplication.
- Floating-point multiply-add.
- Integer indexing operations.
- Division and modulo used for tile indexing.
- Loop-control instructions.
- Transcendental operations.
- Output UAV stores.

Verify:

- Feature-disabled shaders remove unnecessary stages.
- Sparse shaders execute only active filter taps.
- Cooperative loading uses the intended tile size.
- Groupshared declarations match the selected architecture.
- No unexpected intermediate GPU resources are introduced.

DXIL inspection is supporting evidence.

It is not a substitute for hardware timing or physical register allocation data.

## 42. Memory Access and Arithmetic Cost Model

Generate a theoretical cost model for each model and shared-memory variant.

Include:

- Group dimensions.
- Thread count.
- Input halo.
- Input tile dimensions.
- Gradient tile dimensions.
- Tensor intermediate dimensions.
- Logical texture loads.
- Logical Groupshared loads.
- Logical Groupshared stores.
- Gradient evaluations.
- Gradient-product evaluations.
- Tensor aggregation contributions.
- Filter MAC count.
- Color conversion count.
- Group synchronization count.
- Groupshared memory allocation.

Separate:

```text
Theoretical operation counts

Compiler-generated instruction counts

Measured hardware counters

Measured GPU execution time
```

Do not combine these categories into unsupported performance claims.

Account for partial groups separately when calculating complete-frame costs.

## 43. Numerical and Performance Trade-Off Analysis

For every variant, report:

- Numerical validation status.
- Hash agreement.
- Reconstruction quality difference.
- Groupshared allocation.
- Synchronization count.
- Median GPU time.
- p95.
- Relative speedup.
- Measurement uncertainty.

Classify variants as:

```text
VALIDATED_FASTER

VALIDATED_EQUIVALENT_PERFORMANCE

VALIDATED_SLOWER

NUMERICAL_VALIDATION_FAILED

PERFORMANCE_INCONCLUSIVE

NOT_EXECUTED
```

A faster variant with unresolved numerical defects must not be selected.

A slower shared-memory variant may still be useful for understanding architectural behavior.

Do not conceal negative optimization results.

## 44. Per-Model Architecture Selection

Select an appropriate shader implementation for each validated model.

Do not require all models to use the same shared-memory architecture.

Potential outcomes include:

```text
J0:
    Shared gradient products

J3:
    Shared gradient products

J7:
    Shared luminance or gradient products

J9:
    Shared color tile

J10:
    Direct load or shared luminance
```

These are examples, not predetermined conclusions.

Use actual measurements.

### 44.1 Direct-Load Retention

If G0 is faster than every shared-memory variant for a specific model, retain G0 as the recommended implementation.

This is a valid Phase 6 outcome.

Groupshared memory usage is not itself an acceptance criterion.

### 44.2 Candidate Quality Status

Phase 6 must preserve the quality characteristics of the corresponding Phase 5 model.

Do not upgrade a provisional Phase 5 model to a production-approved profile merely because the optimized shader is faster.

## 45. Performance Targets

Retain the project's aspirational performance goals:

| Profile | 1080p-to-4K Target |
|---|---:|
| Ultra Fast | 0.25 ms |
| Fast | 0.50 ms |
| Balanced | 0.75 ms |
| Quality | 1.50 ms |

These are roadmap-level goals rather than mandatory Phase 6 pass/fail thresholds.

Measure progress using the actual selected model, resource format, and GPU.

Do not compare the historical RGBA32F timing directly against a newly optimized RGBA16F timing and attribute the entire difference to shared-memory optimization.

The primary Phase 6 speedup is relative to a format-matched and model-matched direct-load baseline.

## 46. Automated Tests

Preserve all existing Phase 0 through Phase 5 tests.

Add the following test categories.

### 46.1 Tile Configuration Tests

Verify:

- Tile dimension calculation.
- Halo calculation.
- Gradient field dimensions.
- Tensor intermediate dimensions.
- Shared-memory byte calculations.
- Padded strides.
- Supported group sizes.

### 46.2 Cooperative Loading Tests

Implement CPU-side schedule validation.

Verify that:

- Every required tile element is initialized.
- No tile element has unintended duplicate writers.
- All local coordinates are valid.
- Signed halo coordinate arithmetic is correct.
- Partial groups remain safe.
- Padded rows are handled correctly.

Test every supported thread group and cooperative loading strategy.

### 46.3 Feature Boundary Tests

Validate:

- Clamped luminance sampling.
- Gradient-coordinate handling.
- Gradient-field boundary behavior.
- Tensor-window boundary behavior.
- Small-image behavior.
- Corner behavior.

### 46.4 Gradient Reuse Tests

Validate:

- Shared gradient values.
- Shared gradient products.
- Structure tensor components.
- Complete hash maps.

Compare against the scalar CPU reference and the existing direct-load GPU reference.

### 46.5 Separable Tensor Tests

Verify:

- Mathematical separability eligibility.
- Horizontal intermediate correctness.
- Vertical aggregation correctness.
- Boundary semantics.
- Numerical differences caused by operation ordering.

### 46.6 Sparse Filter Tests

Verify:

- S25.
- D13.
- S9.
- Active tap indexing.
- Phase ordering.
- Fixed-hash filtering.
- Complete inference.

### 46.7 Feature-Disabled Tests

Verify:

- Orientation-only execution.
- Non-adaptive execution.
- Constant hash selection.
- Absence of unnecessary shared stages.
- Correct reduced halo.
- Correct shader configuration.

### 46.8 Synchronization Tests

Execute:

- Partial thread groups.
- One-pixel-wide images.
- One-pixel-high images.
- Odd dimensions.
- Repeated dispatches.

Ensure tests detect hangs, timeouts, and device removal.

Passing numerical output on a single image is insufficient evidence of correct synchronization.

### 46.9 Runtime Tests

Verify:

- Variant selection.
- Model compatibility.
- Shader fingerprint validation.
- Thread group metadata validation.
- Correct dispatch dimensions.
- Benchmark configuration parsing.
- Unsupported configuration rejection.

## 47. End-to-End Smoke Test

Implement a deterministic Phase 6 smoke test using existing trained model packages.

The smoke test must:

1. Load a validated Phase 5 model.
2. Generate a direct-load shader configuration.
3. Generate a Groupshared shader configuration.
4. Compile both variants.
5. Prepare a small deterministic input.
6. Execute fixed-hash inference.
7. Validate intermediate shared data.
8. Execute complete inference.
9. Compare CPU and GPU outputs.
10. Execute a short benchmark.
11. Generate structured numerical and timing results.

Where hardware is available, include at least:

```text
J0 / G4

J3 / G4

J7 / G4

J9 / G1

J10 / G1
```

The exact variant list may be adapted to the implementation status.

GPU-dependent steps must be marked as skipped or blocked when hardware is unavailable.

Do not require model retraining.

## 48. Continuous Integration

Extend the existing CI workflow.

Required validation categories:

| Environment | Validation |
|---|---|
| Linux | Portable Python and configuration tests |
| Windows | Python, C++, shader compilation, runtime build |
| WARP, if supported | Selected functional GPU tests |
| Hardware GPU | Complete numerical validation and performance benchmarks |

Compile representative configurations covering:

- Dense adaptive filtering.
- Sparse adaptive filtering.
- Orientation-only filtering.
- Non-adaptive filtering.
- Halo one.
- Halo two.
- 8×8 groups.
- 16×8 groups.
- 8×16 groups.
- 16×16 groups.
- Shared luminance.
- Shared gradient products.
- Shared color.
- Separable aggregation when applicable.

Do not use WARP performance measurements as hardware GPU performance evidence.

Report actual execution statuses.

## 49. Hardware Execution Package

Extend the workstation execution procedure.

Provide a single PowerShell entry point where practical:

```powershell
.\scripts\Run-Phase6GpuValidation.ps1
```

The script name is proposed and may be adapted to repository conventions.

The script must support:

1. Dependency verification.
2. Model package verification.
3. Shader compilation.
4. Release build.
5. Existing regression tests.
6. Shared-memory numerical tests.
7. Direct-load baseline reproduction.
8. Variant benchmarks.
9. Thread group benchmarks.
10. Result aggregation.
11. Final report generation.

Support selecting a hardware adapter.

Record:

- GPU name.
- Driver version.
- Source revision.
- Model fingerprints.
- Shader fingerprints.
- Benchmark contract version.
- Resource formats.
- Actual commands executed.
- Logs and exit codes.

Stop performance ranking for configurations that fail numerical validation.

Do not report script generation as successful hardware execution.

## 50. Command-Line and Experiment Tools

Provide reproducible commands using the existing project conventions.

Illustrative examples:

### 50.1 Inspect Shared-Memory Requirements

```powershell
uv run python tools/analyze_shared_memory.py `
    --model outputs/phase5/models/j3 `
    --group-size 8 8 `
    --variant shared_gradient_products
```

### 50.2 Execute Variant Search

```powershell
uv run python experiments/phase6/run_variant_search.py `
    --config configs/phase6/experiments/variant_search.toml `
    --output outputs/phase6/variant_search
```

### 50.3 Execute Thread Group Search

```powershell
uv run python experiments/phase6/run_thread_group_search.py `
    --config configs/phase6/experiments/thread_group_search.toml `
    --output outputs/phase6/thread_group_search
```

### 50.4 Benchmark a Selected Variant

```powershell
RAISRStudio.exe `
    --headless `
    --benchmark `
    --config configs/phase6/experiments/final_benchmark.toml `
    --output-dir outputs/phase6/benchmarks
```

### 50.5 Aggregate Results

```powershell
uv run python tools/compare_phase6_results.py `
    --baseline outputs/phase6/reference `
    --benchmarks outputs/phase6/benchmarks `
    --output outputs/phase6/final
```

Adapt exact syntax to existing executable and CLI capabilities.

Do not add duplicate command-line frameworks.

## 51. Experiment Reproducibility

Every experiment must have an independently identifiable configuration.

Record:

- Candidate model identifier.
- Model fingerprint.
- Shared-memory variant.
- Shader fingerprint.
- Compiler version.
- Compiler options.
- Thread group dimensions.
- Input halo.
- Tile dimensions.
- Shared-memory layout.
- Padding.
- Cooperative loading strategy.
- Synchronization stage count.
- GPU adapter.
- Driver.
- Input and output formats.
- Input workload fingerprint.
- Queue type.
- Timing boundaries.
- Barrier and resource reuse policies.
- Source revision.

Preserve existing experiment artifacts.

Do not overwrite historical measurements unintentionally.

## 52. Output Artifacts

Generate the following proposed structure:

```text
outputs/phase6/
├── audit/
├── reference/
│   ├── model_manifest.json
│   ├── numerical_results.csv
│   └── direct_load_timings.csv
├── cost_model/
│   ├── shared_memory_requirements.csv
│   ├── tile_efficiency.csv
│   └── operation_counts.csv
├── shader_compilation/
│   ├── compilation_report.json
│   └── instruction_summary.csv
├── numerical_validation/
│   ├── fixed_hash_results.csv
│   ├── feature_results.csv
│   ├── hash_agreement.csv
│   ├── boundary_results.csv
│   └── reconstruction_errors.csv
├── variant_search/
│   ├── configurations/
│   └── timings.csv
├── thread_group_search/
│   ├── configurations/
│   └── timings.csv
├── layout_search/
│   └── timings.csv
├── profiling/
│   ├── hardware_counters.json
│   └── captures/
├── benchmarks/
│   ├── environment.json
│   ├── benchmark_contract.json
│   ├── raw_timings.csv
│   └── summary.csv
└── final/
    ├── candidate_comparison.csv
    ├── selected_variants.json
    ├── phase7_candidates.json
    └── performance_summary.json
```

Generate measurement files only from actual executed experiments.

Do not populate missing GPU measurements with zero or theoretical estimates.

Do not create empty result files and report them as completed experiment artifacts.

Hardware counter artifacts are required only when actual counters are available.

## 53. Selected Variant Manifest

Generate a machine-readable manifest describing the recommended shader implementation for every retained model.

Illustrative example:

```json
{
  "model_id": "J3",
  "model_fingerprint": "...",
  "variant": "shared_gradient_products",
  "shader_fingerprint": "...",
  "group_size": [8, 8, 1],
  "input_halo": 2,
  "luma_tile": [12, 12],
  "gradient_tile": [10, 10],
  "shared_memory_bytes": 1776,
  "group_barriers": 2,
  "coefficient_precision": "float32",
  "arithmetic_precision": "float32",
  "shared_precision": "float32",
  "numerical_validation_status": "not_executed",
  "direct_load_median_ms": null,
  "optimized_median_ms": null,
  "speedup": null,
  "production_approval": "blocked"
}
```

This example does not establish that G4 or an 8×8 group has been selected.

Replace values using actual validated configuration and measurement results.

The reported Groupshared allocation must distinguish logical storage estimates from compiler-reported allocation.

## 54. Documentation Requirements

Create:

```text
docs/shared_memory_architecture.md
```

Document:

- G0–G6 variants.
- Tile dimensions.
- Input halo.
- Shared-memory data flow.
- Synchronization stages.
- Feature-specific specialization.
- Dense and sparse compatibility.

Create:

```text
docs/cooperative_tile_loading.md
```

Document:

- Cooperative loading schedules.
- Signed coordinate arithmetic.
- Partial thread groups.
- Boundary extension.
- Synchronization requirements.
- CPU-side schedule verification.

Create:

```text
docs/shared_gradient_optimization.md
```

Document:

- Gradient reuse.
- Gradient-product reuse.
- Structure tensor aggregation.
- Separable kernel eligibility.
- Theoretical operation reductions.
- Numerical validation.
- Actual measured performance.

Create:

```text
docs/thread_group_optimization.md
```

Document:

- Group dimensions.
- Halo overhead.
- Groupshared allocation.
- Memory layout.
- Padding.
- Measured execution time.
- Occupancy and hardware counters where available.
- Selected per-model configurations.

## 55. Phase 6 Report

Create:

```text
docs/phase6_report.md
```

Include:

1. Executive summary.
2. Initial repository audit.
3. Phase 5 GPU readiness status.
4. Benchmark contract.
5. Frozen candidate models.
6. Direct-load baseline measurements.
7. Shared-memory architecture overview.
8. Cooperative loading validation.
9. Input halo calculations.
10. Boundary semantics validation.
11. Partial thread group validation.
12. G1 shared luminance results.
13. G2 shared color results.
14. G3 shared gradient results.
15. G4 shared gradient-product results.
16. G5 separable tensor results.
17. G6 fused architecture results.
18. Feature-disabled model results.
19. Sparse filtering compatibility.
20. Thread group search.
21. Cooperative loading strategy search.
22. Memory layout and padding search.
23. Groupshared memory allocation.
24. Shader instruction analysis.
25. CPU/GPU numerical validation.
26. Hash agreement analysis.
27. Reconstruction quality regression.
28. Hardware benchmark results.
29. Bandwidth limitation analysis.
30. Hardware profiling results.
31. Statistical performance uncertainty.
32. Selected implementation per model.
33. Rejected or slower variants.
34. Automated test results.
35. Remaining limitations.
36. Phase 7 recommendations.
37. Final acceptance status.

Distinguish clearly:

```text
Implemented

Compiled

Numerically validated

Hardware benchmarked

Theoretical

Measured

Provisional

Blocked
```

Do not classify unexecuted hardware experiments as complete.

## 56. Preparation for Phase 7

Phase 7 will investigate FP16 filter coefficient storage and coefficient memory layout optimization.

Create:

```text
docs/phase7_recommendation.md
```

For each retained model and selected Phase 6 implementation, provide:

- Model identifier.
- Model fingerprint.
- Shader fingerprint.
- Active tap count.
- Shared hash count.
- Phase-specific filter count.
- FP32 coefficient storage.
- Current coefficient buffer layout.
- Current Groupshared layout.
- Thread group dimensions.
- Measured execution time.
- Measured memory-related bottlenecks.
- Known numerical sensitivities.
- Maximum coefficient magnitude.
- Coefficient norm statistics.
- FP32 DC constraint residual.

### 56.1 Future Weight Layout

The existing coefficient representation is:

```hlsl
StructuredBuffer<float4> FilterWeights;
```

A possible Phase 7 representation is:

```hlsl
StructuredBuffer<uint2> PackedFilterWeights;
```

Each `uint2` can contain four packed FP16 coefficient values.

The future filtering path may unpack these values to FP32 and retain FP32 accumulation.

Do not implement this conversion during Phase 6.

### 56.2 Small Coefficient Banks

J9 and J10 have extremely small coefficient banks.

Phase 7 should investigate whether they benefit more from:

- Packed FP16 structured buffers.
- FP32 constant buffers.
- Read-only constant-oriented storage.
- Compile-time embedded weights, where appropriate.

Do not assume that coefficient compression improves these already small models.

Preserve the validated Phase 6 FP32 implementation for comparison.

### 56.3 Numerical Considerations

Prepare for evaluating FP16 coefficient conversion effects on:

- Reconstruction quality.
- Maximum raw luminance error.
- DC response.
- First-moment residual where applicable.
- Phase bias.
- Output clipping.
- Coefficient quantization sensitivity.

Do not normalize or modify exported weights during Phase 6.

## 57. Acceptance Criteria

### 57.1 Readiness

- [ ] Actual Phase 5 completion status is audited.
- [ ] Candidate models and fingerprints are recorded.
- [ ] Phase 5 direct-load shaders remain available.
- [ ] Benchmark contract is verified.
- [ ] Direct-load GPU baselines are measured when hardware is available.

### 57.2 Cooperative Loading

- [ ] Model-specific input halo is calculated correctly.
- [ ] Shared tile dimensions are calculated correctly.
- [ ] Cooperative loading initializes all required elements.
- [ ] Signed coordinate handling is correct.
- [ ] Partial thread groups are safe.
- [ ] Required synchronization is group-uniform.
- [ ] Boundary behavior matches the reference.

### 57.3 Shared-Memory Variants

- [ ] G1 shared luminance is implemented.
- [ ] G2 shared color is implemented.
- [ ] G3 shared gradient is implemented.
- [ ] G4 shared gradient products are implemented.
- [ ] G5 is implemented or explicitly rejected based on mathematical eligibility or measured results.
- [ ] Selected fused G6 variants are implemented.
- [ ] Dense and sparse filters remain supported.
- [ ] Orientation-only models remain supported.
- [ ] Non-adaptive models bypass feature computation.
- [ ] No unnecessary intermediate GPU images are introduced.

### 57.4 Numerical Validation

- [ ] CPU-side tile schedule tests pass.
- [ ] Fixed-hash GPU tests pass where hardware is available.
- [ ] Shared intermediate values match validated references.
- [ ] Boundary fixtures pass.
- [ ] Partial group fixtures pass.
- [ ] Unexpected hash mismatches are resolved.
- [ ] Raw luminance differences remain within the validated numerical contract.
- [ ] Final RGB differences remain within the validated numerical contract.
- [ ] Phase mapping remains correct.
- [ ] Original model coefficients remain unchanged.

### 57.5 Performance Evaluation

- [ ] G0 direct-load baselines are available.
- [ ] Major shared-memory variants are benchmarked.
- [ ] Mandatory thread group configurations are benchmarked.
- [ ] Selected memory layouts are benchmarked.
- [ ] Actual shared-memory allocation is documented.
- [ ] Synchronization costs are investigated.
- [ ] Bandwidth limitations are investigated.
- [ ] Measurement uncertainty is reported.
- [ ] Per-model implementation selection is evidence-based.
- [ ] Slower and rejected variants are documented.

### 57.6 Integration

- [ ] Headless variant selection is operational.
- [ ] Thread group configuration is validated.
- [ ] Shader specialization fingerprints are correct.
- [ ] Benchmark automation is operational.
- [ ] Workstation validation script is available.
- [ ] Existing regression tests are executed.
- [ ] GPU-dependent test statuses are reported accurately.

### 57.7 Documentation

- [ ] Shared-memory architecture is documented.
- [ ] Cooperative loading is documented.
- [ ] Synchronization requirements are documented.
- [ ] Gradient reuse is documented.
- [ ] Thread group experiments are documented.
- [ ] Phase 6 report is complete.
- [ ] Phase 7 recommendations are complete.

## 58. Completion Policy

Distinguish the following completion levels.

### Level A — Shared-Memory Infrastructure Complete

Shared-memory architectures, configuration generation, CPU-side indexing tests, runtime integration, and available shader compilation tests are complete.

This level may be reached without hardware execution.

Record unavailable hardware-dependent validation explicitly.

### Level B — GPU Numerical Validation Complete

The selected shared-memory variants have executed on supported hardware.

They satisfy the model-specific numerical validation contract.

Image boundaries, partial groups, sparse support, and feature-disabled configurations have been validated.

### Level C — GPU Performance Evaluation Complete

Actual hardware timings are available for:

- Direct-load references.
- Major shared-memory architectures.
- Selected thread group configurations.
- Final optimized variants.

A measured per-model implementation recommendation has been produced.

This is the primary Phase 6 completion target.

### Level D — Production Integration Approved

The selected implementation satisfies the required numerical, performance, and independent image-quality requirements.

Natural-image and rendered-image production validation remains subject to the broader project approval gates.

Do not claim production approval based on synthetic-only evidence.

## 59. Hardware Unavailability Policy

If the development environment cannot execute Direct3D 12 hardware workloads:

- Complete available CPU-side tests.
- Implement shared-memory variants.
- Compile shaders where DXC is available.
- Generate numerical validation fixtures.
- Prepare model-specific benchmark configurations.
- Provide exact workstation execution commands.
- Record the hardware execution blocker.

Use:

```text
GPU_NUMERICAL_VALIDATION_BLOCKED

GPU_PERFORMANCE_EVALUATION_BLOCKED
```

Do not repeatedly generate additional planning documents instead of executing available tests.

Do not report measured performance improvement without actual hardware results.

## 60. Final Deliverables

Provide:

1. Phase 6 readiness audit.
2. Frozen candidate model manifest.
3. Preserved Phase 5 direct-load shaders.
4. Model-specific halo calculation.
5. Cooperative Groupshared tile loading.
6. Shared luminance implementation.
7. Shared color implementation.
8. Shared gradient implementation.
9. Shared gradient-product implementation.
10. Separable tensor aggregation implementation or documented rejection.
11. Selected fused shared-memory implementations.
12. Thread group specialization.
13. Shared-memory layout specialization.
14. Sparse filter compatibility.
15. Feature-disabled specialization.
16. Boundary semantics validation.
17. Partial thread group validation.
18. CPU-side cooperative loading tests.
19. GPU numerical validation results.
20. Theoretical cost models.
21. Shader instruction analysis.
22. Hardware benchmark results.
23. Hardware profiling results where available.
24. Per-model selected implementation manifest.
25. Headless runtime integration.
26. Workstation GPU validation script.
27. Automated regression tests.
28. Technical documentation.
29. Phase 6 implementation report.
30. Phase 7 optimization recommendations.

## 61. Final Implementation Directive

Throughout Phase 6:

- Preserve the original CPU reference.
- Preserve the Phase 5 direct-load GPU reference.
- Preserve frozen model coefficients.
- Preserve feature thresholds.
- Preserve sparse tap ordering.
- Preserve coordinate conventions.
- Preserve phase mapping.
- Preserve boundary semantics.
- Preserve color reconstruction behavior.
- Preserve FP32 arithmetic.
- Preserve FP32 coefficient storage.
- Preserve FP32 Groupshared storage.
- Validate every cooperative producer-consumer dependency.
- Keep group barriers uniform across all threads.
- Validate partial thread groups.
- Avoid unnecessary synchronization.
- Avoid unnecessary shared-memory allocation.
- Avoid redundant local patch storage.
- Separate theoretical reuse from measured speedup.
- Separate thread group changes from shared-memory architecture changes.
- Keep benchmark conditions comparable.
- Retain slower variants as documented negative results.
- Avoid model retraining.
- Avoid premature FP16 conversion.
- Avoid approximate feature hashing.
- Avoid fabricated benchmark results.

Phase 6 is successful when the project has numerically validated, hardware-measured, and reproducible evidence identifying the most efficient direct-load or Groupshared implementation for each retained Phase 5 model.

A valid result may select the direct-load architecture for models that do not benefit from Groupshared memory.

Do not begin Phase 7 performance comparison until the selected Phase 6 FP32 implementations have established numerical reference outputs and measured hardware baselines, or the remaining hardware-validation blockers have been explicitly reviewed.
