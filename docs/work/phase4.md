# Phase 4 — Direct3D 12 Validation and Visualization Application

## 1. Objective

Implement an interactive Direct3D 12 application for evaluating, visualizing, benchmarking, and debugging the RAISR super-resolution algorithm.

The application will serve as the primary development and validation environment for subsequent GPU optimization phases.

Phase 3 established the HLSL FP32 reference implementation and GPU numerical validation infrastructure. Phase 4 must transform these components into a reusable application that allows developers to inspect reconstruction quality and GPU execution behavior interactively.

The primary objectives are:

- Provide interactive RAISR inference.
- Compare RAISR against conventional spatial upscaling methods.
- Support runtime model selection.
- Visualize reconstruction artifacts.
- Inspect individual pixels and output phases.
- Visualize feature hashes and structure tensors.
- Measure GPU execution time accurately.
- Support reproducible benchmark execution.
- Support RenderDoc and PIX debugging.
- Provide a common evaluation environment for future shader optimizations.

The application should be treated as an engineering development tool rather than a consumer-facing image editing application.

Use **RAISR Studio** as the provisional application name.

## 2. Prerequisites

Before beginning implementation, review:

- `docs/phase0_report.md`
- `docs/phase1_report.md`
- `docs/phase2_report.md`
- `docs/phase3_recommendation.md`
- `docs/phase3_report.md`
- `docs/shader_architecture.md`
- `docs/shader_model_format.md`
- `docs/shader_integration.md`
- `docs/shader_numerical_validation.md`

Inspect the actual Phase 3 implementation.

Verify:

1. Existing CPU reference tests.
2. Existing HLSL compilation tests.
3. Existing GPU numerical validation results.
4. Supported model configurations.
5. Shader resource bindings.
6. Model coefficient layout.
7. GPU timestamp implementation.
8. Existing Direct3D 12 infrastructure.
9. Available diagnostic shader variants.
10. Unresolved numerical and platform-specific issues.

Do not assume that every Phase 3 acceptance criterion has been satisfied.

If mandatory Phase 3 correctness issues remain unresolved, address them before using the affected shader as the reference implementation.

Create:

```text
docs/phase4_initial_audit.md
```

Document the actual repository state, available components, measured results, and unresolved blockers.

## 3. Development Status and Production Restrictions

The Phase 2 recommended V3 model was evaluated using synthetic data only.

The preferred configuration is:

| Parameter | Value |
|---|---|
| Algorithm | V3 |
| Upscaling factor | 2× |
| Filter domain | LR |
| Filter size | 5×5 |
| Structure tensor window | 3×3 |
| Angle bins | 8 |
| Strength bins | 3 |
| Coherence bins | 2 |
| Shared hash buckets | 48 |
| Phase-specific filters | 192 |
| Coefficient storage | FP32 |
| Coefficient table size | 18.75 KiB |
| Accumulation | FP32 |
| LR halo | 2 |

The actual validated Phase 3 model and shader configuration must take precedence over this table.

Natural-image validation remains a prerequisite for production model approval.

Phase 4 may be completed without production-approved model coefficients.

However, the application must explicitly identify unapproved models as experimental or provisional.

Do not describe the application as a production-quality game upscaler merely because it executes successfully on a GPU.

## 4. Scope

### 4.1 In Scope

- Native Windows desktop application.
- Direct3D 12 rendering and compute integration.
- Dear ImGui-based user interface.
- Image loading and saving.
- LR/HR image pair management.
- Runtime model selection.
- RAISR shader execution.
- Bilinear interpolation.
- Bicubic interpolation.
- Nearest-neighbor interpolation.
- Optional Lanczos interpolation.
- Interactive image comparison.
- Synchronized pan and zoom.
- Pixel inspection.
- Feature hash visualization.
- Structure tensor visualization.
- Reconstruction error visualization.
- GPU timestamp measurements.
- Automated benchmark execution.
- Image quality metric calculation.
- Model metadata inspection.
- RenderDoc and PIX integration.
- Automated application-level tests.
- Technical documentation.

### 4.2 Out of Scope

Do not implement the following as part of Phase 4:

- Comprehensive filter size optimization.
- Comprehensive hash-count optimization.
- Groupshared memory optimization.
- FP16 coefficient packing.
- Integer coefficient quantization.
- Approximate feature hashing.
- Wave intrinsic optimization.
- Production artifact suppression.
- Temporal super-resolution.
- Motion vector processing.
- Arbitrary scaling ratios.
- HDR output.
- Vulkan integration.
- Unity integration.
- Unreal Engine integration.
- Production SDK packaging.
- Video editing functionality.

These features remain assigned to subsequent phases.

Do not introduce unrelated changes to the validated Phase 3 reference shader.

## 5. Technology Stack

Use the following technologies.

| Component | Technology |
|---|---|
| Programming language | C++20 |
| Graphics API | Direct3D 12 |
| Window management | Win32 |
| Shader language | HLSL |
| Shader compiler | DXC |
| Shader Model | Existing Phase 3 target, initially 6.2 |
| GUI | Dear ImGui |
| Build system | CMake |
| Image decoding | Windows Imaging Component |
| GPU timing | D3D12 timestamp queries |
| Graphics debugging | RenderDoc and PIX |
| Test framework | Existing project framework and CTest |
| Evaluation tools | Existing Python environment |

Use Windows 10/11 as the target application platform, subject to the selected Windows SDK and runtime requirements.

Pin third-party dependency versions.

Use the repository's existing dependency-management strategy where possible.

Do not introduce a large application framework solely for window management or GUI rendering.

Keep the application architecture suitable for integration into other graphics applications in later phases.

## 6. Repository Structure

Extend the existing repository using the following proposed structure.

```text
RAISR/
├── CMakeLists.txt
├── CMakePresets.json
├── shaders/
│   ├── RAISR.hlsl
│   ├── ...
│   ├── baseline/
│   │   ├── Nearest.hlsl
│   │   ├── Bilinear.hlsl
│   │   ├── Bicubic.hlsl
│   │   └── Lanczos.hlsl
│   └── visualization/
│       ├── Present.hlsl
│       ├── Compare.hlsl
│       ├── Difference.hlsl
│       ├── HashVisualization.hlsl
│       └── FeatureVisualization.hlsl
├── runtime/
│   ├── include/
│   │   └── raisr/
│   │       ├── Model.h
│   │       ├── ModelMetadata.h
│   │       ├── ShaderParameters.h
│   │       ├── Upscaler.h
│   │       ├── UpscalerConfiguration.h
│   │       └── GpuProfiler.h
│   └── src/
│       ├── Model.cpp
│       ├── ModelMetadata.cpp
│       ├── Upscaler.cpp
│       └── GpuProfiler.cpp
├── samples/
│   └── D3D12/
│       ├── CMakeLists.txt
│       ├── main.cpp
│       ├── Application.h
│       ├── Application.cpp
│       ├── Window.h
│       ├── Window.cpp
│       ├── graphics/
│       ├── imaging/
│       ├── evaluation/
│       ├── benchmarking/
│       ├── capture/
│       └── ui/
├── configs/
│   └── phase4/
│       ├── application.toml
│       └── benchmarks/
├── tools/
│   ├── ...
│   └── compare_application_results.py
├── tests/
│   ├── ...
│   └── application/
├── benchmarks/
├── models/
├── assets/
│   └── synthetic/
├── outputs/
│   └── phase4/
└── docs/
    ├── phase4_initial_audit.md
    ├── application_architecture.md
    ├── application_usage.md
    ├── gpu_benchmarking.md
    ├── image_quality_inspection.md
    ├── graphics_capture.md
    └── phase4_report.md
```

Adapt the proposed structure to the existing repository.

Reuse Phase 3 components wherever practical.

Do not create a second independent implementation of the RAISR mathematical core.

## 7. Application Architecture

Separate the application into the following logical layers.

```text
Application / Dear ImGui
          |
          v
Image and Model Management
          |
          v
Evaluation and Benchmarking
          |
          v
Upscaler Runtime Interface
          |
          v
Direct3D 12 Execution Layer
          |
          v
HLSL Compute Shaders
```

The GUI must not directly own the mathematical implementation of any upscaling algorithm.

The runtime must remain usable independently of the interactive application.

### 7.1 Core Modules

Implement or reuse the following components.

| Component | Responsibility |
|---|---|
| Application | Main loop and application state |
| Window | Win32 window and input handling |
| D3D12Context | Device, queue, and command infrastructure |
| SwapChain | Presentation and resizing |
| DescriptorAllocator | Descriptor lifetime management |
| ImageManager | Image loading and texture ownership |
| ModelManager | Model discovery, validation, and selection |
| Upscaler | Common inference interface |
| PipelineCache | Compute pipeline management |
| ComparisonRenderer | Image comparison and presentation |
| GpuProfiler | GPU timestamp management |
| BenchmarkRunner | Reproducible performance experiments |
| QualityEvaluator | Reconstruction metric calculation |
| CaptureManager | Graphics capture integration |
| UserInterface | Dear ImGui panels |

Avoid unnecessary abstraction.

Do not introduce a complete general-purpose rendering engine or frame graph unless an existing project component already provides one.

## 8. Direct3D 12 Infrastructure

Reuse the Phase 3 validation harness infrastructure where appropriate.

The application must support:

- DXGI adapter enumeration.
- Direct3D 12 device creation.
- Feature and format support validation.
- Command queue creation.
- Command allocator management.
- Command list management.
- Fence synchronization.
- Swap-chain creation.
- Descriptor heaps.
- Root signatures.
- Compute pipeline states.
- Graphics pipeline states for presentation.
- Resource uploads.
- Resource transitions.
- GPU readback.
- Timestamp query heaps.

### 8.1 Queue Architecture

Use a direct command queue for the initial interactive application.

A direct queue can execute both graphics and compute commands and simplifies presentation and resource synchronization.

The existing Phase 3 compute-queue validation harness may remain unchanged.

Do not introduce asynchronous compute or cross-queue synchronization as a mandatory Phase 4 feature.

Separate timing reports by queue type when comparing Phase 3 and Phase 4.

### 8.2 Adapter Selection

Support adapter selection through command-line arguments and application startup configuration.

```text
--adapter-index
--adapter-name
--warp
```

Display the active adapter information:

- Adapter name.
- Vendor ID.
- Device ID.
- Dedicated video memory.
- Shader Model support.
- Supported texture formats.
- Driver information, where available.

Use a supported hardware GPU by default.

WARP may be used for functional testing.

Do not treat WARP results as representative hardware GPU performance.

### 8.3 Debug Layer

Support the Direct3D 12 debug layer when available.

Provide an optional GPU-based validation mode.

Do not enable GPU-based validation during normal performance benchmarks.

Record the debug-layer configuration in benchmark metadata.

### 8.4 Resource Lifetime

Implement explicit resource ownership and lifetime management.

Resources referenced by submitted command lists must remain valid until the corresponding GPU work completes.

Avoid releasing or replacing:

- Input textures.
- Output textures.
- Model coefficient buffers.
- Pipeline state objects.
- Descriptor allocations.
- Upload buffers.

while they are still in use by the GPU.

Use deferred destruction or fence-associated lifetime tracking.

Do not call a full GPU idle wait every frame merely to simplify resource management.

## 9. Window and Presentation

Create a native Win32 desktop application.

Support:

- Window resizing.
- Maximization.
- Minimize and restore.
- High-DPI displays.
- Mouse input.
- Keyboard input.
- Mouse wheel zoom.
- Drag-and-drop image loading.
- Application shutdown.
- Swap-chain recreation when required.

Use at least double buffering.

Triple buffering may be used if appropriate.

Document the selected presentation configuration.

### 9.1 Resolution Independence

The application window dimensions must be independent of the RAISR input and output texture dimensions.

For example:

```text
Input texture:  1920 × 1080
Output texture: 3840 × 2160
Window size:   1600 × 900
```

Resizing the application window must not silently change the upscaling workload.

Display scaling is a visualization operation, not part of the RAISR reconstruction algorithm.

### 9.2 Presentation Color Handling

Define an explicit SDR presentation pipeline.

Distinguish:

- Algorithm input color representation.
- Algorithm output color representation.
- Display conversion.
- Swap-chain format.
- GUI color representation.

Avoid applying sRGB encoding or decoding twice.

The visual presentation path must not modify numerical evaluation textures.

Image metrics must be calculated from reconstruction data, not from the final composited swap-chain image.

## 10. Image Management

Implement a reusable image management subsystem.

### 10.1 Supported Image Formats

Support at least:

- PNG.
- JPEG.
- BMP.
- TIFF.

Use Windows Imaging Component for supported formats.

Preserve floating-point fixtures generated by the previous phases through the existing binary or NumPy-compatible validation format.

Do not silently convert floating-point reference data into 8-bit images before numerical evaluation.

OpenEXR and full HDR image support remain optional future extensions.

### 10.2 Input Modes

Support the following modes.

**Single LR Image**

Load an LR image and generate upscaled outputs using the selected methods.

No ground-truth reconstruction metric is required in this mode.

**Paired LR/HR Images**

Load an LR input image and its corresponding HR reference image.

Validate:

```text
HR width  = LR width × 2
HR height = LR height × 2
```

Reject inconsistent image pairs.

**HR Source with Generated LR Input**

Load an HR image and generate a corresponding LR image using a documented degradation operator.

For controlled comparisons, reuse the existing Python degradation pipeline or implement and validate an equivalent operator.

Do not describe an unvalidated GPU downsampling implementation as equivalent to the Phase 2 training degradation.

### 10.3 Image Metadata

Display:

- File path.
- Image dimensions.
- Source format.
- GPU texture format.
- Color representation.
- Bit depth.
- Input mode.
- Associated HR reference.
- Degradation profile, when applicable.

### 10.4 Texture Formats

Support the Phase 3 numerical reference configuration:

```text
DXGI_FORMAT_R32G32B32A32_FLOAT
```

Where supported, also expose independently selectable experimental resource formats:

```text
DXGI_FORMAT_R16G16B16A16_FLOAT
DXGI_FORMAT_R8G8B8A8_UNORM
```

Format changes must not silently alter the selected model or feature thresholds.

Check required SRV, UAV, and typed-store format capabilities.

Reject unsupported resource configurations with clear diagnostics.

Treat changes in texture precision separately from changes in filter coefficient precision.

### 10.5 Image Saving

Support saving:

- Original LR image.
- Ground-truth HR image.
- Reconstructed HR image.
- Comparison images.
- Absolute error maps.
- Feature visualization images.
- Raw floating-point reconstruction data.

PNG export is intended for visual inspection.

Lossless floating-point export must remain available for numerical comparison.

## 11. Model Management

Implement a runtime model manager using the existing Phase 2 and Phase 3 runtime model format.

Discover model packages containing:

```text
metadata.json
weights_fp32.bin
```

Use the existing model loader and validation rules.

Do not introduce a competing model format.

### 11.1 Model Discovery

Support:

- Configurable model search directories.
- Explicit model package loading.
- Recursive discovery where enabled.
- Model list refresh.
- User-selected active models.

Search paths must not depend on hardcoded workstation directories.

### 11.2 Model Inspection

Display the following model properties:

- Model identifier.
- Model fingerprint.
- Algorithm variant.
- Filter domain.
- Feature domain.
- Upscale factor.
- Filter dimensions.
- Gradient operator.
- Structure tensor window.
- Gaussian weights.
- Angle bins.
- Strength bins.
- Coherence bins.
- Feature thresholds.
- Shared hash count.
- Phase-specific filter count.
- Coefficient precision.
- Coefficient table size.
- Solver configuration.
- Training dataset provenance.
- Validation status.

Clearly identify synthetic-only models.

### 11.3 Runtime Compatibility

A model may be selected only when a compatible shader configuration is available.

The application must verify:

- Algorithm variant.
- Filter dimensions.
- Hash dimensions.
- Feature definitions.
- Coefficient layout.
- Threshold representation.
- Required shader specialization.

Do not silently load a model into an incompatible shader.

### 11.4 Shader Specialization Cache

Support the three Phase 2 V3 configurations:

| Profile | Hash Layout | Buckets | Filters |
|---|---|---:|---:|
| Preferred | 8×3×2 | 48 | 192 |
| Alternative | 12×3×2 | 72 | 288 |
| Full | 24×3×3 | 216 | 864 |

Load precompiled compatible shader bytecode where available.

Runtime compilation may be supported as a developer feature.

Cache compiled shader and pipeline state combinations using a key containing all shader-affecting configuration values.

Separate the trained model fingerprint from the shader specialization fingerprint.

Models with compatible shader configurations may reuse the same pipeline state where appropriate.

Do not compile a new shader every frame.

### 11.5 Model Switching

When switching models:

1. Validate the selected model.
2. Obtain a compatible shader.
3. Create or reuse the pipeline state.
4. Upload the coefficient buffer.
5. Update model parameters.
6. Invalidate affected reconstruction outputs.
7. Schedule reconstruction using the new model.

Keep old GPU resources alive until pending work completes.

Handle model loading failures without terminating the application.

### 11.6 Model Reloading

Provide a manual model reload command.

This allows a newly trained model to be evaluated without restarting RAISR Studio.

Automatic filesystem watching is optional.

If implemented, avoid reloading partially written model packages.

## 12. Common Upscaler Interface

Introduce a common execution interface for spatial upscaling algorithms.

The exact C++ interface may be adapted to the existing runtime architecture.

Example:

```cpp
enum class UpscaleMethod
{
    Nearest,
    Bilinear,
    Bicubic,
    Lanczos,
    RAISR
};

struct UpscaleDescription
{
    uint32_t inputWidth;
    uint32_t inputHeight;

    uint32_t outputWidth;
    uint32_t outputHeight;

    DXGI_FORMAT inputFormat;
    DXGI_FORMAT outputFormat;
};

class IUpscaler
{
public:
    virtual ~IUpscaler() = default;

    virtual bool Initialize(
        const UpscaleDescription& description) = 0;

    virtual void Record(
        ID3D12GraphicsCommandList* commandList,
        const UpscaleResources& resources) = 0;

    virtual const char* GetName() const = 0;
};
```

`UpscaleResources` must be defined according to the existing descriptor and resource management infrastructure.

The example specifies the intended separation of responsibilities rather than a mandatory final API.

The runtime must be usable by:

- The interactive application.
- The automated benchmark runner.
- Application integration tests.
- Future graphics engine integrations.

Do not require Dear ImGui to execute an upscaling operation.

## 13. Supported Upscaling Algorithms

### 13.1 Nearest Neighbor

Implement nearest-neighbor upscaling.

Use it for:

- Pixel-level inspection.
- Phase debugging.
- Coordinate validation.
- Basic performance comparison.

### 13.2 Bilinear

Implement a bilinear compute shader.

Preserve the established half-pixel coordinate convention.

Provide a manual interpolation reference path.

A hardware linear-sampler implementation may be provided as a separate baseline.

Document any numerical differences between the two paths.

### 13.3 Bicubic

Implement a bicubic compute shader.

Document:

- Cubic kernel definition.
- Kernel parameter.
- Coordinate convention.
- Boundary handling.
- Normalization.
- Output clipping policy.

Validate against the corresponding CPU interpolation implementation.

Do not use an undocumented bicubic kernel while claiming equivalence to the Python reference.

### 13.4 Lanczos

Lanczos upscaling is an optional but useful baseline.

If implemented:

- Use a documented support radius.
- Preserve half-pixel sampling.
- Validate normalization.
- Document boundary handling.
- Compare against a CPU reference.

Lanczos must not delay the mandatory RAISR, bilinear, and bicubic integration.

### 13.5 RAISR

Integrate the validated Phase 3 FP32 V3 shader.

Preserve:

- One LR pixel per thread.
- One shared feature hash per LR pixel.
- Four phase-specific output pixels.
- Model-defined feature thresholds.
- Model-defined Gaussian weights.
- FP32 coefficients.
- FP32 arithmetic.
- Existing boundary semantics.
- Existing color reconstruction.
- Single-dispatch raw inference.

Do not silently modify the validated Phase 3 shader.

### 13.6 Future Algorithm Registration

Design the method registry so that later phases can introduce:

```text
RAISR Reference FP32
RAISR Reduced Filter
RAISR Shared Luma
RAISR Shared Gradients
RAISR FP16 Weights
RAISR Fast Hash
RAISR Artifact Suppression
```

These names are future examples.

Do not display unimplemented algorithms as operational methods.

## 14. Reconstruction Scheduling

The application must distinguish reconstruction execution from presentation.

For a static input image, do not unnecessarily execute the RAISR shader every display frame.

Reconstruction must be invalidated when:

- The input image changes.
- The selected method changes.
- The selected model changes.
- Relevant shader parameters change.
- The output format changes.
- The reconstruction configuration changes.
- The user requests reconstruction.

Changing zoom, pan, comparison layout, or GUI visibility must not invalidate the reconstruction result.

### 14.1 Execution Modes

Provide two execution modes.

**On Demand**

Execute reconstruction only when relevant input state changes.

Use this as the default interactive mode.

**Continuous**

Execute the selected upscaler repeatedly.

Use this mode for interactive GPU profiling and future continuous rendering workloads.

### 14.2 Benchmark Execution

The benchmark runner must explicitly schedule its own dispatches.

Do not use the ordinary GUI frame loop as the primary automated benchmarking mechanism.

Maintain separate metrics for:

- Upscaler execution time.
- Display rendering time.
- GUI rendering time.
- Complete application frame time.

## 15. User Interface

Use Dear ImGui with the appropriate Win32 and Direct3D 12 backends.

Provide a compact development-oriented layout.

Docking support may be used if compatible with the selected Dear ImGui configuration.

The initial UI does not require a custom visual theme.

### 15.1 Main Menu

Provide:

```text
File
    Open LR Image
    Open HR Reference
    Open Image Pair
    Open Model
    Save Result
    Save Comparison
    Exit

View
    Single View
    Side-by-Side
    Split Comparison
    Difference
    Pixel Grid
    Debug Visualization

Model
    Select Model
    Reload Model
    Inspect Metadata
    Inspect Filters

Benchmark
    Run Benchmark
    Run Benchmark Suite
    Stop Benchmark
    Export Results

Tools
    Generate Synthetic Pattern
    Reconstruct
    Capture GPU Frame
    Reload Shaders

Help
    Application Information
    Documentation
```

Menu names may be adjusted to match the actual implementation.

Do not expose nonfunctional commands without clearly identifying them as unavailable.

### 15.2 Configuration Panel

Display controls for:

- Input image.
- HR reference image.
- Primary upscaling method.
- Comparison method.
- Active model.
- Input format.
- Output format.
- Execution mode.
- Comparison mode.
- Debug visualization mode.

### 15.3 Model Panel

Display:

- Model metadata.
- Hash configuration.
- Filter dimensions.
- Filter table size.
- Feature thresholds.
- Coefficient precision.
- Training provenance.
- Model validation status.

### 15.4 Performance Panel

Display:

- Current GPU execution time.
- Rolling median GPU execution time.
- Minimum GPU execution time.
- Recent 95th percentile.
- Output resolution.
- Output megapixels per second.
- Selected input and output formats.
- Number of compute dispatches.

Do not label the application frame rate as the upscaler's execution performance.

### 15.5 Quality Panel

When an HR reference is available, display:

- PSNR.
- SSIM.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.
- Per-phase reconstruction statistics.
- Block-boundary error metrics, where available.

When no HR reference is available, display these values as unavailable.

Do not calculate ground-truth PSNR using another interpolation method as a substitute reference without clearly labeling the different comparison.

## 16. Interactive Image Viewer

Implement a dedicated image viewer suitable for detailed image-quality inspection.

### 16.1 Required Controls

Support:

- Mouse-wheel zoom.
- Mouse-drag panning.
- Fit-to-window.
- Actual-pixel-size view.
- Reset view.
- Zoom around the cursor.
- Synchronized comparison views.
- Pixel coordinate display.

Provide convenient zoom presets:

```text
25%
50%
100%
200%
400%
800%
1600%
```

Support higher zoom values where useful for pixel inspection.

### 16.2 Display Sampling

Provide selectable display sampling:

```text
Nearest
Linear
```

Use nearest-neighbor display sampling for pixel-level inspection.

Display sampling must not modify the reconstructed image data.

Do not accidentally apply an additional sharpening or smoothing filter to numerical evaluation outputs.

### 16.3 Pixel Grid

Provide an optional pixel grid at sufficiently high zoom levels.

Distinguish:

- Individual HR pixels.
- LR-equivalent 2×2 output blocks.
- Current selected output phase.

The grid is a visualization overlay.

It must not modify reconstruction textures.

## 17. Image Comparison Modes

Implement multiple comparison modes.

### 17.1 Single Image

Display the selected input or output image.

Allow selection of:

- LR input.
- HR ground truth.
- Nearest-neighbor output.
- Bilinear output.
- Bicubic output.
- RAISR output.
- Other available algorithm outputs.

### 17.2 Side-by-Side Comparison

Display two output images simultaneously.

Synchronize:

- Pan.
- Zoom.
- Image coordinates.
- Selected pixel.

Allow arbitrary combinations of available methods.

### 17.3 Split Comparison

Display two images in a shared viewport separated by a draggable boundary.

Support:

- Vertical split.
- Horizontal split.

Both images must use the same image-space coordinate mapping.

The split operation must not introduce resampling differences between methods.

### 17.4 Alternating Comparison

Provide an optional comparison mode that alternates between two images.

Allow manual switching using a keyboard shortcut.

Automatic switching at a configurable interval may be supported.

Do not confuse alternating static comparisons with temporal super-resolution evaluation.

### 17.5 Difference Visualization

Display the difference between two reconstructed images or between an output and HR ground truth.

Support:

```text
Absolute RGB difference
Absolute luma difference
Signed luma difference
Squared error
```

Provide adjustable visualization amplification.

Example:

```text
1×
2×
4×
8×
16×
32×
```

The amplification factor must affect visualization only.

Retain unmodified error values for metrics.

Clearly distinguish:

- Difference between two algorithms.
- Reconstruction error relative to ground truth.

## 18. Pixel Inspection

Implement a pixel inspection tool.

When the user selects an HR pixel, display:

- HR coordinates.
- Corresponding LR coordinates.
- Output phase.
- Reconstructed RGB.
- Reconstructed luminance.
- Ground-truth RGB, when available.
- Absolute reconstruction error.
- Signed reconstruction error.
- Active method.
- Active model.
- Selected feature hash.

For RAISR V3:

```cpp
uint32_t lrX = hrX / 2;
uint32_t lrY = hrY / 2;

uint32_t phaseX = hrX & 1;
uint32_t phaseY = hrY & 1;

uint32_t phase =
    phaseY * 2 + phaseX;
```

Display the selected phase using the canonical mapping.

```text
+----+----+
| P0 | P1 |
+----+----+
| P2 | P3 |
+----+----+
```

### 18.1 LR Patch Inspection

Display the LR neighborhood used by the active filter.

For the preferred V3 model, show a 5×5 patch.

Display:

- Input sample coordinates.
- Sample luminance.
- Boundary-clamped coordinates.
- Selected tap.
- Selected phase coefficient.
- Weighted contribution.

Where practical, reconstruct the selected output pixel using the CPU reference and compare it with the GPU output.

### 18.2 Readback Strategy

Do not read back the entire reconstructed image every frame solely for pixel inspection.

Use:

- Cached CPU data.
- On-demand GPU readback.
- Small diagnostic readback buffers.
- Region-specific inspection.

Handle synchronization correctly.

Pixel inspection must not affect the normal benchmark measurements.

## 19. Filter Visualization

Implement a filter bank inspection panel.

For a selected hash and phase, display the corresponding filter coefficients as a two-dimensional grid.

Use the canonical layout:

```text
weights[hash][tap][phase]
```

For the preferred model:

```text
5×5 filter
48 hash buckets
4 phases
```

### 19.1 Filter Selection

Allow selection by:

- Hash index.
- Angle bin.
- Strength bin.
- Coherence bin.
- Output phase.
- Currently inspected image pixel.

### 19.2 Coefficient Visualization

Display positive and negative coefficients using a diverging visualization scale.

Show the numerical value of each tap.

Report:

- Coefficient sum.
- Minimum coefficient.
- Maximum coefficient.
- Maximum absolute coefficient.
- L1 norm.
- L2 norm.

For half-pixel polyphase filters, optionally display first moments.

Do not normalize or modify actual model coefficients when generating the visualization.

### 19.3 Phase Comparison

Allow all four output-phase filters for a selected hash to be displayed simultaneously.

This is useful for investigating:

- Subpixel reconstruction differences.
- Phase bias.
- Ringing.
- Excessive coefficients.
- 2×2 periodic artifacts.

## 20. Feature Debug Visualization

Reuse the diagnostic shader variants established in Phase 3.

Provide visualization of:

- Input luminance.
- Gradient X.
- Gradient Y.
- Gradient magnitude.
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
- Combined hash index.
- Raw reconstructed luminance.
- Out-of-range output values.

### 20.1 LR Feature Resolution

V3 feature maps are defined in LR space.

Display them at their native resolution or expand each LR feature value into the corresponding 2×2 HR block.

Do not bilinearly interpolate discrete hash indices.

Use nearest-neighbor sampling for discrete feature maps.

### 20.2 Orientation Visualization

Represent orientation as a periodic color mapping or directional overlay.

Account for the fact that RAISR gradient orientation is PI-periodic.

Do not imply a 360-degree directional distinction when the model represents orientations over 180 degrees.

### 20.3 Strength and Coherence

Provide adjustable visualization ranges.

Show model thresholds as legends or reference markers where useful.

Preserve raw feature values independently of visualization normalization.

### 20.4 Debug Resource Isolation

Diagnostic shaders may allocate additional UAVs and intermediate textures.

Do not enable these resources in the normal reference inference path.

Benchmark results must identify whether diagnostic output was enabled.

Default automated benchmarks must disable diagnostic writes.

## 21. Hash Occupancy Analysis

Implement runtime hash occupancy analysis.

For a given LR image, calculate:

```text
count[hash_id]
```

Where each LR pixel contributes to exactly one shared feature hash.

For the preferred model:

```text
hash_count = 48
```

Display:

- Total LR pixels.
- Number of active hash buckets.
- Most frequently selected hashes.
- Least frequently selected hashes.
- Per-hash usage frequency.
- Angle-bin distribution.
- Strength-bin distribution.
- Coherence-bin distribution.

### 21.1 Implementation

Initially, calculate the histogram using a readback diagnostic hash map.

A GPU histogram implementation may be introduced as an optional diagnostic optimization.

Do not add histogram atomics to the normal RAISR reference shader.

### 21.2 Purpose

The occupancy analysis must support future investigations into:

- Coefficient cache behavior.
- Reduced hash layouts.
- Frequently selected filters.
- Rare filter buckets.
- Content-dependent execution time.
- Threshold calibration.

Export occupancy statistics as CSV or JSON.

## 22. Synthetic Pattern Generator

Integrate the existing synthetic test patterns into the application.

Support loading or generating:

- Constant black.
- Constant gray.
- Constant white.
- Horizontal ramp.
- Vertical ramp.
- Diagonal ramp.
- Horizontal step edge.
- Vertical step edge.
- Slanted edge.
- Thin lines.
- Checkerboard.
- Siemens star.
- Zone plate.
- Impulse pattern.
- Random noise.
- Saturated color boundaries.

Allow configurable:

- Image width.
- Image height.
- Pattern frequency.
- Edge angle.
- Contrast.
- Subpixel position.
- Random seed.

Reuse the existing Python-generated synthetic fixtures when possible.

If a native C++ pattern generator is added, validate its intended coordinate conventions.

Do not silently replace the established evaluation fixtures with visually similar but numerically different patterns.

## 23. Image Quality Evaluation

Reuse the Phase 0 through Phase 2 evaluation methodology.

When paired LR/HR images are available, calculate:

- Luminance PSNR.
- RGB PSNR.
- Luminance SSIM.
- RGB SSIM.
- Mean absolute error.
- Root mean squared error.
- Maximum absolute error.
- Per-phase error.
- Block-boundary gradient error.
- Periodic residual statistics, where available.

### 23.1 Reference Evaluation Backend

Use the existing Python evaluation implementation as the authoritative metric reference.

The application may implement native C++ metrics for interactive display.

However, any native metric implementation must be validated against the Python reference.

It is acceptable to initially perform SSIM and advanced phase metrics through an external evaluation command.

Do not require a Python subprocess for normal image presentation or RAISR inference.

### 23.2 Metric Consistency

Preserve:

- Color representation.
- Luminance conversion.
- Intensity range.
- Border exclusion.
- Output clipping policy.
- SSIM window definition.
- Channel aggregation.
- Phase ordering.

Report the metric backend and settings.

Do not compare metrics generated using different definitions without documenting the differences.

### 23.3 Perfect Reconstruction

Handle zero reconstruction error explicitly.

Do not produce invalid values or application failures when PSNR is mathematically infinite.

Use an appropriate display representation and a documented machine-readable encoding for non-finite metric values.

### 23.4 Evaluation Scheduling

Calculate expensive image quality metrics on demand or when reconstruction results change.

Do not recalculate complete-image CPU metrics every GUI frame.

Keep metric calculation outside normal GPU timing measurements.

## 24. GPU Performance Measurement

Implement a reusable GPU profiler.

Use Direct3D 12 timestamp queries.

Calculate elapsed time using the frequency of the command queue that issued the timestamps.

```cpp
double elapsedMilliseconds =
    double(endTimestamp - beginTimestamp)
    * 1000.0
    / double(timestampFrequency);
```

### 24.1 Named GPU Regions

Support named timing regions such as:

```text
RAISR.Reference
Baseline.Nearest
Baseline.Bilinear
Baseline.Bicubic
Baseline.Lanczos
Presentation
DebugVisualization
```

Future optimized RAISR implementations must be able to register additional timing regions.

### 24.2 Timestamp Readback

Use a ring or frame-associated query allocation strategy.

Do not stall the CPU after every dispatch merely to obtain the latest GPU timestamp.

Resolve timestamp queries into a readback resource.

Consume completed timing results after the corresponding fence has completed.

Avoid reusing pending query slots.

### 24.3 Measurement Boundaries

Document exactly what is included in every timing region.

Distinguish:

- Dispatch-only timing.
- Required resource barriers.
- Complete upscaler GPU workload.
- Presentation rendering.
- GUI rendering.
- Complete frame execution.

Do not silently change timing boundaries between algorithms.

### 24.4 Rolling Statistics

Maintain configurable rolling statistics for interactive display:

- Latest completed measurement.
- Minimum.
- Mean.
- Median.
- 95th percentile.
- Sample count.

Reset statistics when the relevant workload configuration changes.

Do not mix measurements from different models, resolutions, resource formats, or execution modes.

## 25. Automated Benchmark Runner

Implement a benchmark runner independent of the interactive GUI.

The runner may share the same executable through a headless command-line mode.

It must use the same upscaler runtime implementation as the interactive application.

### 25.1 Required Resolutions

| LR Input | HR Output |
|---|---|
| 640×360 | 1280×720 |
| 960×540 | 1920×1080 |
| 1280×720 | 2560×1440 |
| 1920×1080 | 3840×2160 |
| 2560×1440 | 5120×2880, optional |
| 3840×2160 | 7680×4320, optional |

The primary performance target resolution remains:

```text
1920 × 1080 -> 3840 × 2160
```

### 25.2 Required Benchmark Inputs

Use representative content categories:

- Flat.
- Smooth gradient.
- Diagonal geometry.
- High-frequency texture.
- Random noise.
- Mixed synthetic content.
- Natural images, when available.
- Rendered images, when available.

Record the input image identifier and checksum.

### 25.3 Benchmark Protocol

Use initial configurable defaults:

```text
Warm-up dispatches: 100
Measured dispatches: 500
```

Preserve compatibility with the Phase 3 benchmark protocol.

For long or resource-constrained benchmark suites, allow reduced iteration counts.

Record the actual counts used.

### 25.4 Dispatch Scheduling

Ensure that repeated dispatches obey resource ordering requirements.

Use appropriate UAV barriers where required.

Avoid overlapping writes to the same output resources without defined synchronization.

Do not introduce artificial CPU waits between every measured dispatch.

Do not read back the full output after each measured dispatch.

Report whether repeated output writes use the same resource or rotate through multiple resources.

### 25.5 Warm and Cold Measurements

Use warmed-up steady-state measurements as the primary benchmark.

Cold-cache or first-dispatch measurements may be provided separately.

Do not claim that a warm-cache benchmark represents every real-time rendering workload.

### 25.6 Benchmark Output

Report:

- Minimum GPU time.
- Maximum GPU time.
- Mean GPU time.
- Median GPU time.
- Standard deviation.
- 95th percentile.
- 99th percentile.
- Output megapixels per second.
- Input resolution.
- Output resolution.
- Input format.
- Output format.
- Active model fingerprint.
- Shader fingerprint.
- Thread group configuration.
- Queue type.
- Compiler configuration.
- GPU adapter and driver information.

Record timestamp frequency and timing boundaries.

Where available, include GPU clock or power-state information.

## 26. Benchmark Configuration Files

Support reproducible benchmark suites through configuration files.

Example:

```toml
[benchmark]
name = "phase4_reference_4k"
warmup_iterations = 100
measured_iterations = 500
seed = 42
headless = true

[device]
adapter = "default"
queue = "direct"
debug_layer = false
gpu_based_validation = false

[[workloads]]
name = "bilinear_4k"
method = "bilinear"
input_width = 1920
input_height = 1080
input_format = "rgba32f"
output_format = "rgba32f"
pattern = "mixed"

[[workloads]]
name = "bicubic_4k"
method = "bicubic"
input_width = 1920
input_height = 1080
input_format = "rgba32f"
output_format = "rgba32f"
pattern = "mixed"

[[workloads]]
name = "raisr_v3_4k"
method = "raisr"
model = "models/v3_preferred"
input_width = 1920
input_height = 1080
input_format = "rgba32f"
output_format = "rgba32f"
pattern = "mixed"
```

The model path is illustrative.

Use the actual exported model package.

Validate the configuration before benchmark execution.

Record the fully resolved configuration together with benchmark results.

## 27. Fair Performance Comparisons

All primary algorithm comparisons must use identical:

- Input images.
- Input dimensions.
- Output dimensions.
- Input formats.
- Output formats.
- Color representations.
- GPU adapter.
- Command queue type.
- Compiler optimization settings where applicable.
- Benchmark warm-up policy.
- Timing boundaries.

Do not compare an RGBA32F RAISR result against an RGBA8 bilinear result and attribute the entire timing difference to the algorithms.

### 27.1 Reference Format

Use the Phase 3 RGBA32F reference format as the primary correctness and performance continuity baseline.

### 27.2 Practical Format Experiments

Independently benchmark supported practical formats:

```text
RGBA16F
RGBA8 UNORM
```

Measure image quality changes introduced by resource-format conversion.

Keep these experiments separate from FP16 filter coefficient storage.

### 27.3 GPU Presentation Isolation

Automated performance benchmarks must not include:

- Swap-chain presentation.
- VSync waiting.
- Dear ImGui rendering.
- Image viewer rendering.
- Pixel inspection.
- Diagnostic texture generation.
- Image quality metric calculation.

Report complete application frame time separately if measured.

## 28. Model and Shader Hot Reload

Provide developer-oriented reload capabilities.

### 28.1 Shader Reload

Allow manual recompilation and reload of HLSL shaders.

Use a developer command or menu item.

If compilation fails:

- Preserve the last working pipeline.
- Display compiler diagnostics.
- Keep the application responsive.
- Record the failed compilation.

Do not replace a valid pipeline with an invalid or incomplete pipeline.

### 28.2 Resource Safety

When replacing a pipeline or coefficient buffer, preserve objects referenced by in-flight command lists until GPU completion.

Do not use unconditional per-frame GPU idle waits.

### 28.3 Benchmark Restrictions

Disable automatic shader or model reload during automated benchmark execution.

Every benchmark result must correspond to a stable shader and model fingerprint.

## 29. RenderDoc Integration

Ensure the application can be launched and captured using RenderDoc.

The project must not depend on RenderDoc being installed to execute normally.

### 29.1 GPU Event Naming

Use meaningful GPU event markers.

Example:

```text
RAISR Studio Frame
    Upload Input
    Upscale: Bilinear
    Upscale: Bicubic
    Upscale: RAISR V3 FP32
    Present Comparison
    Render ImGui
```

Diagnostic execution may include:

```text
RAISR Debug: Feature Map
RAISR Debug: Hash Map
RAISR Debug: Raw Luma
```

Do not invent separate GPU passes for portions of a fused compute shader merely to produce additional event labels.

### 29.2 Resource Naming

Assign meaningful Direct3D 12 resource names.

Examples:

```text
RAISR.Input.LR
RAISR.Output.HR
RAISR.Model.Weights
RAISR.Debug.Hash
RAISR.Debug.StructureTensor
RAISR.Debug.RawLuma
Baseline.Bilinear.Output
Baseline.Bicubic.Output
RAISR.Present.SwapChainBuffer
```

Use names that identify the algorithm and resource purpose.

Include variant identifiers where useful.

### 29.3 Optional Capture API

Support optional RenderDoc application API integration when the required RenderDoc module and compatible API are available.

Provide an optional application command for capturing a reconstruction frame.

Do not hardcode a machine-specific RenderDoc installation path.

Do not automatically inject capture libraries into unrelated processes.

The application must remain operational when RenderDoc is unavailable.

### 29.4 Capture Validation

When RenderDoc is available, capture a frame containing the preferred V3 reconstruction.

Verify:

- The expected compute dispatch exists.
- The correct pipeline is bound.
- The expected coefficient buffer is bound.
- Input and output textures have correct dimensions.
- Resource formats match the application configuration.
- The dispatch dimensions are correct.
- The output texture contains valid reconstructed data.
- The raw RAISR path contains no HR interpolation intermediate.

Record the capture environment and results.

Do not fabricate capture-validation results if RenderDoc is unavailable.

### 29.5 Capture-Friendly Architecture

Keep resource and pipeline naming consistent across releases.

The application should be suitable for future inspection using external GPU debugging tools and automated capture-analysis systems.

Do not introduce a mandatory dependency on an external MCP server.

## 30. PIX Integration

Support meaningful GPU event markers compatible with PIX where practical.

The application should be executable under PIX without requiring source modifications.

Document:

- How to launch the application under PIX.
- How to capture a GPU workload.
- How to locate the RAISR dispatch.
- How to inspect GPU timing.
- How to inspect bound resources.

If PIX-specific dependencies are introduced, keep them optional.

RenderDoc and PIX timing measurements must not be mixed with ordinary benchmark results without identifying the measurement environment.

## 31. Application Configuration

Store application preferences in a user-writable configuration file.

Include:

- Last-used input directory.
- Model search directories.
- Selected adapter.
- Selected method.
- Selected model.
- Window size.
- Window position.
- Comparison mode.
- Display sampling mode.
- Benchmark defaults.

Use relative paths where practical.

Avoid hardcoded installation-specific locations.

Do not store large model weights or images in the application configuration.

Handle:

- Missing configuration.
- Invalid configuration.
- Unsupported configuration versions.
- Stale file paths.

Use safe defaults when appropriate.

Do not silently ignore model compatibility errors.

## 32. Command-Line Interface

Provide both interactive and noninteractive execution modes.

Suggested executable name:

```text
RAISRStudio.exe
```

### 32.1 Launch Application

```powershell
RAISRStudio.exe
```

### 32.2 Open LR Image

```powershell
RAISRStudio.exe `
    --input images/input.png
```

### 32.3 Open an Image Pair

```powershell
RAISRStudio.exe `
    --input images/lr.png `
    --reference images/hr.png
```

### 32.4 Select Model

```powershell
RAISRStudio.exe `
    --input images/lr.png `
    --model models/v3_preferred
```

### 32.5 Headless Inference

```powershell
RAISRStudio.exe `
    --headless `
    --input images/lr.png `
    --model models/v3_preferred `
    --method raisr `
    --output outputs/result.png
```

### 32.6 Headless Benchmark

```powershell
RAISRStudio.exe `
    --headless `
    --benchmark `
    --config configs/phase4/benchmarks/reference_4k.toml `
    --output-dir outputs/phase4/benchmarks
```

### 32.7 Quality Evaluation

```powershell
RAISRStudio.exe `
    --headless `
    --input images/lr.png `
    --reference images/hr.png `
    --model models/v3_preferred `
    --evaluate `
    --output-dir outputs/phase4/evaluation
```

### 32.8 Adapter Selection

```powershell
RAISRStudio.exe `
    --adapter-index 0
```

The exact option names may be adapted to repository conventions.

All noninteractive commands must provide:

- Meaningful help output.
- Clear error messages.
- Machine-readable results where appropriate.
- Nonzero exit codes on failure.

Headless execution must not require creation of a visible application window or swap chain.

## 33. Keyboard Shortcuts

Provide convenient shortcuts for frequently used development actions.

Suggested mappings:

| Shortcut | Action |
|---|---|
| Ctrl+O | Open image |
| Ctrl+S | Save reconstruction |
| F | Fit image to viewport |
| 1 | Actual-pixel-size view |
| Space | Switch comparison image |
| Tab | Toggle interface visibility |
| G | Toggle pixel grid |
| D | Toggle difference view |
| F5 | Reconstruct |
| F6 | Reload shaders |
| F7 | Reload model |
| F9 | Start benchmark |
| F10 | Capture GPU frame, when available |

Respect Dear ImGui keyboard and mouse capture state.

Do not execute application shortcuts while the user is editing text unless explicitly appropriate.

## 34. Application State Management

Separate persistent application configuration from transient GPU state.

Suggested state representation:

```cpp
struct ReconstructionState
{
    ImageHandle inputImage;
    ImageHandle referenceImage;

    ModelHandle activeModel;

    UpscaleMethod primaryMethod;
    UpscaleMethod comparisonMethod;

    DXGI_FORMAT inputFormat;
    DXGI_FORMAT outputFormat;

    bool primaryDirty;
    bool comparisonDirty;
};
```

The example is illustrative.

The actual implementation must define resource ownership and lifetime semantics.

Avoid rebuilding GPU resources when unrelated GUI state changes.

Use explicit invalidation for cached reconstruction results.

## 35. Error Handling

Handle errors without unnecessary application termination.

Required cases include:

- Missing image.
- Unsupported image format.
- Corrupted image.
- Invalid LR/HR dimensions.
- Missing model.
- Invalid metadata.
- Invalid coefficient binary.
- Incompatible shader configuration.
- Shader compilation failure.
- Unsupported resource format.
- GPU resource allocation failure.
- Missing DXC executable.
- Benchmark configuration errors.
- Output file write failure.
- Device removal.

Provide clear diagnostics in both GUI and logs.

For device removal, collect the available removal reason and diagnostic information.

A complete automatic device-recovery implementation is optional during Phase 4.

Do not continue executing GPU operations on an invalid device.

## 36. Logging

Implement structured application logging.

Record:

```text
Application version
Source revision
Build configuration
Operating system
GPU adapter
Driver information
Loaded image
Image dimensions
Selected method
Selected model
Model fingerprint
Shader fingerprint
Resource formats
Shader compilation status
Benchmark status
Capture status
Errors and warnings
```

Support:

```text
Error
Warning
Info
Debug
```

Avoid logging every individual GPU dispatch in the default interactive mode.

Provide verbose logging when requested.

Write logs to a documented output directory.

## 37. Numerical Regression Validation

Phase 4 must not introduce numerical regressions relative to Phase 3.

Use the existing Phase 3 golden fixtures.

Compare application-generated raw output against the validated Phase 3 GPU reference.

### 37.1 Required Comparisons

Validate:

- Input texture upload.
- Model coefficient upload.
- Shader specialization.
- Input color representation.
- Output phase placement.
- Feature hashes.
- Raw reconstructed luminance.
- Final RGB reconstruction.
- Boundary handling.
- Output readback.

Use the same model, shader configuration, input format, and output format.

### 37.2 Application Versus Harness

The application and Phase 3 validation harness must produce equivalent reconstruction output within the existing validated numerical tolerances.

Differences caused by queue selection, resource formats, shader compilation, or application-specific processing must be investigated.

Do not relax Phase 3 tolerances merely to accommodate an application integration error.

### 37.3 Presentation Independence

Verify that the following operations do not alter the stored reconstruction result:

- Window resize.
- Viewer zoom.
- Viewer pan.
- Comparison mode change.
- Pixel grid toggle.
- GUI visibility change.
- Display sampling change.

The display framebuffer is not the numerical reference.

## 38. Unit Tests

Preserve all existing Phase 0 through Phase 3 tests.

Add tests for the following application components.

### 38.1 Image Management

- Supported format decoding.
- Invalid image rejection.
- LR/HR dimension validation.
- Texture format selection.
- Floating-point image import and export.
- Color representation metadata.

### 38.2 Model Management

- Model discovery.
- Model metadata inspection.
- Model compatibility validation.
- Invalid model rejection.
- Coefficient buffer creation.
- Shader specialization selection.
- Pipeline cache key generation.

### 38.3 Viewer Mathematics

- Image-space coordinate conversion.
- Screen-to-image mapping.
- Image-to-screen mapping.
- Zoom around cursor.
- Synchronized pan and zoom.
- Pixel selection.
- LR coordinate mapping.
- Output phase mapping.

### 38.4 Evaluation

- PSNR.
- Mean absolute error.
- Root mean squared error.
- Perfect reconstruction.
- Border exclusion.
- Error-map calculation.
- Native metric parity, where implemented.

### 38.5 Benchmarking

- Configuration parsing.
- Timestamp conversion.
- Statistical aggregation.
- Workload validation.
- Measurement reset.
- Output report generation.
- JSON and CSV serialization.

## 39. Integration Tests

Implement automated integration tests for the application runtime.

### 39.1 Headless Inference Test

1. Load a synthetic LR image.
2. Load the preferred model.
3. Create GPU resources.
4. Execute RAISR inference.
5. Read back the output.
6. Verify output dimensions.
7. Compare against the golden reference.
8. Verify that no non-finite output values exist.

### 39.2 Baseline Comparison Test

Execute:

- Nearest-neighbor interpolation.
- Bilinear interpolation.
- Bicubic interpolation.
- RAISR.

Validate interpolation outputs against appropriate CPU references.

Verify that all results use the same target dimensions.

### 39.3 Model Switching Test

Switch between available compatible V3 model configurations.

Verify:

- Correct shader selection.
- Correct coefficient buffer selection.
- Correct output invalidation.
- Correct resource lifetime.
- Correct subsequent inference.

### 39.4 Repeated Dispatch Test

Execute repeated reconstruction operations.

Verify:

- Resource-state correctness.
- Fence correctness.
- UAV ordering.
- Timestamp query validity.
- No unexpected resource growth.

### 39.5 Benchmark Smoke Test

Execute a small benchmark suite with reduced iteration counts.

Verify that:

- Every requested workload executes.
- Timing results are finite and valid.
- Metadata is recorded.
- Output reports are generated.
- Failed workloads are reported correctly.

### 39.6 Interactive Application Smoke Test

Where a suitable interactive environment is available, verify:

- Application startup.
- Window creation.
- Image loading.
- Model loading.
- Reconstruction display.
- Window resizing.
- Comparison controls.
- Application shutdown.

Do not claim interactive GUI validation based solely on headless tests.

## 40. Memory and Resource Diagnostics

Implement basic GPU resource accounting.

Track logical allocation sizes for:

- Input textures.
- Reconstruction output textures.
- Ground-truth reference textures.
- Comparison textures.
- Model coefficient buffers.
- Diagnostic textures.
- Upload buffers.
- Readback buffers.

Report estimated application-managed resource memory separately from DXGI-reported adapter memory usage.

Do not describe logical resource sizes as exact physical VRAM residency.

### 40.1 Resource Growth Tests

Repeatedly:

- Load different image dimensions.
- Switch models.
- Change reconstruction methods.
- Enable and disable diagnostic views.
- Resize the application window.

Verify that resources are released after their associated fences complete.

Investigate unbounded allocation growth.

### 40.2 Diagnostic Memory Usage

Debug visualization may allocate several LR feature maps.

Report their additional memory cost separately from the normal raw reconstruction path.

Release or reuse diagnostic resources when appropriate.

## 41. Performance Experiment Matrix

Execute the following initial benchmark experiments where hardware and model packages are available.

| Experiment | Method | Model or Configuration |
|---|---|---|
| E0 | Nearest | Reference |
| E1 | Bilinear | Manual interpolation |
| E2 | Bilinear | Hardware sampler, if implemented |
| E3 | Bicubic | Validated kernel |
| E4 | RAISR | V3, 48 hashes |
| E5 | RAISR | V3, 72 hashes |
| E6 | RAISR | V3, 216 hashes |
| E7 | RAISR | Preferred V3, RGBA16F resources |
| E8 | RAISR | Preferred V3, RGBA8 resources |

Use RGBA32F resources for the primary E0 through E6 comparisons.

E7 and E8 are separate resource-format experiments.

### 41.1 Expected Interpretation

Comparing E4, E5, and E6 may reveal differences associated with:

- Coefficient table capacity.
- Hash distribution.
- Coefficient cache behavior.
- Feature quantization complexity.
- Shader specialization.

However, the three configurations may also use different trained thresholds and coefficients.

Do not attribute all observed execution-time differences solely to table size.

### 41.2 Performance Targets

Do not establish a mandatory execution-time threshold before obtaining actual Phase 4 measurements.

Retain the project's eventual sub-millisecond 4K upscaling objective as an optimization target.

Phase 4 establishes the reproducible measurement environment required to pursue that objective.

## 42. Benchmark Result Artifacts

Generate machine-readable results.

Example:

```text
outputs/phase4/
├── audit/
├── benchmarks/
│   └── run_id/
│       ├── config.toml
│       ├── environment.json
│       ├── summary.json
│       ├── timings.csv
│       ├── workload_results.csv
│       ├── model_metadata.json
│       └── report.md
├── evaluation/
│   ├── metrics.csv
│   ├── phase_metrics.csv
│   ├── comparisons/
│   └── error_maps/
├── diagnostics/
│   ├── hash_occupancy.csv
│   ├── feature_maps/
│   └── filter_statistics.csv
├── captures/
├── logs/
└── report.md
```

Use unique benchmark run identifiers.

Do not overwrite previous benchmark results unintentionally.

Record actual execution results only.

### 42.1 Benchmark Metadata

Include:

- Source revision.
- Application version.
- Build configuration.
- Compiler version.
- DXC version.
- Shader fingerprint.
- Model fingerprint.
- GPU adapter.
- Driver information.
- Queue type.
- Timestamp frequency.
- Debug layer status.
- Resource formats.
- Input checksum.
- Benchmark parameters.

This metadata is mandatory for future performance comparisons.

## 43. Continuous Integration

Extend the existing CI configuration.

Required Windows CI activities:

- Existing Python tests.
- C++ runtime build.
- Application build.
- HLSL shader compilation.
- Application unit tests.
- Portable configuration and report tests.

Where WARP is supported, execute selected GPU functional tests.

Use a dedicated hardware GPU runner or local hardware execution for performance benchmarks.

Do not require hardware GPU benchmarks on ordinary hosted CPU-only runners.

Report statuses independently:

```text
CPU_TESTS_PASSED
SHADER_COMPILATION_PASSED
APPLICATION_BUILD_PASSED
WARP_VALIDATION_PASSED
HARDWARE_GPU_VALIDATION_PASSED
HARDWARE_GPU_BENCHMARK_COMPLETED
INTERACTIVE_GUI_VALIDATED
```

Only report a status as passed when the corresponding activity was actually executed successfully.

Preserve Linux validation of the existing portable Python tools.

Do not introduce a Linux build requirement for the Win32 Direct3D 12 application.

## 44. Build and Distribution

Provide reproducible local build instructions.

Example:

```powershell
uv sync

cmake -S . -B build

cmake --build build --config Release
```

Use existing CMake presets where available.

The application build must include:

- Runtime library.
- Application executable.
- Required shader bytecode.
- Required GUI dependencies.
- Default configuration.
- Documentation references.

Provide a developer-friendly staging directory containing the files required to run the application.

For example:

```text
build/staging/
├── RAISRStudio.exe
├── shaders/
├── configs/
├── models/
└── licenses/
```

Do not automatically package third-party datasets.

Do not redistribute trained models without verifying their provenance and applicable dataset usage conditions.

A developer staging package is not equivalent to a production release.

## 45. Natural-Image Validation

Preserve the production approval gate established during Phase 2.

The Phase 4 application should support evaluating natural images when they become available.

Support independent image pairs from:

- DIV2K.
- Set5.
- Set14.
- BSD100.
- Urban100.
- Manga109.
- User-provided image pairs.
- Independently rendered game images.

Do not use external test datasets to tune model thresholds or select regularization parameters.

Where natural-image datasets remain unavailable, complete synthetic validation and application development.

Clearly mark natural-image quality approval as blocked.

## 46. Documentation Requirements

Create or update the following documents.

### 46.1 `docs/application_architecture.md`

Document:

- Application modules.
- Runtime interface.
- Direct3D 12 infrastructure.
- Command queue architecture.
- Resource ownership.
- Descriptor management.
- Reconstruction scheduling.
- Pipeline caching.
- Model management.

### 46.2 `docs/application_usage.md`

Document:

- Build prerequisites.
- Application startup.
- Image loading.
- Model selection.
- Image comparison.
- Viewer controls.
- Pixel inspection.
- Filter visualization.
- Shader and model reload.
- Image export.
- Headless execution.

### 46.3 `docs/gpu_benchmarking.md`

Document:

- GPU timestamp implementation.
- Timing boundaries.
- Benchmark configuration.
- Warm-up policy.
- Repeated dispatch scheduling.
- Resource format comparisons.
- Statistical reporting.
- Benchmark metadata.
- Measurement limitations.

### 46.4 `docs/image_quality_inspection.md`

Document:

- Comparison modes.
- Display sampling.
- Difference visualization.
- Pixel inspection.
- Feature visualization.
- Hash occupancy.
- Filter inspection.
- Phase consistency metrics.
- Ground-truth evaluation.

### 46.5 `docs/graphics_capture.md`

Document:

- RenderDoc launch and capture procedures.
- Optional capture API integration.
- GPU event markers.
- Resource names.
- Inspection of the RAISR dispatch.
- Inspection of coefficient buffers.
- PIX usage.
- Capture-related benchmark limitations.

### 46.6 `README.md`

Update the main README to include:

- RAISR Studio overview.
- Build instructions.
- Interactive usage.
- Benchmark usage.
- Available models.
- Supported algorithms.
- Screenshots from the actual application.
- Current validation status.
- Known limitations.
- Production approval restrictions.

Do not generate screenshots that misrepresent unimplemented functionality.

## 47. Phase 4 Report

Create:

```text
docs/phase4_report.md
```

The report must include:

1. Executive summary.
2. Initial repository audit.
3. Phase 3 compatibility status.
4. Application architecture.
5. Runtime interface changes.
6. Direct3D 12 resource management.
7. Supported interpolation methods.
8. Model loading and switching.
9. Interactive visualization functionality.
10. Pixel inspection functionality.
11. Filter visualization functionality.
12. Feature visualization functionality.
13. Hash occupancy analysis.
14. Numerical regression validation.
15. Image quality evaluation.
16. GPU benchmark methodology.
17. Measured GPU benchmark results.
18. Resource format comparison.
19. GPU memory analysis.
20. RenderDoc validation.
21. PIX validation, if executed.
22. Automated test results.
23. Continuous integration status.
24. Natural-image validation status.
25. Known limitations.
26. Unresolved issues.
27. Deferred functionality.
28. Recommendations for Phase 5.
29. Final acceptance status.

Distinguish:

```text
Implemented and tested
Implemented but not tested
Partially implemented
Blocked
Deferred
Not implemented
```

Clearly distinguish measured results from theoretical estimates.

## 48. Implementation Constraints

Follow these constraints throughout Phase 4:

- Preserve the Phase 3 FP32 reference shader.
- Reuse the existing CPU reference implementation.
- Reuse the existing model format.
- Preserve trained feature thresholds.
- Preserve coordinate conventions.
- Preserve color-space conventions.
- Preserve coefficient ordering.
- Preserve phase ordering.
- Keep numerical and presentation paths separate.
- Keep diagnostic and benchmark paths separate.
- Keep application and runtime components separate.
- Avoid unnecessary GPU synchronization.
- Avoid unnecessary reconstruction of static images.
- Avoid per-frame model loading.
- Avoid per-frame pipeline creation.
- Avoid per-frame full-image GPU readback.
- Avoid unbounded resource allocation.
- Avoid undocumented metric changes.
- Avoid unsupported resource format assumptions.
- Avoid introducing unrelated algorithm changes.
- Avoid premature shader optimization.
- Avoid fabricated benchmark or quality results.
- Avoid hardcoded machine-specific paths.

Prioritize engineering usability and trustworthy measurements.

## 49. Acceptance Criteria

### 49.1 Application Infrastructure

- [ ] The application builds successfully.
- [ ] A native Win32 window is created.
- [ ] Dear ImGui renders correctly.
- [ ] Direct3D 12 device creation is operational.
- [ ] Hardware adapter selection is supported.
- [ ] Window resizing works.
- [ ] Resource lifetime management is implemented.
- [ ] Application shutdown is reliable.
- [ ] Headless execution is supported.

### 49.2 Reconstruction

- [ ] Images can be loaded.
- [ ] Explicit LR/HR image pairs are supported.
- [ ] Nearest-neighbor interpolation is operational.
- [ ] Bilinear interpolation is operational.
- [ ] Bicubic interpolation is operational.
- [ ] The validated RAISR V3 reference shader is integrated.
- [ ] Compatible models can be selected.
- [ ] Model switching works correctly.
- [ ] Reconstruction output can be saved.
- [ ] On-demand reconstruction is supported.
- [ ] Continuous reconstruction is supported.

### 49.3 Visualization

- [ ] Image pan and zoom work.
- [ ] Fit-to-window works.
- [ ] Actual-pixel-size display works.
- [ ] Side-by-side comparison works.
- [ ] Split comparison works.
- [ ] Difference visualization works.
- [ ] Pixel inspection works.
- [ ] Output phase inspection works.
- [ ] Filter coefficient visualization works.
- [ ] Feature hash visualization works.
- [ ] Structure tensor visualization works.
- [ ] Hash occupancy can be analyzed.

### 49.4 Numerical Validation

- [ ] Existing Phase 3 tests remain operational.
- [ ] Application output matches the Phase 3 reference.
- [ ] Model coefficient layout is preserved.
- [ ] Boundary behavior is preserved.
- [ ] Color reconstruction behavior is preserved.
- [ ] Image presentation does not modify reconstruction data.
- [ ] Quality metrics match the documented reference methodology.
- [ ] No invalid numerical output is generated.

### 49.5 Performance Evaluation

- [ ] GPU timestamps are operational.
- [ ] Rolling GPU timing statistics are available.
- [ ] Headless benchmarks are operational.
- [ ] Benchmark configurations are reproducible.
- [ ] Multiple input resolutions are supported.
- [ ] Multiple representative content categories are supported.
- [ ] Benchmark metadata is recorded.
- [ ] Benchmark results can be exported.
- [ ] Diagnostic overhead is excluded from normal benchmarks.
- [ ] Presentation overhead is excluded from normal benchmarks.

### 49.6 Debugging

- [ ] GPU workloads have meaningful event names.
- [ ] GPU resources have meaningful names.
- [ ] Shader compilation errors are reported.
- [ ] Shader reload is supported.
- [ ] Model reload is supported.
- [ ] RenderDoc capture validation is performed when available.
- [ ] Graphics capture procedures are documented.

### 49.7 Documentation

- [ ] Application architecture is documented.
- [ ] Application usage is documented.
- [ ] Benchmark methodology is documented.
- [ ] Image inspection is documented.
- [ ] Graphics capture procedures are documented.
- [ ] Actual application screenshots are provided.
- [ ] Phase 4 report is complete.
- [ ] Production approval restrictions remain explicit.

## 50. Completion Policy

Distinguish the following completion states.

### 50.1 Application Implementation Complete

The interactive application, runtime integration, model management, image viewer, diagnostic visualization, and benchmark infrastructure are implemented.

The application builds successfully.

Mandatory CPU-side tests pass.

### 50.2 GPU Application Validated

The application has executed successfully on supported hardware.

The RAISR output matches the validated Phase 3 reference.

Mandatory GPU integration tests pass.

Interactive functionality has been verified.

Reference GPU performance measurements have been collected.

This is the primary Phase 4 completion target.

### 50.3 Performance Evaluation Environment Approved

Benchmark methodology has been validated.

Model, shader, resource format, and execution configuration are reproducibly recorded.

Future optimized shader variants can be compared using the same execution environment.

This approval does not imply that the selected RAISR model has achieved production image quality.

If suitable GPU hardware is unavailable, explicitly mark hardware validation and performance evaluation as blocked.

## 51. Preparation for Phase 5

Phase 5 will investigate filter size and hash-count optimization.

The Phase 4 application must provide sufficient infrastructure to evaluate many model configurations without rewriting the application.

Prepare support for:

- Multiple V3 model packages.
- Model-dependent filter dimensions through compatible shader variants.
- Model-dependent hash dimensions.
- Model-dependent feature thresholds.
- Model-dependent structure tensor support.
- Automatic shader configuration selection.
- Model coefficient storage reporting.
- Batch quality evaluation.
- Batch GPU benchmarking.
- Hash occupancy analysis.
- Filter visualization.
- Exportable comparison results.

The initial candidate space for Phase 5 may include:

```text
Filter sizes:
    3×3
    5×5
    7×7

Angle bins:
    4
    8
    12
    16
    24

Strength bins:
    2
    3

Coherence bins:
    1
    2
    3
```

These are future experimental candidates.

Phase 4 must not perform the complete parameter search.

Do not interpret Phase 2 synthetic results as sufficient evidence for selecting the final production hash layout.

## 52. Preparation for Subsequent Optimization Phases

The application must support adding future shader variants without replacing the Phase 3 reference implementation.

| Phase | Optimization | Phase 4 Infrastructure Used |
|---|---|---|
| Phase 5 | Filter size and hash-count optimization | Model selection, quality evaluation, benchmarks |
| Phase 6 | Groupshared memory | Shader variants, GPU timing, capture inspection |
| Phase 7 | FP16 coefficients | Model inspection, numerical comparison |
| Phase 8 | Fast feature extraction | Feature visualization, hash comparison |
| Phase 9 | Artifact suppression | Difference maps, pixel and phase inspection |
| Phase 10 | Game-rendered datasets | Explicit LR/HR image pairs |
| Phase 11 | Temporal stability | Future sequence inspection and frame evaluation |
| Phase 12 | Arbitrary scaling ratios | Runtime interface extensions |
| Phase 13 | SDK and packaging | Reusable runtime components |

Keep future extensibility practical.

Do not prematurely implement every future feature.

## 53. Final Deliverables

At the end of Phase 4, provide:

1. RAISR Studio native Windows application.
2. Reusable Direct3D 12 upscaler runtime interface.
3. Integration of the Phase 3 FP32 reference shader.
4. Nearest-neighbor interpolation shader.
5. Bilinear interpolation shader.
6. Bicubic interpolation shader.
7. Runtime model manager.
8. Shader and pipeline cache.
9. Interactive image viewer.
10. Side-by-side and split comparison modes.
11. Reconstruction difference visualization.
12. Pixel and phase inspection tools.
13. Filter coefficient visualization.
14. Structure tensor and feature visualization.
15. Hash occupancy analysis.
16. Image quality evaluation tools.
17. GPU timestamp profiler.
18. Headless benchmark runner.
19. Reproducible benchmark configurations.
20. RenderDoc-compatible GPU resource and event naming.
21. Optional graphics capture integration.
22. Automated unit and integration tests.
23. Numerical regression validation results.
24. Actual application screenshots.
25. Measured GPU benchmark results, where executable.
26. Technical documentation.
27. Phase 4 implementation report.
28. Phase 5 recommendations.

The final report must explicitly identify completed work, actual measurements, failed tests, unavailable datasets, unavailable tools, unsupported hardware configurations, and unresolved issues.

Do not fabricate performance improvements or production-quality claims.

Phase 4 is complete when RAISR Studio provides a trustworthy and reproducible environment for evaluating the correctness, quality, and GPU performance of current and future RAISR implementations.

Do not begin Phase 5 optimization work until the mandatory Phase 4 acceptance criteria have been satisfied or remaining blockers have been explicitly documented and reviewed.
