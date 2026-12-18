# Phase 10 — Full Dataset Training, Final Model Selection, and Production Integration

## 1. Objective

Complete the RAISR research and development process by evaluating and retraining the existing model configurations using the newly prepared real-image datasets, selecting the final reconstruction filters, and integrating the validated configurations into a production-quality runtime.

Phase 9 established that artifact suppression does not necessarily improve reconstruction quality and that lightweight non-adaptive filters, particularly J9, are promising candidates.

However, the Phase 9 conclusions were primarily based on synthetic images.

Phase 10 must establish whether these conclusions remain valid for natural images and actual rendered game content.

The primary objectives are:

- Integrate the locally prepared image datasets.
- Establish reproducible training, validation, and test populations.
- Retrain the five previously selected RAISR model configurations.
- Compare newly trained filters against the existing frozen filters.
- Evaluate natural-image and game-rendering reconstruction quality.
- Finalize artifact suppression policy.
- Resolve outstanding floating-point output and texture-format issues.
- Establish the final quality–performance Pareto frontier.
- Select production runtime configurations.
- Deliver a documented, reproducible, and integration-ready RAISR implementation.

Do not assume that the previous J9 recommendation remains optimal after evaluating the new datasets.

Select the final configuration using measured evidence.

---

## 2. Available Local Datasets

The user has prepared image assets in the following repository-relative directories:

```text
datasets/
    gameir/
        hr/
        lr/
    openimages/
    pd12m/
```

These directories are the primary input assets for Phase 10.

### 2.1 Important requirements

- Use the existing local images.
- Do not require the user to download the datasets again.
- Do not assume that the previous Phase 9.5 directory layout is still applicable.
- Do not require the previous SQLite acquisition state to exist.
- Do not require Hugging Face credentials to consume local images.
- Do not move or delete the original image files.
- Do not modify the original image payloads.
- Do not assume that every available image is valid.
- Do not assume that every GameIR HR image has a valid matching LR image.

Inspect the actual local directories and derive the dataset inventory from their contents.

The previous target of 10,000 samples remains a useful reference, but Phase 10 must use the actual validated population rather than assume that the target has been achieved.

### 2.2 Dataset preparation compatibility

Preserve the Phase 9.5 dataset preparation tools.

Extend the existing infrastructure with a local-directory import or manifest-generation path.

The project must support both:

1. Dataset reconstruction through upstream acquisition scripts.
2. Dataset preparation from already available local image files.

Do not force users to repeat upstream acquisition when the necessary images already exist locally.

### 2.3 No image redistribution

All original images and derived image assets must remain local.

The public repository may provide:

- Source code.
- Dataset preparation scripts.
- Training configurations.
- Permitted manifest metadata.
- Numerical evaluation results.
- Trained filter coefficients.
- Documentation.

Do not include third-party image assets in Git, release packages, or public CI artifacts.

Preserve the upstream license and provenance information where available.

---

## 3. Starting Point

### 3.1 Frozen models

Preserve the existing Phase 5 model packages.

| Model | Kernel support | Hash configuration | Active taps |
|---|---|---|---:|
| J0 | S25 dense | 8×3×2 | 25 |
| J3 | D13 sparse | 8×3×2 | 13 |
| J7 | D13 sparse | 8×1×1 | 13 |
| J9 | D13 sparse | 1×1×1 | 13 |
| J10 | S9 dense | 1×1×1 | 9 |

The original models remain mandatory comparison baselines.

### 3.2 Frozen runtime configuration

Preserve the validated Phase 8.5 runtime configuration:

- G0 direct-load architecture.
- FP32 structured coefficient buffer.
- H0 hash classifier.
- 8×8 thread groups.
- Non-adaptive bypass for J9 and J10.
- RGBA32F numerical reference path.
- P0 suppression-disabled mode.

Do not repeat the complete Phase 6–8 optimization searches.

Previously rejected optimizations must not be reintroduced without new experimental evidence.

### 3.3 Phase 9 findings

The following conclusions remain provisional starting points:

- P0 is the preferred default suppression configuration.
- P4_range is an experimental opt-in suppression method.
- J9 is a promising lightweight model.
- RGBA16F is a promising compact floating-point output format.
- R10G10B10A2 is a promising compact normalized output format.
- Natural-image evaluation remains necessary.
- HDR and extended-range behavior require explicit validation.

Do not treat these findings as predetermined Phase 10 outcomes.

---

## 4. Stage 10.1 — Local Dataset Inventory and Validation

### 4.1 Recursive discovery

Recursively enumerate supported image files under:

```text
datasets/gameir/hr
datasets/gameir/lr
datasets/openimages
datasets/pd12m
```

Support the actual image formats present in the local dataset.

Record:

- Source.
- Relative path.
- File name.
- File size.
- Image dimensions.
- Channel count.
- Bit depth.
- Image format.
- File SHA-256.
- Decoded pixel hash.
- Available source identifier.
- Available provenance.
- Available license metadata.

Do not infer missing source identifiers or license information from arbitrary filenames.

### 4.2 GameIR native pair discovery

Inspect the actual naming conventions and directory structures under the HR and LR directories.

Establish a deterministic pairing rule based on source identity.

Verify:

- Matching sample identifiers.
- Matching scene and frame identities where available.
- Matching sequence identities where available.
- Expected 2× spatial resolution relationship.
- Compatible color representations.
- Valid image decoding.
- Spatial correspondence.

Do not pair images based solely on directory enumeration order.

Do not pair unrelated images by sorting filenames independently.

Report:

- HR image count.
- LR image count.
- Complete native pair count.
- Missing LR counterparts.
- Missing HR counterparts.
- Invalid dimension relationships.
- Ambiguous pair identifiers.
- Invalid or corrupted images.

Reject ambiguous and incomplete pairs from native-pair evaluation.

A valid HR image without an LR counterpart may remain eligible for matched-degradation training if its provenance and split assignment are valid.

### 4.3 Natural image validation

Validate Open Images and PD12M images.

Check:

- Successful decoding.
- Supported dimensions.
- Supported image formats.
- Valid channel representations.
- Existing minimum-resolution policy.
- Corrupted or truncated files.
- Animated images.
- Exact duplicates.
- Confirmed near duplicates.

Do not resize or re-encode source images merely to normalize the directory structure.

Do not reject smooth or low-contrast images solely because they contain fewer edges.

### 4.4 Dataset inventory report

Generate:

```text
outputs/phase10/dataset/
    inventory.json
    image_validation.csv
    gameir_pair_validation.csv
    rejected_samples.csv
    dataset_statistics.json
```

Report actual image counts and total storage usage.

Do not report requested sample counts as actual sample counts.

---

## 5. Stage 10.2 — Manifest Generation and Dataset Isolation

### 5.1 Local dataset importer

Implement or extend a Python entry point that imports the existing directory structure into the Phase 9.5 manifest format.

Reuse:

```text
tools/dataset/
```

where practical.

Do not implement an unrelated second dataset management system.

The importer must support an existing local image directory without requiring upstream network access.

### 5.2 Portable manifest

Generate a manifest containing:

- Stable sample identifiers.
- Dataset source.
- Local relative paths.
- Source file hashes.
- Decoded pixel hashes.
- Image dimensions.
- Native LR/HR references.
- Available original source identifiers.
- Available source revisions.
- Available provenance.
- Available license metadata.
- Group identifiers.
- Split assignments.
- Supported degradation tracks.

Preserve original source acquisition metadata if it is available.

Do not fabricate upstream metadata that was lost during manual acquisition.

### 5.3 Dataset fingerprint

Generate a stable dataset fingerprint using canonical sample identities, content hashes, split assignments, and relevant preprocessing configuration.

The fingerprint must not depend on:

- Workstation name.
- Absolute local paths.
- File modification timestamps.
- Directory enumeration order.

The same validated dataset must produce the same fingerprint on both development workstations.

### 5.4 Dataset splitting

Use the following initial split policy where no existing split is available:

```text
Training:   80%
Validation: 10%
Test:       10%
```

Preserve official upstream split restrictions when they can be established.

For GameIR:

- Preserve official test scenes.
- Group related frames by scene or sequence.
- Do not allow related sequences to cross splits.

For Open Images and PD12M:

- Preserve known official split information where applicable.
- Group exact and confirmed near duplicates.
- Prevent duplicate groups from crossing splits.

When GameIR sequence or official split metadata cannot be recovered, do not claim that scene-independent evaluation has been established.

Document the resulting limitations and recover the required metadata where practical.

Use deterministic split assignments with seed 42 unless an existing reproducible assignment is available.

### 5.5 Previous training-data overlap

Compare the new evaluation population against the original Phase 5 training data where available.

Record overlap status as:

```text
confirmed_overlap
no_detected_overlap
unknown
```

Do not claim that the new test dataset is independent of the original frozen models if the original training population cannot be inspected.

For newly trained models, strict split isolation is mandatory.

### 5.6 Freeze the dataset

Freeze the final manifest before model evaluation.

Do not modify test membership after observing model-quality results.

Generate:

```text
outputs/phase10/dataset/
    manifest.parquet
    dataset_info.json
    dataset_fingerprint.json
    split_statistics.json
    duplicate_groups.json
    training_manifest.jsonl
    validation_manifest.jsonl
    test_manifest.jsonl
```

Adapt these filenames to the actual existing training interface.

---

## 6. Stage 10.3 — Training and Evaluation Degradation Tracks

Establish separate degradation tracks.

### 6.1 D0 — Matched training degradation

Use HR images from all available sources.

Generate LR images using the original RAISR training degradation.

Recover the exact implementation from the existing training pipeline, including:

- Downsampling kernel.
- Anti-aliasing behavior.
- Coordinate convention.
- Pixel-center convention.
- Polyphase alignment.
- Boundary handling.
- Color representation.
- Numerical precision.

D0 is the primary training track.

Do not substitute a different implementation merely because it produces images of the same resolution.

### 6.2 D1 — Native GameIR rendering pairs

Use the locally available GameIR LR/HR pairs.

D1 represents native rendering reconstruction rather than synthetic image downsampling.

Use D1 as an independent evaluation track.

Preserve native LR images without resampling them to match a different degradation model.

Do not silently mix D0 and D1 into a single training or evaluation population.

### 6.3 D2 — Alternative degradation

Optional robustness evaluation using alternative downsampling methods.

D2 is not required for the main Phase 10 completion gate.

### 6.4 Color representation

Audit and preserve the original RAISR training color representation.

Distinguish:

- Encoded RGB.
- Linear-light RGB.
- Luminance conversion.
- Normalized floating-point input.
- Extended linear-range input.

Do not infer that an image is linear-light solely because it is stored in a floating-point texture.

### 6.5 Lazy generation

Generate D0 LR images on demand.

Do not persist every generated LR image or extracted training patch.

Maintain the existing 100 GB managed reproducibility workspace limit.

Include temporary files, derived images, and training outputs in storage accounting.

---

## 7. Stage 10.4 — Reproduce the Existing Filter-Training Procedure

### 7.1 Training implementation audit

Before executing full training, verify the existing training pipeline.

Identify:

- Training entry points.
- Existing model definitions.
- Image loaders.
- Patch extraction.
- Polyphase indexing.
- Hash classification.
- Threshold estimation.
- Coefficient accumulation.
- Solver implementation.
- Regularization.
- DC constraints.
- Coefficient export.
- Runtime package generation.

Reuse the existing validated implementation.

Do not replace the Phase 5 solver or training mathematics without an explicit demonstrated defect.

### 7.2 Representative training smoke tests

Execute small deterministic training runs for:

- J0.
- J9.

Verify:

- Dataset loader compatibility.
- Matched LR generation.
- Patch extraction.
- Hash classification.
- Polyphase ordering.
- Coefficient accumulation.
- Least-squares solving.
- Model export.
- Model loading.
- CPU reconstruction.
- GPU reconstruction where the runtime is available.

Resolve integration failures before full training.

### 7.3 Streaming accumulation

Use the existing incremental training approach where compatible.

Conceptually:

```text
Q = sum(x * transpose(x))
V = sum(x * y)
```

Do not construct or persist the complete population of training patches.

Use bounded image or patch batches.

Preserve the original accumulation precision and solver policy.

### 7.4 Training repeatability

Repeat the representative training runs using identical:

- Dataset fingerprint.
- Training population.
- Sample ordering.
- Training configuration.
- Random seed.
- Software environment.

Report coefficient differences.

Distinguish bitwise repeatability from numerical repeatability.

Do not require newly trained coefficients to match the original Phase 5 coefficients, because the training population is different.

---

## 8. Stage 10.5 — Full Filter Retraining

### 8.1 Required model configurations

Retrain all five selected model configurations using the validated D0 training population.

Use distinct identifiers.

| Existing frozen model | Newly trained model |
|---|---|
| J0 | J0-R1 |
| J3 | J3-R1 |
| J7 | J7-R1 |
| J9 | J9-R1 |
| J10 | J10-R1 |

The exact identifiers may follow existing repository naming conventions.

Never overwrite the original frozen model packages.

### 8.2 Primary training configuration

Preserve:

- Original kernel support.
- Original active tap ordering.
- Original hash dimensions.
- Original effective thresholds.
- Original polyphase convention.
- Original solver policy.
- Original DC constraints.

The primary experiment must isolate the effect of replacing the training image population.

Do not simultaneously change the dataset, thresholds, kernel geometry, and solver.

### 8.3 Threshold re-estimation

After completing the primary retraining experiment, inspect hash bucket coverage.

If the new training population produces materially different gradient distributions or poorly populated buckets, evaluate threshold re-estimation as a separate experiment.

Estimate thresholds using training data only.

Keep the resulting model packages separate from R1.

Do not use test images to select thresholds.

Do not repeat the unrestricted Phase 5 joint model search.

### 8.4 Training coverage

For every newly trained model, record:

- Number of source images.
- Number of extracted training samples.
- Samples per source.
- Samples per image.
- Samples per polyphase.
- Samples per hash bucket.
- Empty or underrepresented buckets.
- Effective source weighting.
- Matrix conditioning where available.
- Solver fallback frequency.
- Coefficient magnitude statistics.
- DC response.
- Training time.
- Peak host memory usage.
- Peak managed storage usage.

### 8.5 Source weighting

Preserve the original training sample-weighting policy for the primary experiment.

Report the actual contribution of:

- GameIR.
- Open Images.
- PD12M.

Do not assume that image-count proportions are equivalent to training-pixel proportions.

If high-resolution images or related GameIR frames dominate the effective training population, document the effect.

Any source-balanced training experiment must remain separately identifiable.

### 8.6 Optional native GameIR specialization

If validation results demonstrate a meaningful quality difference between D0 and D1, investigate a small GameIR-native training experiment.

Use only the GameIR training split.

Do not use official test scenes.

Initially limit the experiment to:

- J3 or J7 as an adaptive candidate.
- J9 as a non-adaptive candidate.

Do not make this optional specialization a mandatory Phase 10 completion requirement.

### 8.7 Model export

Export newly trained models using the existing runtime-compatible model format.

Preserve:

- Specification fingerprints.
- Kernel geometry.
- Active tap ordering.
- Effective thresholds.
- Coefficient precision.
- Training configuration.
- Dataset fingerprint.
- Model provenance.

Compile the required model-specific shader variants using the existing validated compilation pipeline.

---

## 9. Stage 10.6 — Full Image Quality Evaluation

### 9.1 Required comparison population

Evaluate:

- Bilinear interpolation.
- Bicubic interpolation.
- Frozen J0.
- Frozen J3.
- Frozen J7.
- Frozen J9.
- Frozen J10.
- Newly trained J0-R1.
- Newly trained J3-R1.
- Newly trained J7-R1.
- Newly trained J9-R1.
- Newly trained J10-R1.

Use P0 and RGBA32F as the initial common evaluation configuration.

Preserve identical image inputs and degradation conditions for every comparison.

### 9.2 Evaluation domains

Report results separately for:

| Domain | Evaluation purpose |
|---|---|
| GameIR D0 | Rendered images with matched training degradation |
| GameIR D1 | Native rendered LR/HR reconstruction |
| Open Images D0 | General photographic reconstruction |
| PD12M D0 | Diverse photographic and visual reconstruction |
| Existing synthetic suite | Controlled artifact and numerical regression |

Do not report a single combined PSNR value without reporting per-domain results.

Native rendering pairs may contain renderer-specific differences that are not equivalent to conventional image downsampling.

### 9.3 Metrics

Evaluate at least:

- PSNR.
- SSIM.
- MAE.
- RMSE.
- Gradient magnitude error relative to HR ground truth.
- Edge-region error.
- Ringing metrics.
- Overshoot and undershoot.
- Noise amplification.
- Polyphase artifacts.
- Boundary-region error.
- Color error.

Reuse the existing Phase 9 metrics where appropriate.

Audit their definitions before using them for production selection.

In particular, a gradient ratio greater than one does not by itself demonstrate accurate detail reconstruction.

### 9.4 Full-resolution evaluation

Use original image dimensions where practical.

Do not reduce every image to 128×128 or 256×256 for final quality evaluation.

For expensive development experiments, deterministic crops may be used.

Final quality conclusions must include full-image evaluation.

### 9.5 Statistical analysis

Report:

- Mean.
- Median.
- Relevant percentiles.
- Per-image paired model differences.
- Worst-performing images.
- Per-source distributions.
- Confidence intervals where appropriate.

Use paired bootstrap comparisons where supported by the existing evaluation infrastructure.

For correlated GameIR frames, perform group-aware statistical analysis at the scene or sequence level where practical.

Do not treat millions of pixels from the same image as independent image-quality observations.

### 9.6 Validation and test policy

Use validation results to select:

- Model configuration.
- Threshold variants.
- Suppression configuration.
- Output format.
- Optional source-specific models.

Freeze the selected candidates before final held-out test evaluation.

Do not repeatedly tune configurations against the final test population.

### 9.7 Visual comparisons

Generate local comparison images for representative:

- Fine textures.
- Foliage.
- Thin geometry.
- Road markings.
- Building details.
- Repeating patterns.
- High-contrast edges.
- Smooth gradients.
- Noise-sensitive regions.
- Worst-case reconstruction failures.

Include zoomed regions and consistent error visualizations.

Keep third-party image-containing results local unless their publication is explicitly permitted.

---

## 10. Stage 10.7 — Final Artifact Suppression Evaluation

### 10.1 Preserve Phase 9 candidates

Use:

- P0: no suppression.
- P4_range: experimental adaptive reference blending.

Do not repeat the complete P1–P5 parameter search unless new evidence demonstrates a specific need.

### 10.2 Natural-image verification

Evaluate P0 and P4_range on the validation population.

Determine whether P4_range:

- Reduces visible ringing.
- Reduces objectionable overshoot.
- Preserves legitimate details.
- Improves or degrades ground-truth-relative accuracy.
- Introduces unacceptable blur.
- Provides a meaningful benefit on native GameIR images.

### 10.3 Acceptance policy

Preserve the original Phase 9 provisional acceptance budget as a comparison reference.

Do not retroactively reinterpret previously failed experiments as successful.

Any revised acceptance criteria must be documented before final held-out evaluation.

A candidate that reduces artifact metrics but causes significant reconstruction error is not automatically preferable.

### 10.4 Production decision

P0 remains the default unless independent validation demonstrates that another configuration is preferable.

P4_range may remain an explicitly experimental opt-in mode.

If it does not provide sufficient practical benefit, remove it from production-facing presets while retaining the experimental implementation.

Do not force artifact suppression into the production runtime.

---

## 11. Stage 10.8 — Floating-Point Output and HDR Semantics

Phase 9 documentation indicates that the output store may clamp reconstructed values to [0, 1].

This behavior must be audited before claiming HDR compatibility.

### 11.1 Inspect the output path

Inspect the existing implementation of:

```text
StoreOutputBlock
WriteOutputPixel
```

and all associated output-format specializations.

Determine where clipping, normalization, quantization, and alpha handling occur.

Preserve the existing numerical reference behavior as an explicit legacy reference configuration if required.

### 11.2 Output range policies

Provide explicit output range semantics.

**PreserveRange**

- Preserve finite negative values.
- Preserve finite values greater than 1.0.
- Applicable to floating-point output.
- Respect the representable range of the selected format.

**ClampLDR**

- Explicitly constrain RGB output to [0, 1].
- Applicable when requested by the application.
- Must not be implicitly applied to every floating-point output.

**UNORMConversion**

- Apply normalized format conversion.
- Document saturation and rounding semantics.
- Applicable to RGBA8 and R10G10B10A2.

Keep output-range policy separate from artifact suppression.

### 11.3 Extended-range validation

Use deterministic synthetic inputs containing:

- Negative values.
- Near-zero values.
- Values around 1.0.
- Values greater than 1.0.
- High-intensity highlights.
- Smooth extended-range gradients.
- Mixed positive and negative reconstruction values.

Verify CPU/GPU numerical agreement.

Measure clipping and saturation separately.

### 11.4 HDR compatibility limitations

Distinguish:

1. The ability of the texture format to store extended-range values.
2. The ability of the shader to preserve those values.
3. The reconstruction quality of a model trained on normalized images when applied to extended-range inputs.

Passing the first two conditions does not establish the third.

Inspect whether gradient strength thresholds and hash classification remain appropriate for extended-range inputs.

Do not introduce implicit exposure adjustment, tone mapping, or gamma conversion.

Do not claim full HDR reconstruction quality without supporting evidence.

If HDR model quality remains unvalidated, explicitly document the supported input domain.

---

## 12. Stage 10.9 — Texture Format Finalization

### 12.1 Candidate formats

| ID | Format | Bytes per pixel |
|---|---|---:|
| T0 | R32G32B32A32_FLOAT | 16 |
| T1 | R16G16B16A16_FLOAT | 8 |
| T2 | R10G10B10A2_UNORM | 4 |
| T3 | R8G8B8A8_UNORM | 4 |

RGBA32F remains the numerical reference.

RGBA16F is the primary compact floating-point candidate.

R10G10B10A2 is a compact normalized RGB candidate.

### 12.2 Device capability validation

Query actual D3D12 format support for each available GPU.

Verify all capabilities required by the selected execution path.

Do not infer typed UAV store support from typed UAV load support.

Record resource and view compatibility.

### 12.3 RGBA16F

Complete actual GPU end-to-end validation.

Verify:

- Resource creation.
- UAV creation.
- Shader stores.
- Readback.
- FP16 rounding behavior.
- Subnormal behavior.
- Extended-range values.
- Output-range policy.
- Numerical agreement with the corresponding quantized reference.

Distinguish format conversion error from reconstruction error.

Do not describe FP16 as mathematically lossless.

### 12.4 R10G10B10A2

Phase 9 reported successful capability checks and shader compilation, but GPU end-to-end validation remained incomplete.

Complete the missing implementation and validation.

Audit the previous manual packing path using `RWTexture2D<uint>`.

Where supported, prefer a direct typed UAV output path using the appropriate floating-point shader resource declaration and `DXGI_FORMAT_R10G10B10A2_UNORM` UAV.

If manual packing remains necessary:

- Verify actual resource formats.
- Verify UAV formats.
- Verify downstream resource interpretation.
- Verify view compatibility.
- Verify whether a copy or conversion pass is required.
- Include additional processing costs in performance results.

Do not assume that an R32_UINT resource containing packed RGB10A2 bits is automatically usable as an R10G10B10A2_UNORM texture.

### 12.5 R10G10B10A2 readback

Extend the existing GPU test harness to support packed RGB10A2 readback.

Decode the packed representation into a documented numerical reference format.

Validate:

- RGB quantization.
- Alpha quantization.
- Saturation.
- Rounding.
- Channel ordering.
- Bit packing.
- Boundary values.
- GPU/reference agreement.

Document the alpha policy.

Do not silently replace meaningful alpha information with a constant value.

### 12.6 Format quality comparison

Compare:

- RGBA32F.
- RGBA16F.
- R10G10B10A2.
- RGBA8.

Report separately:

- Ground-truth-relative reconstruction quality.
- Format-relative quantization error.
- Input quantization effects.
- Output quantization effects.
- Clipping effects.
- Hash classification changes.
- Banding and gradient behavior.

Prioritize R10G10B10A2 over RGBA8 for further LDR evaluation if actual quality and performance results justify it.

Do not infer equivalent performance solely from equal bytes per pixel.

---

## 13. Stage 10.10 — GPU Numerical Validation

Validate all newly trained models and all retained production candidates.

### 13.1 Required model coverage

Include:

- All five original frozen models.
- All five newly trained R1 models.
- Any additional retained threshold or native-rendering model variants.

### 13.2 Required configuration coverage

Include:

- P0.
- P4_range where retained.
- RGBA32F.
- RGBA16F.
- Supported normalized output formats.
- Applicable output-range policies.
- Adaptive and non-adaptive paths.
- Sparse and dense kernels.

### 13.3 Numerical requirements

Preserve existing Phase 8.5 numerical acceptance criteria.

Reuse the threshold-aware hash validation policy.

Do not require bit-identical classifications at legitimate floating-point threshold boundaries.

Unexplained numerical deviations remain failures.

Validate:

- Coefficient indexing.
- Polyphase indexing.
- Sparse tap ordering.
- Boundary handling.
- DC behavior.
- Model package compatibility.
- Shader fingerprints.
- DXIL integrity.
- Output conversion.

Do not loosen existing tolerances merely to pass newly trained configurations.

Document and justify format-specific tolerances.

---

## 14. Stage 10.11 — Final Performance Benchmarking

### 14.1 Benchmark infrastructure

Reuse the validated Phase 8.5 GPU benchmark infrastructure.

Use GPU timestamps as the primary timing mechanism.

Separate:

- Dispatch-only execution.
- Resource preparation.
- Additional conversion passes.
- Synchronization.
- End-to-end GPU processing time.

### 14.2 Resolutions

Evaluate:

| LR resolution | HR resolution |
|---|---|
| 960×540 | 1920×1080 |
| 1280×720 | 2560×1440 |
| 1920×1080 | 3840×2160 |

Preserve the existing 2× upsampling implementation.

### 14.3 Required candidate matrix

Initially benchmark:

- J0-R1.
- J3-R1.
- J7-R1.
- J9-R1.
- J10-R1.
- RGBA32F.
- RGBA16F.
- R10G10B10A2 where supported.
- RGBA8 where supported.

Use P0 as the primary comparison.

Benchmark retained suppression modes separately.

Compare against the original frozen models where useful.

### 14.4 Content variation

Use representative real-image workloads and controlled synthetic workloads.

Adaptive classifiers may exhibit content-dependent execution behavior.

Include:

- Natural textures.
- GameIR rendered images.
- Smooth gradients.
- High-contrast edges.
- Smooth noise.
- High-frequency content.

### 14.5 Measurement stability

Use:

- Release builds.
- Sufficient warmup.
- At least 100 measured iterations for standard final measurements.
- At least three independent repetitions.
- Rotated or interleaved execution order.
- Identical measurement conditions.

Increase repetition counts when required by unstable results.

Preserve the existing measurement uncertainty and significance policy.

Do not report performance improvements smaller than measurement uncertainty as established gains.

### 14.6 Targeted profiling

Reuse existing Phase 8.5 and Phase 9 profiling evidence.

Collect additional hardware counters only when they answer a concrete unresolved question.

Do not repeat the complete optimization search.

Investigate compact-format performance when necessary, including:

- DRAM traffic.
- VRAM throughput.
- L2 behavior.
- SM throughput.
- Register pressure.
- Occupancy-related stalls.

Do not assume that every GPU has the same dominant bottleneck.

---

## 15. Stage 10.12 — Final Quality–Performance Pareto Frontier

Construct the final frontier using numerically valid configurations.

### 15.1 Candidate dimensions

Record:

- Model identifier.
- Dataset fingerprint.
- Training track.
- Kernel support.
- Active tap count.
- Hash configuration.
- Suppression mode.
- Input format.
- Output format.
- Output-range policy.
- Image-quality metrics.
- Artifact metrics.
- GPU execution time.
- End-to-end processing time.
- Supported hardware.

### 15.2 Model selection

Determine whether the following previous assumptions remain valid:

- J9 provides sufficient quality without adaptive classification.
- J3 provides better reconstruction for complex image structures.
- J7 offers a useful compromise between adaptive quality and classifier cost.
- J10 provides a meaningful low-cost alternative.
- J0 provides sufficient quality improvement to justify its larger reconstruction cost.

Do not select a larger model merely because it is more complex.

Do not select a smaller model merely because it has fewer taps.

### 15.3 Source-specific analysis

Report Pareto frontiers separately for:

- Natural images.
- Matched-degradation GameIR images.
- Native GameIR rendering pairs.
- Floating-point applications.
- Normalized LDR applications.
- Each measured GPU.

A single configuration need not be optimal across every domain.

### 15.4 Runtime profiles

Consider the following profiles.

**Reference**

- Original frozen model configurations.
- P0.
- RGBA32F.
- Existing reference numerical behavior.

**Default**

- Selected production model.
- P0 unless suppression is justified.
- Prefer RGBA16F when validated.
- Explicit output-range policy.

**CompactLDR**

- Selected production model.
- R10G10B10A2 where supported and validated.
- Explicit normalized-output semantics.

**ExperimentalArtifactReduction**

- Selected compatible model.
- P4_range.
- Explicit opt-in configuration.

**LowCost**

- Lightweight model where a distinct performance advantage is demonstrated.

Do not create multiple profiles that resolve to identical configurations.

Retain only profiles that serve meaningfully different application requirements.

Do not automatically select J9-R1 or any other newly trained model as the default before completing evaluation.

---

## 16. Stage 10.13 — Production Runtime Integration

Inspect the existing C++ and HLSL integration structure before designing additional interfaces.

Prefer extending the existing implementation over introducing unnecessary abstraction layers.

### 16.1 Runtime responsibilities

Provide clear runtime support for:

- Model loading.
- Model compatibility validation.
- Shader variant selection.
- Input and output resource binding.
- Resolution validation.
- Texture-format selection.
- Output-range policy.
- Suppression configuration.
- Dispatch dimension calculation.
- Required resource state transitions.
- Error reporting.

### 16.2 D3D12 integration

Preserve the single-dispatch reconstruction architecture.

Avoid:

- Unnecessary full-resolution intermediate textures.
- Unnecessary resource copies.
- Unnecessary UAV barriers.
- Additional full-resolution conversion passes.
- Per-frame model loading.
- Per-frame shader compilation.
- Per-pixel dynamic model selection.

Document resource ownership and synchronization responsibilities.

Validate required resource states and descriptor formats.

Do not introduce hidden global synchronization.

### 16.3 Runtime configuration

Expose a small and explicit configuration surface.

The configuration should represent:

```text
Model
InputFormat
OutputFormat
OutputRangePolicy
SuppressionMode
```

Use the actual repository naming and configuration conventions.

Do not expose every rejected experimental configuration as a production option.

### 16.4 Shader specialization

Preserve the validated shader specialization strategy.

The non-adaptive path must remain free from unnecessary structure tensor and hash-classification calculations.

The suppression-disabled path must not execute suppression operations.

Do not introduce runtime overhead solely to support experimental modes.

### 16.5 Capability fallback

If a requested output format is unsupported:

- Return an explicit unsupported-format result, or
- Use a documented application-selected fallback policy.

Do not silently substitute a format with different range or precision semantics.

### 16.6 Error handling

Provide clear errors for:

- Missing model packages.
- Incompatible coefficients.
- Invalid fingerprints.
- Unsupported output formats.
- Invalid dimensions.
- Invalid resource bindings.
- Unsupported runtime configurations.

Do not proceed with partially initialized runtime resources.

---

## 17. Multi-Workstation Validation

The project is developed on two separate workstations.

Previously used hardware includes:

- NVIDIA GeForce RTX 4060 Ti.
- NVIDIA GeForce RTX 4070 Ti SUPER.
- Intel UHD Graphics 770.

Do not assume that every GPU is available in the current execution environment.

### 17.1 Result isolation

Record:

- Workstation identifier.
- GPU adapter identity.
- Driver version.
- DXC version.
- Shader model.
- Format capabilities.
- Source revision.
- Dataset fingerprint.
- Model fingerprint.
- DXIL SHA-256.
- Benchmark configuration.

Store hardware results independently.

Do not overwrite previously collected results from another workstation.

### 17.2 Validation policy

Complete all required validation on the currently available primary GPU.

Provide a reproducible validation command for the other workstation.

Run additional GPU coverage when the corresponding hardware is available.

Do not classify unavailable secondary hardware as an implementation failure.

However, do not claim cross-vendor or cross-architecture support without actual validation evidence.

### 17.3 Production support claims

Distinguish:

- Implemented functionality.
- Validated hardware.
- Expected compatibility.
- Untested hardware.
- Unsupported capabilities.

Do not mark every potential D3D12 adapter as production-validated based on one NVIDIA GPU.

---

## 18. Storage and Resource Management

Preserve the 100 GB managed reproducibility workspace ceiling.

Before full training:

- Measure the existing dataset footprint.
- Measure available filesystem capacity.
- Reserve training output storage.
- Reserve temporary working storage.
- Identify unnecessary derived caches.

Do not delete source images.

Do not create redundant copies of the complete dataset.

Prefer:

- Lazy LR generation.
- Streaming image loading.
- Bounded patch batches.
- Incremental sufficient-statistics accumulation.
- Compact training checkpoints.
- Numerical coefficient exports.

Evaluation outputs containing full-resolution images must remain bounded.

Generate representative visual comparisons rather than persist every reconstructed image for every model.

Record actual peak storage usage.

---

## 19. Training and Evaluation Reproduction Interface

Provide documented Python or existing CLI entry points for:

1. Importing the local dataset.
2. Validating image files and native GameIR pairs.
3. Generating the frozen manifest.
4. Running representative training tests.
5. Training each model configuration.
6. Running image-quality evaluation.
7. Compiling model-specific shaders.
8. Executing GPU numerical validation.
9. Running GPU benchmarks.
10. Rebuilding the final Pareto frontier.
11. Generating the completion report.

Reuse existing entry points wherever practical.

Suggested orchestration scripts:

```text
scripts/Run-Phase10DatasetValidation.ps1
scripts/Run-Phase10Training.ps1
scripts/Run-Phase10QualityEvaluation.ps1
scripts/Run-Phase10GpuValidation.ps1
scripts/Run-Phase10Benchmark.ps1
scripts/Run-Phase10.ps1
```

The exact file structure is not mandatory.

Do not document CLI options that have not been implemented and tested.

The full workflow must support resume and independent execution of completed stages.

Reuse existing results only when their input fingerprints and experimental configurations remain compatible.

---

## 20. Regression Testing

Run the complete existing regression suite.

Add coverage for:

- Local directory dataset import.
- GameIR native LR/HR pairing.
- Missing and ambiguous image pairs.
- Dataset fingerprint stability.
- Split isolation.
- Training loader compatibility.
- Newly trained model export.
- Newly trained model loading.
- Existing frozen model compatibility.
- Adaptive classifier behavior.
- Non-adaptive bypass.
- Suppression-disabled identity.
- Sparse reconstruction.
- Polyphase ordering.
- FP16 output conversion.
- RGB10A2 output conversion.
- Explicit output-range policy.
- Extended-range numerical behavior.
- Unsupported-format handling.
- Resource binding validation.
- Shader fingerprint validation.
- DXIL integrity.
- Publication safety.

Report actual passed, failed, skipped, deselected, and unsupported test counts.

Do not weaken existing tests or numerical requirements.

---

## 21. Documentation and Integration Examples

Produce practical documentation for third-party developers.

### 21.1 Training reproduction

Document:

- Required dependencies.
- Supported dataset sources.
- Local dataset directory structure.
- Dataset import commands.
- Dataset manifest generation.
- Training configuration.
- Model-training commands.
- Model export.
- Evaluation commands.
- Expected storage requirements.
- Expected numerical repeatability.
- Known limitations.

### 21.2 Runtime integration

Document:

- Supported input resolutions.
- Supported output resolutions.
- Supported scaling factor.
- Supported input and output formats.
- Color representation.
- Output-range policy.
- Alpha semantics.
- Model selection.
- Resource ownership.
- Descriptor requirements.
- Synchronization responsibilities.
- Suppression options.
- Hardware capability requirements.

### 21.3 Examples

Provide a minimal reproducible D3D12 integration example using the existing project architecture.

The example must demonstrate:

- Model loading.
- Input resource preparation.
- Output resource creation.
- RAISR execution.
- Output consumption or readback.
- Error handling.

Do not require a specific game engine for the primary example.

Engine-specific integration is optional.

### 21.4 Published evaluation results

Publish numerical summaries and performance tables where permitted.

Do not automatically publish third-party source images or reconstructed image comparisons.

Use synthetic or explicitly permitted images for public-facing demonstration material.

---

## 22. Required Deliverables

### 22.1 Source code

Deliver:

- Local dataset import support.
- Dataset validation and manifest generation.
- Existing training pipeline integration.
- Newly trained model packages.
- Model-specific shader artifacts.
- Final GPU numerical validation.
- Supported output-format implementations.
- Explicit output-range handling.
- Production runtime configuration.
- Automated tests.
- Reproduction and integration scripts.

### 22.2 Experimental outputs

Use the following logical structure:

```text
outputs/phase10/
    dataset/
    training/
    model_validation/
    quality/
    artifact_analysis/
    formats/
    hardware/
    pareto/
    regression/
    final/
```

The final directory must contain:

```text
completion_gate.json
dataset_fingerprint.json
selected_models.json
runtime_profiles.json
quality_performance_pareto.json
hardware_support.json
limitations.json
```

Every selected runtime configuration must be traceable to:

- Dataset fingerprint.
- Training configuration.
- Model package.
- Shader artifacts.
- Numerical validation results.
- Quality evaluation results.
- Performance measurements.

### 22.3 Documentation

Produce:

```text
docs/phase10_report.md
docs/phase10_training_report.md
docs/phase10_quality_report.md
docs/phase10_format_report.md
docs/phase10_performance_report.md
docs/training_reproduction.md
docs/runtime_integration.md
docs/supported_hardware.md
docs/phase10_user_actions.md
```

Update the main README with actual supported features and verified commands.

Do not describe unvalidated functionality as complete.

---

## 23. Execution Order

Execute the following sequence.

### Step 1 — Dataset readiness

- Inspect the four provided image directories.
- Validate image files.
- Match GameIR LR/HR pairs.
- Recover available provenance.
- Detect duplicates.
- Generate and freeze the dataset manifest.

### Step 2 — Training smoke validation

- Connect the manifest to the existing training pipeline.
- Train representative J0 and J9 configurations.
- Validate model export and reconstruction.
- Verify repeatability.

### Step 3 — Full model retraining

- Retrain J0, J3, J7, J9, and J10.
- Preserve original frozen models.
- Record training coverage and numerical conditioning.

### Step 4 — Validation quality evaluation

- Compare original and newly trained filters.
- Evaluate all three image sources.
- Evaluate matched degradation and native GameIR rendering pairs separately.
- Reassess artifact suppression.

### Step 5 — Runtime output correctness

- Resolve floating-point clipping semantics.
- Validate extended-range behavior.
- Complete RGBA16F verification.
- Complete R10G10B10A2 verification where supported.

### Step 6 — GPU correctness and performance

- Validate newly trained model-specific shaders.
- Benchmark candidate runtime configurations.
- Establish per-device quality–performance frontiers.

### Step 7 — Candidate freezing and held-out evaluation

- Select configurations using validation results.
- Freeze model, suppression, format, and output policies.
- Execute final held-out test evaluation.
- Record all quality and performance limitations.

### Step 8 — Production integration

- Integrate selected configurations.
- Complete C++ and HLSL integration.
- Execute the full regression suite.
- Generate documentation and final completion artifacts.

Do not stop after creating scripts.

Execute the actual training, validation, and evaluation workflows.

Do not proceed to production model selection before obtaining real-image evaluation results.

---

## 24. External Blocker Policy

The user has already prepared the local image directories.

Do not request upstream credentials or repeated dataset downloads unless a concrete missing-data requirement has been demonstrated.

The following are internal engineering tasks:

- Discovering local images.
- Matching native LR/HR pairs.
- Generating manifests.
- Validating image data.
- Integrating existing training code.
- Executing filter training.
- Exporting models.
- Compiling shaders.
- Fixing output-format implementations.
- Running numerical validation.
- Running image-quality evaluation.
- Running GPU benchmarks.
- Updating documentation.

Complete all feasible tasks without unnecessary user intervention.

Request user action only for demonstrated external limitations.

Examples include:

- Missing required image files.
- Unrecoverable source provenance needed for a specific claim.
- Insufficient physical storage.
- Unavailable secondary hardware.
- Unresolved usage restrictions.
- Required application-specific production requirements.

For each genuine blocker, provide:

- Failed operation.
- Exact command.
- Observed error.
- Attempted remediation.
- Affected experimental stages.
- Minimum required user action.

Complete all unrelated tasks first.

---

## 25. Completion Gate

Generate the completion gate from actual execution artifacts.

Report:

```text
LOCAL_DATASET_DISCOVERED
LOCAL_DATASET_VALIDATED
GAMEIR_NATIVE_PAIRS_VALIDATED
DATASET_PROVENANCE_CHARACTERIZED
DATASET_SPLIT_ISOLATION_VALIDATED
DATASET_MANIFEST_FROZEN
DATASET_FINGERPRINT_GENERATED

MATCHED_TRAINING_DEGRADATION_REPRODUCED
TRAINING_SMOKE_TESTS_PASSED
TRAINING_REPEATABILITY_CHARACTERIZED
FROZEN_MODELS_PRESERVED

J0_RETRAINED
J3_RETRAINED
J7_RETRAINED
J9_RETRAINED
J10_RETRAINED

TRAINING_COVERAGE_ANALYZED
NEW_MODELS_EXPORTED
NEW_MODELS_GPU_VALIDATED

NATURAL_IMAGE_EVALUATION_COMPLETE
GAMEIR_MATCHED_EVALUATION_COMPLETE
GAMEIR_NATIVE_EVALUATION_COMPLETE
FROZEN_AND_RETRAINED_MODELS_COMPARED
ARTIFACT_SUPPRESSION_DECISION_COMPLETE

FLOATING_POINT_OUTPUT_POLICY_VALIDATED
EXTENDED_RANGE_STORAGE_VALIDATED
HDR_RECONSTRUCTION_QUALITY_STATUS
RGBA16F_GPU_VALIDATED
RGBA8_GPU_VALIDATED
R10G10B10A2_CAPABILITIES_CHECKED
R10G10B10A2_GPU_VALIDATION_STATUS

PER_MODEL_BENCHMARKS_COMPLETE
QUALITY_PERFORMANCE_PARETO_COMPLETE
FINAL_MODEL_SELECTION_COMPLETE
HELD_OUT_TEST_EVALUATION_COMPLETE

PRODUCTION_RUNTIME_INTEGRATED
RUNTIME_CONFIGURATION_VALIDATED
PRIMARY_GPU_VALIDATION_COMPLETE
CROSS_WORKSTATION_VALIDATION_STATUS

STORAGE_BUDGET_RESPECTED
NO_IMAGE_REDISTRIBUTION_POLICY_ENFORCED
REGRESSION_SUITE_COMPLETE
TRAINING_REPRODUCTION_DOCUMENTED
RUNTIME_INTEGRATION_DOCUMENTED

PRODUCTION_CANDIDATE_READY
PRODUCTION_APPROVAL_STATUS
PHASE10_COMPLETE
```

Use explicit status values:

```text
YES
NO
PARTIAL
FAILED
BLOCKED
UNSUPPORTED
NOT_REQUIRED
DEFERRED
```

Do not mark stages complete merely because their scripts exist.

### 25.1 Mandatory completion conditions

Phase 10 is complete when:

1. The local dataset has been validated and frozen.
2. Training, validation, and test isolation has been established.
3. All five required model configurations have been retrained.
4. Original frozen models remain unchanged.
5. Newly trained models pass numerical validation.
6. Real-image quality comparisons have been completed.
7. Native GameIR evaluation has been completed for valid pairs.
8. Artifact suppression policy is supported by measured evidence.
9. Floating-point output behavior is explicitly defined and validated.
10. RGBA16F has passed GPU end-to-end validation.
11. R10G10B10A2 has been validated or a concrete limitation has been documented.
12. Final quality–performance analysis has been completed.
13. Runtime configurations have been selected.
14. Final held-out evaluation has been completed.
15. Production runtime integration has been completed.
16. The regression suite has passed.
17. Training and runtime integration are reproducibly documented.
18. Third-party image assets remain excluded from public distribution.

A newly trained model is not required to outperform every frozen model.

If an original frozen model remains preferable, retain it and document the evidence.

An optional format or suppression configuration is not required to be adopted.

Unavailable secondary hardware must not prevent completion of otherwise validated primary-device work.

Production approval must remain distinct from experimental and engineering completion.

---

## 26. Final Engineering Principles

Preserve the simplicity of the validated RAISR implementation.

Use actual local datasets rather than repeat unnecessary upstream acquisition.

Keep training and evaluation strictly isolated.

Do not distribute third-party image assets.

Do not overwrite frozen reference models.

Do not change several experimental variables simultaneously.

Do not sacrifice legitimate detail merely to reduce artifact metrics.

Do not confuse floating-point storage support with validated HDR reconstruction quality.

Do not infer performance improvements from theoretical operation counts.

Do not introduce additional full-resolution processing passes without measured justification.

Prefer the smallest model and runtime configuration that satisfies the required image quality and supported application domain.

Select production configurations using reproducible experimental evidence.

The expected outcome is a validated, reproducible, integration-ready RAISR implementation with trained reconstruction filters, documented quality–performance trade-offs, and a practical D3D12 runtime suitable for real-time rendering.
