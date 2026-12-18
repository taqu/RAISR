# Phase 10.5 — Perceptual Quality Evaluation and Rendering-Oriented Filter Optimization

## 1. Objective

The objective of Phase 10.5 is to establish the perceptual quality, generalization capability, and practical competitiveness of RAISR as a lightweight spatial super-resolution solution for real-time rendering.

Phase 10 demonstrated that training-domain specialization improves numerical reconstruction accuracy on native GameIR rendering pairs.

However, PSNR and SSIM alone are insufficient to determine whether an upscaled image is visually preferable to a human observer.

Spatial super-resolution techniques, including AMD FidelityFX Super Resolution 1 (FSR 1), can improve perceived sharpness, edge clarity, and visual detail while increasing pixel-wise reconstruction error.

Consequently, a reduction in PSNR must not automatically be interpreted as a reduction in perceptual image quality.

Conversely, increased sharpness must not automatically be interpreted as improved reconstruction quality.

Phase 10.5 shall establish an evaluation framework that distinguishes:

- Numerical reconstruction fidelity.
- Perceptual similarity to the reference.
- Subjective visual preference.
- Edge and texture reconstruction.
- Unwanted reconstruction artifacts.
- Temporal stability.
- Runtime performance.

The primary engineering goal is to identify the smallest and fastest RAISR configuration that provides convincing perceptual image quality for real-time rendering.

Where practical, improve perceptual quality through offline filter training rather than increasing runtime shader complexity.

---

## 2. Starting Point

### 2.1 Phase 10 results

Phase 10 produced five general-purpose R1 models and two native-rendering D1 models.

The R1 models were trained using 7,257 images under the matched bicubic-AA degradation model.

The D1 models were trained using 2,467 native GameIR LR/HR pairs.

The following results establish the existing numerical baselines.

| Model | D0 Test PSNR | D1 Test PSNR |
|---|---:|---:|
| Bilinear | 33.770 | 30.438 |
| Bicubic | 35.108 | 30.436 |
| J0-R1 | 36.645 | 29.889 |
| J3-R1 | 36.498 | 29.928 |
| J7-R1 | 36.432 | Not reported |
| J9-R1 | 36.365 | 29.886 |
| J10-R1 | 35.709 | 29.984 |
| J3-D1 | Not reported | 30.631 |
| J9-D1 | Not reported | 30.517 |

The existing results demonstrate that native-rendering training recovers the numerical domain gap observed when applying bicubic-trained filters to GameIR native images.

They do not establish perceptual superiority.

### 2.2 Existing model definitions

Preserve the following model families.

| Model | Kernel | Hash configuration | Active taps | Coefficients per component |
|---|---|---|---:|---:|
| J0 | S25 dense | 8×3×2 | 25 | 4,800 |
| J3 | D13 sparse | 8×3×2 | 13 | 2,496 |
| J7 | D13 sparse | 8×1×1 | 13 | 416 |
| J9 | D13 sparse | 1×1×1 | 13 | 52 |
| J10 | S9 dense | 1×1×1 | 9 | 36 |

Preserve all original Phase 5 and Phase 10 model packages.

Do not overwrite existing coefficients, manifests, or evaluation results.

### 2.3 Existing runtime baseline

Preserve:

- G0 direct-load reconstruction.
- FP32 structured coefficient storage.
- H0 hash classification.
- Existing 8×8 thread-group configuration.
- Non-adaptive bypass for J9 and J10.
- Single-dispatch reconstruction.
- P0 suppression-disabled baseline.
- Existing RGBA32F numerical reference path.

Phase 10.5 must not repeat the previously completed GPU architecture optimization searches.

---

## 3. Revised Quality Evaluation Philosophy

### 3.1 PSNR is not the sole acceptance criterion

Retain PSNR and SSIM as numerical reconstruction metrics.

However:

- Do not reject a model solely because its PSNR is lower than bilinear.
- Do not reject a model solely because its PSNR is lower than bicubic.
- Do not reject a model solely because its PSNR is lower than J0.
- Do not assume that the model with the highest PSNR is the visually best model.
- Do not assume that the model with the highest sharpness is the visually best model.
- Do not assume that perceptual metrics perfectly reproduce human preference.

The previous provisional PSNR budget of −0.20 dB relative to J0 shall remain available as a numerical fidelity classification.

It shall no longer act as a universal production rejection threshold.

### 3.2 Distinguish reconstruction objectives

Evaluate three independent quality objectives.

**Reference fidelity**

How accurately does the reconstructed image reproduce the high-resolution reference?

**Perceptual similarity**

How visible are the differences between the reconstructed image and the reference under the intended viewing conditions?

**Visual preference**

Which reconstructed image would a human observer prefer during normal gameplay?

These objectives may disagree.

Such disagreement is an experimental result and must be reported rather than hidden through metric aggregation.

### 3.3 Perception–distortion trade-off

Recognize the established perception–distortion trade-off in image restoration.

A lower pixel-wise reconstruction error does not necessarily correspond to higher perceived image quality.

Use the following research as conceptual background:

- The Perception-Distortion Tradeoff, Blau and Michaeli, CVPR 2018.
- The Unreasonable Effectiveness of Deep Features as a Perceptual Metric, Zhang et al., CVPR 2018.
- FLIP: A Difference Evaluator for Alternating Images, Andersson et al., 2020.
- Image Quality Assessment: Unifying Structure and Texture Similarity, Ding et al.

Do not interpret these studies as evidence that every PSNR regression improves perception.

The relationship must be measured for the actual RAISR configurations.

---

## 4. Scope and Non-Goals

### 4.1 In scope

- Scene-independent dataset evaluation.
- Group-aware training and validation.
- Shared filter-training accumulators.
- Additional native-rendering model training.
- FSR 1 baseline integration.
- FLIP, LPIPS, and DISTS evaluation.
- Reference-based and reference-free human preference testing.
- Frequency response and filter behavior analysis.
- Controlled perceptual-oriented training objectives.
- Artifact suppression reassessment.
- Temporal stability evaluation.
- Targeted GPU performance comparisons.
- Perceptual quality–performance Pareto analysis.

### 4.2 Out of scope

- Neural-network-based runtime reconstruction.
- Temporal accumulation within RAISR.
- Motion-vector-dependent reconstruction.
- Frame generation.
- Replacing RAISR with a neural super-resolution architecture.
- Unrestricted model architecture search.
- Repeating Phase 6–8 GPU optimization experiments.
- Adding unnecessary full-resolution processing passes.
- Finalizing all HDR and texture-format integration issues.
- Publishing third-party image assets.

FSR 2, FSR 3, and later temporal reconstruction systems are not required baselines for this phase.

The primary external comparison is FSR 1 because it is a spatial reconstruction technique.

---

## 5. Stage 10.5.1 — Dataset Isolation and Generalization

### 5.1 Available datasets

Use the existing local assets:

```
datasets/
    gameir/
        hr/
        lr/
    openimages/
    pd12m/
```

Do not require additional downloads unless a specific experimental limitation cannot be resolved using the existing population.

Preserve the Phase 10 dataset manifests and fingerprints.

### 5.2 Audit existing splits

Phase 10 reports that GameIR training, validation, and test populations contain different frames from overlapping scenes and sequences.

This establishes frame-level separation but does not establish scene-independent generalization.

Audit:

- Scene identifiers.
- Sequence identifiers.
- Town identifiers.
- Camera trajectories.
- Frame identifiers.
- Exact duplicates.
- Near-duplicate frames.
- Official upstream split restrictions.

Recover the actual scene and sequence metadata wherever possible.

Do not fabricate missing group identifiers.

### 5.3 Establish group-disjoint evaluation

Construct a separate experimental split in which related scenes and sequences do not cross training, validation, and test populations.

Prefer scene-level isolation.

Preserve official GameIR test restrictions where identifiable.

Where possible, include a town-independent evaluation.

The current population reportedly contains 14 scenes and 15 sequences. Verify these counts from the actual dataset.

If the number of independent groups is insufficient for a reliable fixed split, use grouped cross-validation or leave-one-scene-out evaluation.

Do not randomly assign individual frames from the same sequence across splits.

### 5.4 Preserve historical evaluation

Retain the existing Phase 10 frame-disjoint evaluation results.

Report them as:

```
Evaluation Track A:
Within-scene, unseen-frame evaluation
```

Report the new group-disjoint results as:

```
Evaluation Track B:
Unseen-scene or unseen-sequence evaluation
```

Do not combine these populations into a single generalization claim.

### 5.5 Previously evaluated test populations

The Phase 10 test results have already been observed.

Do not treat the same population as a completely untouched final test set for newly designed Phase 10.5 experiments.

Reserve previously unused groups where available.

If no independent untouched population is available:

- Freeze a grouped evaluation protocol before new experiments.
- Avoid tuning parameters against evaluation folds.
- Use nested grouped validation when practical.
- Explicitly identify the results as internal cross-validation rather than independent external testing.

Do not claim broader game-engine generalization based solely on GameIR.

### 5.6 Required outputs

Generate:

```
outputs/phase10_5/dataset/
    group_inventory.json
    original_split_audit.json
    grouped_manifest.parquet
    grouped_split_statistics.json
    duplicate_audit.json
    generalization_protocol.json
    dataset_fingerprint.json
```

---

## 6. Stage 10.5.2 — Shared Sufficient-Statistics Accumulation

### 6.1 Objective

Reduce repeated image scanning and enable efficient grouped cross-validation.

The existing RAISR training procedure accumulates least-squares statistics.

For a given hash bucket and polyphase:

```
Q = sum(x * transpose(x))
V = sum(x * y)
```

The filter is obtained using the existing solver and constraints.

### 6.2 Shared accumulator

Investigate a shared S25, 48-bucket accumulator.

Where mathematically equivalent, derive smaller model configurations from the shared statistics.

Potential operations include:

- Selecting kernel-support submatrices.
- Selecting corresponding target subvectors.
- Merging hash buckets.
- Combining scene-level accumulators.
- Excluding scene-level accumulators.
- Re-solving with alternative regularization.

Do not project already solved dense filter coefficients as a substitute for solving the corresponding sparse least-squares problem.

Sparse models must be solved using their appropriate reduced statistics.

### 6.3 Group-level accumulation

Store sufficient statistics separately for each verified scene or sequence group.

Enable construction of training statistics from the selected training groups.

Prefer summing eligible training-group statistics directly.

Subtraction from global statistics may also be supported if its numerical behavior is validated.

Do not include validation or test statistics in the resulting training accumulator.

### 6.4 Equivalence verification

Verify shared-accumulator results against independent direct training.

Equivalence requires compatible:

- Sample populations.
- Boundary exclusions.
- Polyphase ordering.
- Feature extraction.
- Hash thresholds.
- Bucket merge mappings.
- Sample weighting.
- Accumulation precision.
- DC constraints.
- Regularization semantics.

If these conditions cannot be established, retain the independent accumulation path.

Do not claim equivalent models solely because their coefficient dimensions match.

---

## 7. Stage 10.5.3 — Complete Native-Rendering Model Family

Train the remaining native GameIR model configurations.

| Model | Kernel | Hashes | Requirement |
|---|---|---:|---|
| J0-D1 | S25 | 48 | Required |
| J3-D1 | D13 | 48 | Existing baseline; retrain for grouped evaluation |
| J7-D1 | D13 | 8 | Required |
| J9-D1 | D13 | 1 | Existing baseline; retrain for grouped evaluation |
| J10-D1 | S9 | 1 | Required |

Use distinct identifiers for newly generated grouped-evaluation models.

For example:

```
J0-D1-G1
J3-D1-G1
J7-D1-G1
J9-D1-G1
J10-D1-G1
```

Do not overwrite the original D1 models.

### 7.1 Primary training objective

Initially preserve the existing pixel-MSE least-squares objective.

This establishes a controlled baseline for subsequent perceptual-oriented training experiments.

### 7.2 Threshold policy

Preserve the existing calibrated thresholds for the initial experiment.

If native-rendering content produces insufficient hash-bucket coverage, evaluate native threshold calibration separately.

Use training groups only.

Do not estimate thresholds from held-out scenes.

### 7.3 Training reports

Record:

- Training groups.
- Training image count.
- Effective sample count.
- Samples per hash bucket.
- Samples per polyphase.
- Empty or underrepresented buckets.
- Matrix conditioning.
- Solver fallbacks.
- DC behavior.
- Coefficient magnitudes.
- Training time.
- Peak memory usage.
- Model fingerprints.

---

## 8. Stage 10.5.4 — Perceptual Evaluation Infrastructure

### 8.1 Required metrics

Implement or integrate the following metrics.

| Metric | Direction | Role |
|---|---|---|
| Luma PSNR | Higher | Numerical fidelity |
| RGB PSNR | Higher | Numerical fidelity |
| SSIM | Higher | Structural fidelity |
| MS-SSIM | Higher | Multi-scale structural fidelity |
| FLIP | Lower | Primary rendering-oriented perceptual error |
| LPIPS | Lower | Deep-feature perceptual distance |
| DISTS | Lower | Structure and texture similarity |
| Edge RMSE | Lower | Edge reconstruction error |
| Flat-region RMSE | Lower | Smooth-region stability |
| Ringing | Lower | Artifact detection |
| Overshoot / undershoot | Lower | Artifact detection |
| Gradient error | Lower | Detail reconstruction accuracy |

FLIP, LPIPS, and DISTS must be evaluation-time dependencies only.

They must not introduce additional runtime dependencies into the RAISR shader or C++ runtime.

Do not implement neural perceptual metrics using undocumented approximate formulas.

Use established implementations and pin their versions.

If LPIPS or DISTS cannot be executed because of a demonstrated dependency limitation, complete FLIP and the remaining independent evaluation tasks and report the missing metric explicitly.

### 8.2 FLIP

Use the official FLIP implementation as the reference:

https://github.com/NVlabs/flip

LDR-FLIP is the primary requirement for this phase.

Record:

- Implementation version.
- Color representation.
- Display assumptions.
- Pixels per degree.
- Viewing distance or equivalent viewing configuration.
- Image dimensions.
- Evaluation region.

Report:

- Mean FLIP.
- Median per-image FLIP.
- Relevant percentiles.
- Per-image FLIP differences.
- Spatial error maps for selected local examples.

Do not evaluate encoded RGB as linear RGB or vice versa.

Use the input representation required by the selected FLIP implementation.

HDR-FLIP is optional until the extended-range output pipeline has been finalized.

### 8.3 LPIPS

Reference implementation:

https://github.com/richzhang/PerceptualSimilarity

Record:

- Backbone.
- Weight version.
- Input normalization.
- Evaluation resolution.
- Border policy.
- Tiling policy, if any.

Do not silently resize all images to a small fixed resolution.

If full-resolution evaluation exceeds available memory, use a deterministic, documented ROI or tiling policy and characterize its effect.

### 8.4 DISTS

Reference implementation:

https://github.com/dingkeyan93/DISTS

Use DISTS to complement pixel-wise metrics and investigate reconstruction of structures and textures.

Do not interpret DISTS as a direct measurement of subjective visual preference.

Record the implementation version and preprocessing configuration.

### 8.5 Common metric protocol

For all methods:

- Use identical LR inputs.
- Use identical HR references.
- Use consistent image alignment.
- Use documented color conversions.
- Use identical evaluated regions.
- Preserve the same border exclusion policy.
- Use identical clipping policies within a comparison track.

Retain the existing eight-pixel border exclusion for compatibility with previous metrics.

Additionally, report full-frame and boundary-specific results where appropriate.

Do not hide edge-of-image artifacts through border cropping alone.

### 8.6 Metric validation

Verify metric behavior using:

- Identical image pairs.
- Controlled blur.
- Controlled sharpening.
- Small spatial translations.
- Ringing.
- Added noise.
- Banding.
- Aliasing.

The purpose is to detect incorrect metric inputs and understand metric sensitivity.

Do not expect every metric to rank these distortions identically.

---

## 9. Stage 10.5.5 — FSR 1 Baseline Integration

### 9.1 Objective

Establish a practical comparison against a widely used spatial super-resolution technique designed for real-time rendering.

Use the official FSR 1 implementation as the reference.

Official resources:

https://github.com/GPUOpen-Effects/FidelityFX-FSR

https://gpuopen.com/fidelityfx-superresolution/

Inspect the actual upstream implementation and integration documentation.

Pin the source revision.

Preserve applicable license notices.

### 9.2 Required baseline methods

| ID | Method |
|---|---|
| B0 | Bilinear |
| B1 | Bicubic |
| B2 | Lanczos2 |
| B3 | FSR 1 EASU only |
| B4 | FSR 1 EASU + RCAS |
| B5 | Bilinear + controlled sharpening |
| B6 | Bicubic + controlled sharpening |

Lanczos2 and the simple sharpening baselines provide additional diagnostic comparisons.

FSR 1 EASU only is an intermediate diagnostic baseline.

EASU plus RCAS represents the complete sharpened FSR 1 configuration.

Do not substitute an approximate EASU or RCAS implementation and label it as official FSR 1.

### 9.3 RCAS strength sweep

Evaluate several documented RCAS sharpness settings.

Include:

- RCAS disabled.
- Conservative sharpening.
- Moderate sharpening.
- Strong sharpening.

Select valid parameter values according to the official implementation.

Do not assume that a larger numerical sharpness parameter always corresponds to stronger sharpening.

Record both the external parameter and its effective interpretation.

Select representative settings using validation data only.

### 9.4 Fair input conditions

Use:

- Identical 2× scaling.
- Identical LR images.
- Identical target dimensions.
- Compatible color representation.
- Identical display conditions.
- Documented input-range semantics.

Follow the official FSR 1 input requirements.

Do not penalize FSR 1 through incorrect gamma handling, incompatible input formats, or unintended additional image processing.

Do not modify the RAISR training domain simply to make the FSR comparison favorable.

If methods require different input representations, explicitly account for the necessary conversions.

### 9.5 PSNR and perceptual disagreement

Explicitly investigate cases in which:

- FSR 1 scores below bilinear in PSNR.
- RAISR scores below bilinear in PSNR.
- RCAS reduces PSNR but improves a perceptual metric.
- A method improves PSNR but appears visually blurred.
- A method improves perceived sharpness while introducing ringing or aliasing.
- Different perceptual metrics disagree.

Do not assume these cases exist before measuring them.

Record actual observations.

The purpose is to establish whether a numerical regression represents a real visual degradation or a perception–distortion trade-off.

### 9.6 Performance comparison

Measure FSR 1 using its actual GPU execution path.

Include:

- EASU dispatch time.
- RCAS dispatch time.
- Intermediate resource traffic.
- Required barriers and transitions.
- Additional conversion operations.
- Combined execution time.

Compare the complete FSR 1 path against the complete RAISR path.

Do not compare a single FSR pass against the entire RAISR pipeline, or vice versa, without clearly labeling the comparison as pass-specific.

---

## 10. Stage 10.5.6 — Perceptual Re-evaluation of Existing Models

Before changing the training objective, evaluate the existing filters using the expanded metric framework.

### 10.1 Required model population

Include:

- J0-R1.
- J3-R1.
- J7-R1.
- J9-R1.
- J10-R1.
- J3-D1.
- J9-D1.
- Newly generated grouped native-rendering models.
- All retained interpolation and FSR 1 baselines.

Include the original Phase 5 models where necessary to complete the outstanding frozen-versus-retrained comparison.

Use P0 as the initial RAISR configuration.

### 10.2 Evaluation domains

Report independently:

- Open Images D0.
- PD12M D0.
- GameIR D0.
- GameIR D1, unseen frames.
- GameIR D1, unseen scenes or sequences.
- Existing synthetic diagnostic images.

Do not aggregate these into a single score without preserving the domain-specific results.

### 10.3 Paired degradation comparison

Use the same GameIR HR images to construct:

- Matched bicubic-AA LR inputs.
- Original native-rendering LR inputs.

This experiment must hold image content constant while changing the input degradation.

Determine whether differences are caused primarily by:

- Image content.
- Degradation mismatch.
- Native rendering aliasing.
- Reference alignment.
- Hash classification behavior.
- Reconstruction filter response.

This comparison is required before attributing PSNR degradation to the absence of photographic noise.

### 10.4 Content categories

Include representative regions containing:

- Foliage.
- Thin geometry.
- Fences.
- Road markings.
- Text and signs.
- Building edges.
- Repeated patterns.
- High-frequency textures.
- Smooth gradients.
- Flat shaded surfaces.
- Specular highlights.
- Low-contrast textures.

Use deterministic region-selection rules.

Do not choose only examples that favor a particular model.

---

## 11. Stage 10.5.7 — Human Preference Evaluation

### 11.1 Objective

Establish whether improvements in perceptual metrics correspond to actual human visual preference.

Automated perceptual metrics must not be treated as complete substitutes for human evaluation.

### 11.2 Local comparison viewer

Implement a lightweight local evaluation tool.

Use Python or the existing project UI infrastructure.

Required functionality:

- Randomized A/B method assignment.
- Hidden method identifiers.
- Identical image positions.
- Synchronized pan and zoom.
- Native-resolution display.
- Full-frame viewing.
- 1:1 pixel inspection.
- Synchronized ROI selection.
- Rapid A/B switching.
- Equal-preference option.
- Optional artifact annotations.
- Reproducible randomization.
- Local result export.

Do not show PSNR, FLIP, model complexity, or GPU performance while the observer makes a visual preference decision.

### 11.3 Separate evaluation protocols

Implement two independent protocols.

**H0 — Reference-based evaluation**

Display the HR reference.

Ask which reconstruction more closely resembles the reference in perceptually important characteristics.

**H1 — Reference-free preference**

Do not display the HR reference.

Ask which reconstruction appears more convincing, natural, and visually preferable.

H1 is particularly relevant to normal gameplay, where users do not have an HR reference.

Do not combine H0 and H1 votes into an undocumented aggregate score.

### 11.4 Comparison conditions

Prioritize:

- Bilinear versus FSR 1.
- Bicubic versus FSR 1.
- FSR 1 versus J3-R1.
- FSR 1 versus J9-R1.
- FSR 1 versus J3-D1.
- FSR 1 versus J9-D1.
- J3-D1 versus J9-D1.
- MSE-trained versus perceptual-oriented RAISR filters.

Use a balanced comparison schedule rather than requiring every possible model pair.

### 11.5 Viewing policy

Record:

- Display resolution.
- Effective image display size.
- Display scaling.
- Viewing distance, where available.
- Color-management configuration.
- Zoom level.
- Evaluation protocol.

Do not use browser or operating-system resampling that differs between methods.

Where practical, evaluate both normal gameplay viewing conditions and enlarged diagnostic inspection.

### 11.6 Human study limitations

Do not fabricate observer responses.

Do not use an LLM or an automated image metric as a human participant.

Provide the evaluation tool and run its functional tests even if human observers are unavailable.

If only one observer is available, describe the results as an individual preference assessment.

Do not claim population-level subjective superiority without sufficient independent observer evidence.

Human data collection must remain separate from implementation completion.

### 11.7 Analysis

Report:

- Pairwise win rate.
- Loss rate.
- Tie rate.
- Number of comparisons.
- Number of observers.
- Content-category results.
- Confidence intervals where appropriate.

A Bradley–Terry or another suitable pairwise preference model may be used when sufficient data is available.

Handle ties explicitly.

Do not treat repeated votes from the same observer or repeated frames from the same scene as independent observations.

---

## 12. Stage 10.5.8 — Filter Response and Artifact Analysis

### 12.1 Coefficient analysis

For every retained model, inspect:

- Coefficient distribution.
- Positive and negative coefficient magnitudes.
- Coefficient sum.
- DC gain.
- L1 norm.
- L2 norm.
- Polyphase variation.
- Hash-bucket variation.
- Directional behavior.

Compare R1 and D1 models.

Determine whether native-rendering training changes the reconstruction filter toward:

- Stronger low-pass behavior.
- Weaker sharpening.
- Different directional response.
- Reduced negative lobes.
- Improved edge preservation.

Do not assume that higher PSNR necessarily implies weaker sharpening.

### 12.2 Frequency response

Evaluate per-polyphase frequency responses.

For a fixed kernel:

```
H_p(ωx, ωy) =
    sum over taps k of
    h_p[k] * exp(-i * (ωx * dx[k] + ωy * dy[k]))
```

For adaptive models, analyze representative fixed hash buckets separately.

The complete adaptive reconstruction system is not globally shift-invariant.

Do not describe a single fixed-bucket frequency response as the complete frequency response of the adaptive algorithm.

For the polyphase system, additionally characterize reconstructed baseband response and spectral imaging behavior.

### 12.3 Synthetic response tests

Include:

- Impulse response.
- Step edge response.
- Slanted edges.
- Thin lines.
- Sinusoidal patterns.
- Frequency sweeps.
- Checkerboards.
- Zone plates.
- Smooth ramps.
- Constant-color inputs.

Measure:

- Passband gain.
- High-frequency amplification.
- Directional anisotropy.
- Phase-dependent behavior.
- Overshoot.
- Undershoot.
- Ringing extent.
- Spectral images.
- Aliasing amplification.

### 12.4 Sharpening versus reconstruction

Distinguish:

- Correct reconstruction of HR detail.
- Increased edge contrast.
- Amplification of existing aliasing.
- Artificial high-frequency detail.
- Noise amplification.

A larger gradient magnitude does not necessarily indicate more accurate reconstruction.

Compare reconstructed gradients against the actual HR reference.

Use frequency and artifact analysis to explain metric disagreements.

---

## 13. Stage 10.5.9 — Perceptual-Oriented Filter Training

### 13.1 Primary constraint

Maintain the existing RAISR runtime architecture.

Prefer improvements that modify only:

- Training objective.
- Training sample weighting.
- Regularization.
- Learned coefficient values.

Do not initially increase:

- Tap count.
- Hash-bucket count.
- Runtime texture reads.
- Structure tensor complexity.
- Runtime shader passes.
- Intermediate texture requirements.

### 13.2 MSE baseline

Preserve the current objective:

```
L0 = ||Y_pred - Y_ref||²
```

All experimental training objectives must be compared against this baseline.

Use identical training populations when isolating objective-function effects.

### 13.3 Gradient-aware least squares

Investigate:

```
L1 = L0
   + lambda_g * ||Dx(Y_pred - Y_ref)||²
   + lambda_g * ||Dy(Y_pred - Y_ref)||²
```

Here, Dx and Dy are fixed horizontal and vertical finite-difference operators.

The objective penalizes incorrect gradient reconstruction rather than simply rewarding larger gradients.

Use fixed operators and documented boundary handling.

Normalize the gradient term so that the relative weighting is interpretable.

### 13.4 Multi-scale reconstruction objective

Investigate:

```
L2 = L0
   + sum over scales s of
       lambda_s * ||B_s(Y_pred - Y_ref)||²
```

Here, B_s represents a fixed spatial-frequency or multi-scale filtering operator.

Possible operators include:

- Gaussian smoothing.
- Difference of Gaussians.
- Laplacian filters.
- Fixed band-pass filters.

Use fixed linear operators.

Do not interpret multi-scale error weighting as a validated perceptual loss until its effects have been measured.

### 13.5 Content-weighted least squares

Investigate a simpler weighted least-squares objective:

```
L3 = sum over pixels i of
       w_i * (Y_pred[i] - Y_ref[i])²
```

Weights must be non-negative and fixed before solving the filter coefficients.

Possible weighting signals include:

- Reference gradient strength.
- Local contrast.
- Thin-structure masks.
- Texture-region masks.

Prevent extreme weights from dominating the training process.

Do not eliminate flat regions from training.

Preserve DC and smooth-gradient behavior.

### 13.6 Mathematical correctness

Gradient and multi-scale operators may couple reconstructed pixels belonging to different polyphase indices or different hash buckets.

Do not assume that the existing independent-bucket normal equations remain valid.

For fixed input-derived hash assignments, formulate the full reconstructed output as:

```
Y_pred = A * h
```

For a fixed linear operator B:

```
L = ||A*h - y||²
  + lambda * ||B*(A*h - y)||²
```

The corresponding unconstrained normal equations are:

```
Q = Aᵀ*A + lambda*Aᵀ*Bᵀ*B*A

V = Aᵀ*y + lambda*Aᵀ*Bᵀ*B*y
```

Implement the required cross-polyphase and cross-bucket statistics where applicable.

Preserve the existing DC constraints and solver requirements.

Do not silently approximate the coupled objective using independent bucket solves.

Validate any proposed approximation against a small exact reference problem.

### 13.7 Initial experimental matrix

Start with J9-D1 because it has only 52 coefficients per reconstructed component.

This makes it a practical initial candidate for coupled optimization.

Then extend successful objectives to J3-D1 or J7-D1.

Suggested experiments:

| ID | Objective |
|---|---|
| L0 | Existing pixel MSE |
| L1 | Pixel MSE + gradient error |
| L2 | Pixel MSE + multi-scale error |
| L3 | Content-weighted pixel MSE |

For weighted terms, begin with a small predeclared parameter sweep.

Suggested initial normalized weight values:

```
0.0
0.01
0.03
0.10
0.30
1.00
```

These values are initial experimental proposals, not established optimal parameters.

Normalize objective terms appropriately before applying the sweep.

Do not compare raw lambda values across objectives with different units or scales.

Select weights using validation groups only.

### 13.8 Coefficient regularization

Investigate regularization only where necessary.

Potential controls include:

- Existing ridge regularization.
- Coefficient-energy penalties.
- DC preservation constraints.
- Excessive gain penalties.
- Polyphase consistency constraints.

Do not add every possible penalty simultaneously.

Use controlled ablation experiments.

### 13.9 Optional residual-strength control

Investigate offline blending between a learned filter and a compatible fixed interpolation kernel.

For compatible supports:

```
h_alpha = h_base + alpha * (h_learned - h_base)
```

This allows the reconstruction strength to be adjusted through precomputed coefficients.

Evaluate conservative and stronger reconstruction settings.

Where all required taps are already present, this may preserve the original runtime operation count.

Verify:

- Kernel-support compatibility.
- Polyphase alignment.
- DC gain.
- Coefficient precision.
- Artifact behavior.

Do not add a runtime sharpening pass merely to implement this experiment.

### 13.10 Deferred non-quadratic objectives

Direct optimization of FLIP, LPIPS, or DISTS is not required in this phase.

These objectives are generally not equivalent to the existing closed-form least-squares training problem.

If quadratic and weighted objectives fail to provide useful improvements, document a potential future nonlinear coefficient-optimization experiment.

Do not introduce unnecessary neural training infrastructure during the initial Phase 10.5 experiments.

### 13.11 Acceptance

A perceptual-oriented objective may be retained when it demonstrates:

- Improved perceptual metrics or human preference.
- Acceptable reconstruction fidelity.
- Controlled artifact behavior.
- Preserved DC response.
- Numerical stability.
- Generalization to held-out groups.
- No unjustified runtime complexity increase.

A PSNR reduction alone is not sufficient grounds for rejection.

A perceptual-metric improvement alone is not sufficient grounds for production acceptance.

---

## 14. Stage 10.5.10 — Artifact Suppression Reassessment

### 14.1 Existing candidates

Preserve:

- P0: suppression disabled.
- P4_range: experimental adaptive suppression.

Do not repeat the complete Phase 9 suppression search.

### 14.2 Perceptual evaluation

Evaluate P4_range using:

- FLIP.
- LPIPS.
- DISTS.
- PSNR.
- Edge RMSE.
- Ringing measurements.
- Human preference, where available.

Determine whether P4_range:

- Removes genuinely objectionable artifacts.
- Suppresses correct high-frequency detail.
- Produces visually excessive blur.
- Improves temporal stability.
- Remains useful after native-rendering training.

### 14.3 Runtime policy

P0 remains the default experimental configuration.

Retain P4_range only if the measured benefits justify its quality and performance costs.

Prefer modifying offline filter coefficients over adding runtime suppression operations when both approaches provide comparable results.

---

## 15. Stage 10.5.11 — Temporal Stability Evaluation

RAISR is a spatial reconstruction method, but its output will be consumed as a sequence of rendered frames.

A method that performs well on isolated images may produce objectionable flickering during motion.

### 15.1 Real sequence evaluation

Use ordered GameIR frames where valid sequence information is available.

Preserve frame ordering.

Do not construct artificial video sequences from randomly selected unrelated images.

Evaluate:

- Bilinear.
- Bicubic.
- FSR 1 EASU.
- FSR 1 EASU + RCAS.
- J3-R1.
- J9-R1.
- J3-D1.
- J9-D1.
- Retained perceptual-oriented models.

### 15.2 Controlled temporal tests

Generate synthetic sequences containing:

- Subpixel-translated thin lines.
- Slowly moving diagonal edges.
- Moving fences.
- Repeated textures.
- Moving high-frequency patterns.
- Smooth camera pans.

Generate mathematically consistent LR and HR frames.

Evaluate:

- Edge shimmer.
- Detail popping.
- Hash-bucket transitions.
- Frame-to-frame reconstruction error.
- Periodic phase artifacts.
- Temporal variation of sharpening.

### 15.3 Temporal metrics

Where appropriate, compare frame-to-frame changes against corresponding HR reference changes.

For example:

```
E_t =
    (Y_pred[t] - Y_pred[t-1])
    -
    (Y_ref[t] - Y_ref[t-1])
```

Treat this as a reference-relative temporal diagnostic.

It is not a complete motion-compensated temporal quality metric.

If reliable motion information is available, optionally evaluate motion-compensated error using appropriate occlusion masks.

Do not interpret natural motion as flickering.

### 15.4 Temporal visual comparison

Provide synchronized playback of competing methods.

Hide method names during preference evaluation.

Use identical playback timing and display settings.

Keep generated sequence assets local.

If the available GameIR frames are too sparsely sampled for meaningful temporal evaluation, report this limitation and retain the synthetic sequence tests.

---

## 16. Stage 10.5.12 — Statistical Evaluation

### 16.1 Paired analysis

All comparative quality analysis must use paired samples.

For each method pair, compute differences on identical input images.

Report:

- Mean paired difference.
- Median paired difference.
- Confidence interval.
- Relevant percentiles.
- Improvement frequency.
- Regression frequency.
- Worst-case samples.

### 16.2 Group-aware uncertainty

Use scene-level or sequence-level resampling for correlated GameIR frames.

Do not treat every frame as an independent scene.

Report the number of independent groups alongside the number of images.

Where only a small number of independent groups exists, emphasize per-group results and characterize the uncertainty limitations.

### 16.3 Metric disagreement

Generate a dedicated metric-disagreement report.

Identify cases in which:

- PSNR improves but FLIP worsens.
- PSNR worsens but FLIP improves.
- FLIP and LPIPS disagree.
- DISTS disagrees with pixel-wise metrics.
- Human preference disagrees with automated metrics.
- Static-image quality disagrees with temporal quality.

Provide local visual examples.

Do not discard contradictory cases.

### 16.4 No arbitrary aggregate quality score

Do not combine PSNR, FLIP, LPIPS, SSIM, and DISTS into a single weighted quality score without explicit justification.

Prefer separate quality dimensions and Pareto analysis.

If an aggregate score is explored, document its normalization, weights, sensitivity, and limitations.

Do not use an aggregate score to conceal a significant failure in an individual metric.

---

## 17. Stage 10.5.13 — Targeted GPU Performance Validation

### 17.1 Objective

Establish whether the perceptual-quality candidates remain competitive for real-time rendering.

This is a targeted comparison, not a replacement for the later runtime finalization phase.

### 17.2 Required candidates

Benchmark:

- Bilinear.
- Bicubic.
- FSR 1 EASU only.
- FSR 1 EASU + RCAS.
- J0-D1.
- J3-D1.
- J7-D1.
- J9-D1.
- J10-D1.
- Retained R1 candidates.
- Retained perceptual-oriented filter variants.
- P4_range where retained.

Use the validated GPU reconstruction architecture.

### 17.3 Resolution targets

| LR resolution | HR resolution |
|---|---|
| 960×540 | 1920×1080 |
| 1280×720 | 2560×1440 |
| 1920×1080 | 3840×2160 |

### 17.4 Output formats

Use a common validated output format for direct comparisons.

Prefer RGBA16F where the complete execution path has been validated.

Retain RGBA32F as the numerical reference.

If methods require different intermediate formats, report the difference and its associated memory traffic.

Do not claim support for unvalidated format combinations.

Full R10G10B10A2 and HDR finalization remains a subsequent task.

### 17.5 Measurement protocol

Use:

- Release builds.
- GPU timestamp queries.
- At least 20 warmup iterations.
- At least 100 measured iterations.
- At least three independent repetitions.
- Rotated or interleaved benchmark order.
- Identical measurement conditions.

Increase repetitions when results are unstable.

Record:

- Median dispatch time.
- End-to-end GPU execution time.
- Measurement variance.
- Intermediate resource size.
- Output format.
- GPU adapter.
- Driver version.
- DXC version.
- Shader fingerprints.

Do not use CPU evaluation time as a substitute for GPU execution time.

### 17.6 Performance interpretation

The previous project phases identified memory bandwidth as a major bottleneck for some output formats.

Consequently:

- Reduced tap count does not guarantee proportional speedup.
- Removing hash classification does not guarantee proportional speedup.
- Equal output bytes per pixel do not guarantee equal performance.
- A two-pass algorithm may incur additional intermediate memory traffic.

Measure actual GPU performance.

Do not predetermine the performance winner.

### 17.7 Hardware availability

Use currently available hardware.

Preserve separately identified results for RTX 4060 Ti, RTX 4070 Ti SUPER, Intel UHD Graphics 770, or other available adapters.

Unavailable secondary hardware must not block all Phase 10.5 work.

Do not claim cross-device superiority without measured evidence.

---

## 18. Stage 10.5.14 — Perceptual Quality–Performance Pareto Frontier

### 18.1 Candidate dimensions

Construct Pareto comparisons using:

- FLIP.
- LPIPS.
- DISTS.
- Human preference, where available.
- PSNR.
- SSIM.
- Temporal stability.
- Artifact measurements.
- GPU execution time.
- End-to-end processing cost.

Do not require every candidate to maximize every metric.

### 18.2 Separate frontiers

Generate independent frontiers for:

- General photographic content.
- Matched-degradation game images.
- Native-rendering GameIR content.
- Scene-independent native-rendering evaluation.
- Individual measured GPUs.

### 18.3 Numerical fidelity classification

Preserve the previous numerical quality budget as an informational classification.

Example classifications:

```
NUMERICAL_WITHIN_BUDGET
NUMERICAL_OUTSIDE_BUDGET
NUMERICAL_INCONCLUSIVE
```

These classifications must not automatically determine perceptual acceptance.

### 18.4 Perceptual classification

Use evidence-based classifications such as:

```
PERCEPTUAL_IMPROVEMENT_SUPPORTED
PERCEPTUAL_EQUIVALENCE_SUPPORTED
PERCEPTUAL_REGRESSION_SUPPORTED
PERCEPTUAL_METRICS_DISAGREE
PERCEPTUAL_INCONCLUSIVE
```

Statistical non-significance alone does not establish equivalence.

Define practical equivalence margins before evaluating the final held-out population.

Do not invent universal FLIP, LPIPS, or DISTS thresholds without supporting calibration.

### 18.5 Artifact and temporal guardrails

Retained models must satisfy predeclared, application-relevant guardrails for:

- Excessive ringing.
- Severe overshoot.
- DC instability.
- Polyphase discontinuities.
- Temporal shimmer.
- Unacceptable texture destruction.
- Numerical correctness.

A favorable perceptual score must not excuse severe reconstruction failures.

### 18.6 FSR 1 competitiveness

For each serious production candidate, determine whether it provides:

- Comparable perceptual quality at lower GPU cost.
- Better perceptual quality at comparable GPU cost.
- A useful alternative quality–performance trade-off.
- Lower memory requirements.
- Simpler single-dispatch integration.

Do not claim superiority when the measured results are inconclusive.

If FSR 1 remains preferable under the tested conditions, report that result honestly.

### 18.7 Candidate profiles

Consider the following provisional profiles.

**Reference**

- Highest-fidelity reconstruction candidate.
- No requirement to minimize computational cost.

**GeneralPurpose**

- R1 or another validated general-image model.
- Balanced perceptual quality and performance.

**RenderingQuality**

- Native-rendering model.
- Prioritize game-content perceptual quality and stability.

**RenderingPerformance**

- Prefer a non-adaptive or otherwise lightweight model when its visual quality is competitive.

**ExperimentalPerceptual**

- Alternative training objective or coefficient-strength configuration.
- Explicit opt-in.

Do not automatically designate J3 or J9 as the production model.

Retain both when they represent meaningfully different operating points.

---

## 19. Regression Requirements

Run the existing regression suite.

Add tests covering:

- Group-disjoint split construction.
- Accumulator projection equivalence.
- Hash-bucket merging equivalence.
- Scene-level accumulator composition.
- Fixed-seed cross-validation.
- Perceptual metric input conversion.
- Metric identity behavior.
- FSR 1 reference compatibility.
- RCAS parameter mapping.
- Gradient-aware objective correctness.
- Cross-polyphase coupling.
- Cross-bucket coupling.
- Weighted least-squares correctness.
- DC preservation.
- Coefficient export.
- Runtime compatibility.
- Temporal synthetic sequence generation.
- Randomized A/B comparison.
- Hidden method labels.
- Human result serialization.
- Publication safety.

Verify CPU/GPU numerical agreement for newly retained model packages using the existing tolerance policy.

Do not weaken existing numerical requirements to accommodate a new perceptual objective.

Do not require perceptual-oriented filters to match the numerical outputs of the original MSE-trained filters.

They must match their own mathematically defined CPU reference.

---

## 20. Storage and Reproducibility

Preserve the existing 100 GB managed workspace ceiling.

Do not duplicate the existing image datasets.

Generate LR images and reconstruction outputs on demand.

Store numerical metric results for the full evaluation population.

Retain only a bounded, deterministic subset of reconstructed images and error maps for local inspection.

Store compact sufficient statistics rather than extracted training patches.

Record:

- Dataset fingerprint.
- Group assignments.
- Training configuration.
- Objective definition.
- Objective weights.
- Model fingerprints.
- Metric implementation versions.
- FSR 1 source revision.
- Software environment.
- Benchmark hardware.
- Random seeds.

Ensure that another developer can reproduce the experiments using the documented local dataset preparation workflow.

Do not redistribute third-party images.

---

## 21. Implementation Structure

Adapt the following suggested structure to the existing repository.

```
tools/
    evaluation/
        perceptual/
            flip.py
            lpips.py
            dists.py
            metrics.py
        baselines/
            fsr1.py
            sharpening.py
        temporal/
            sequences.py
            metrics.py
        filter_analysis/
            frequency_response.py
            impulse_response.py
        human_preference/
            viewer.py
            randomization.py
            analysis.py

    training/
        grouped_accumulation.py
        weighted_least_squares.py
        gradient_objective.py
        multiscale_objective.py

configs/
    phase10_5/
        evaluation.yaml
        grouped_splits.yaml
        perceptual_training.yaml
        fsr1_baselines.yaml
        human_preference.yaml
```

Reuse existing implementations where practical.

Do not introduce duplicate training and evaluation frameworks.

Prefer optional evaluation dependency groups for deep-feature perceptual metrics.

Keep runtime build dependencies unchanged unless a demonstrated requirement exists.

---

## 22. Execution Order

### Step A — Establish the evaluation protocol

- Audit dataset isolation.
- Freeze grouped evaluation populations.
- Define metric configurations.
- Define practical acceptance margins.
- Record the final evaluation protocol.

### Step B — Implement perceptual evaluation

- Integrate FLIP.
- Integrate LPIPS and DISTS.
- Validate metric input handling.
- Integrate FSR 1.
- Establish interpolation and sharpening baselines.

### Step C — Evaluate existing models

- Evaluate all existing R1 and D1 models.
- Compare D0 and D1 using matched HR content.
- Identify perception–distortion trade-offs.
- Analyze representative metric disagreements.

### Step D — Establish native-rendering generalization

- Implement shared accumulation where valid.
- Train the complete native-rendering model family.
- Execute grouped evaluation.
- Compare within-scene and unseen-scene results.

### Step E — Analyze reconstruction behavior

- Inspect filter coefficients.
- Measure frequency response.
- Analyze ringing and phase behavior.
- Establish temporal diagnostics.

### Step F — Optimize offline training objectives

- Begin with J9-D1.
- Evaluate the bounded quadratic and weighted objective experiments.
- Extend promising configurations to adaptive models.
- Select candidates using validation data only.

### Step G — Reassess suppression

- Compare P0 and P4_range.
- Evaluate whether offline training provides a preferable alternative.
- Retain suppression only when justified.

### Step H — Execute perceptual and temporal comparison

- Prepare the local human preference viewer.
- Execute available human evaluations.
- Evaluate real and synthetic temporal sequences.
- Document disagreements between metrics and subjective results.

### Step I — Benchmark retained candidates

- Verify numerical correctness.
- Measure GPU execution costs.
- Compare complete RAISR and FSR 1 paths.
- Generate quality–performance frontiers.

### Step J — Freeze and report

- Freeze selected experimental configurations.
- Execute final evaluation according to the declared protocol.
- Generate the Phase 10.5 report.
- Recommend candidates for runtime finalization.

Do not stop after implementing evaluation scripts.

Execute actual experiments and generate measured results.

Do not perform extensive alternative training before establishing the perceptual baseline.

---

## 23. Required Deliverables

Generate the following logical output structure:

```
outputs/phase10_5/
    dataset/
    accumulators/
    models/
    perceptual/
        d0/
        d1/
        grouped/
    fsr1/
    filter_analysis/
    objective_search/
    artifact_analysis/
    temporal/
    human_preference/
    hardware/
    pareto/
    regression/
    final/
```

### 23.1 Numerical artifacts

Include:

```
per_image_metrics.parquet
per_group_metrics.parquet
metric_disagreements.csv
paired_comparisons.csv
fsr1_comparison.csv
frequency_response_summary.json
training_objective_results.csv
temporal_metrics.csv
gpu_benchmarks.csv
perceptual_pareto.json
candidate_profiles.json
completion_gate.json
```

### 23.2 Documentation

Produce:

```
docs/phase10_5_report.md
docs/phase10_5_perceptual_report.md
docs/phase10_5_generalization_report.md
docs/phase10_5_fsr1_comparison.md
docs/phase10_5_training_objectives.md
docs/phase10_5_filter_analysis.md
docs/phase10_5_temporal_report.md
docs/phase10_5_human_evaluation.md
docs/phase10_6_recommendation.md
```

### 23.3 Local visual artifacts

Generate local visual comparisons containing:

- HR reference.
- LR input.
- Bilinear.
- Bicubic.
- FSR 1.
- Existing RAISR filters.
- Newly trained RAISR filters.
- Perceptual error maps.
- Selected ROIs.
- Temporal comparison sequences.

Do not include third-party images in public repository artifacts unless publication is explicitly permitted.

---

## 24. External Blocker Policy

The local datasets have already been prepared.

Do not request the user to download the datasets again without demonstrating a specific requirement.

The following are internal engineering tasks:

- Integrating perceptual metrics.
- Integrating FSR 1.
- Implementing grouped dataset evaluation.
- Implementing shared accumulation.
- Training additional filters.
- Executing metric evaluation.
- Analyzing coefficients.
- Generating synthetic sequences.
- Implementing the local preference viewer.
- Executing GPU benchmarks.

Genuine external limitations may include:

- Unavailable independent human observers.
- Insufficient independent GameIR scenes.
- Missing source sequence metadata.
- Unavailable external model weights required by a metric.
- Unavailable secondary GPU hardware.
- Insufficient physical storage.

Complete all independent work before requesting user intervention.

If human preference measurements cannot be collected, provide the working viewer and evaluation protocol.

Do not fabricate responses or mark human preference evaluation as completed.

If a metric implementation cannot be executed, document the exact failure and preserve all independently valid metric results.

---

## 25. Completion Gate

Generate a machine-readable completion report based on actual experimental evidence.

Report:

```
GROUP_METADATA_AUDITED
FRAME_DISJOINT_BASELINE_PRESERVED
GROUP_DISJOINT_EVALUATION_IMPLEMENTED
INDEPENDENT_TEST_LIMITATIONS_DOCUMENTED

SHARED_ACCUMULATOR_IMPLEMENTED
SHARED_ACCUMULATOR_EQUIVALENCE_VALIDATED

J0_D1_TRAINED
J3_D1_TRAINED
J7_D1_TRAINED
J9_D1_TRAINED
J10_D1_TRAINED

FLIP_IMPLEMENTED
LPIPS_IMPLEMENTED
DISTS_IMPLEMENTED
PERCEPTUAL_METRIC_INPUTS_VALIDATED

FSR1_EASU_VALIDATED
FSR1_RCAS_VALIDATED
FSR1_SHARPNESS_SWEEP_COMPLETE
SIMPLE_SHARPENING_BASELINES_EVALUATED

D0_PERCEPTUAL_EVALUATION_COMPLETE
D1_PERCEPTUAL_EVALUATION_COMPLETE
GROUPED_GENERALIZATION_EVALUATION_COMPLETE
MATCHED_CONTENT_DEGRADATION_COMPARISON_COMPLETE
METRIC_DISAGREEMENT_ANALYSIS_COMPLETE

FILTER_RESPONSE_ANALYSIS_COMPLETE
GRADIENT_OBJECTIVE_EVALUATED
MULTISCALE_OBJECTIVE_EVALUATED
WEIGHTED_LEAST_SQUARES_EVALUATED
COEFFICIENT_STRENGTH_CONTROL_EVALUATED

PERCEPTUAL_TRAINING_DECISION_COMPLETE
ARTIFACT_SUPPRESSION_DECISION_COMPLETE

HUMAN_PREFERENCE_VIEWER_IMPLEMENTED
HUMAN_PREFERENCE_DATA_COLLECTION_STATUS
HUMAN_PREFERENCE_ANALYSIS_STATUS

SYNTHETIC_TEMPORAL_EVALUATION_COMPLETE
NATIVE_TEMPORAL_EVALUATION_STATUS

RETAINED_MODELS_GPU_NUMERICALLY_VALIDATED
FSR1_GPU_BENCHMARK_COMPLETE
RAISR_GPU_BENCHMARK_COMPLETE
PERCEPTUAL_PARETO_COMPLETE

FROZEN_MODELS_PRESERVED
STORAGE_BUDGET_RESPECTED
NO_IMAGE_REDISTRIBUTION_POLICY_ENFORCED
REGRESSION_SUITE_COMPLETE

RUNTIME_FINALIZATION_CANDIDATES_READY
PERCEPTUAL_SUPERIORITY_STATUS
PHASE10_5_COMPLETE
```

Use explicit statuses:

```
YES
NO
PARTIAL
FAILED
BLOCKED
INCONCLUSIVE
NOT_REQUIRED
DEFERRED
```

Do not mark an experiment successful solely because its implementation exists.

### 25.1 Mandatory completion conditions

Phase 10.5 requires:

1. A documented group-aware evaluation protocol.
2. Actual perceptual evaluation of existing RAISR models.
3. Actual FSR 1 image-quality comparison.
4. Evaluation of the complete native-rendering model family.
5. Analysis of numerical and perceptual metric disagreements.
6. Verified filter-response analysis.
7. A bounded investigation of alternative offline training objectives.
8. A documented artifact suppression decision.
9. Synthetic temporal evaluation.
10. A working local human preference viewer.
11. Targeted GPU correctness and performance comparison on available supported hardware.
12. A documented quality–performance candidate frontier.
13. Preservation of frozen model packages.
14. Preservation of the storage and publication policies.
15. A complete report of remaining limitations.

Human participant availability, independent external test content, and secondary GPU availability must be reported separately.

Their absence must not be concealed, but does not prevent completion of independent engineering work.

### 25.2 Scientific outcome

Phase 10.5 does not require RAISR to outperform FSR 1.

It does not require a perceptual-oriented training objective to outperform MSE training.

A negative or inconclusive result is acceptable when the experimental protocol is valid and the limitations are reported.

Do not manipulate metrics, samples, or acceptance rules to manufacture a favorable conclusion.

Production approval remains a separate decision.

---

## 26. Final Engineering Principles

Do not optimize solely for PSNR.

Do not dismiss PSNR merely because it disagrees with visual preference.

Do not confuse sharpness with accurate detail reconstruction.

Do not confuse perceptual similarity with subjective preference.

Do not confuse frame-disjoint evaluation with scene-independent generalization.

Do not compare against an incorrectly configured FSR 1 baseline.

Do not introduce additional runtime computation when offline filter optimization can achieve comparable results.

Do not claim improved temporal stability from static-image measurements alone.

Do not select the most complex model merely because it achieves the highest numerical score.

Do not select the smallest model merely because it has the fewest coefficients.

The desired outcome is a lightweight spatial reconstruction method that provides convincing image quality under real gameplay conditions, with a clearly measured quality–performance trade-off.

The final RAISR candidate should be selected according to perceptual quality, artifact behavior, temporal stability, numerical fidelity, and actual GPU execution cost.

PSNR remains an important measurement, but it is not the definition of image quality.
