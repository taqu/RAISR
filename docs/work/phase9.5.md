# Phase 9.5 — Reproducible Training and Evaluation Environment

## 1. Objective

Implement a reproducible Python-based environment preparation pipeline that enables third parties to reproduce the RAISR filter-training and image-quality evaluation procedures.

The project shall provide the tools, configurations, manifests, and documentation necessary to reconstruct the experimental environment locally.

The project shall not distribute the original upstream images or a repackaged image dataset.

Users shall obtain the required images directly from their official upstream sources using the provided dataset preparation scripts.

The environment shall use selected samples from:

- GameIR
- Open Images Dataset
- PD12M

The maximum managed storage footprint for the reconstructed environment shall be **100 GB (100,000,000,000 bytes)**.

The primary objectives are:

- Reproducible dataset selection.
- Reproducible filter training.
- Reproducible image-quality evaluation.
- Selective acquisition of upstream images.
- Storage-efficient local dataset preparation.
- Compatibility with the existing RAISR implementation.

Phase 9.5 is an infrastructure and reproducibility phase, not a new model optimization or image restoration research phase.

---

## 2. Distribution Policy

### 2.1 Public repository contents

The RAISR repository may contain:

- C++ runtime source code.
- HLSL shaders.
- Python dataset preparation scripts.
- Python training scripts.
- Evaluation scripts.
- Dataset preparation configurations.
- Training configurations.
- Random seeds.
- Upstream dataset identifiers.
- Selected source image identifiers, subject to applicable metadata terms.
- Dataset manifests containing permitted metadata.
- Image integrity hashes.
- Dataset statistics.
- Training and evaluation results that do not contain third-party image content.
- Trained reconstruction filter coefficients, subject to applicable upstream terms.
- Documentation.

### 2.2 Excluded repository contents

Do not include or redistribute:

- Original upstream image files.
- Downloaded dataset archives.
- Extracted upstream images.
- Generated LR images.
- Generated HR/LR image pairs.
- Image crops.
- Extracted training patches.
- Decoded image tensors.
- Dataset caches.
- Temporary download files.
- Third-party images embedded in evaluation artifacts without appropriate permission.

The preparation scripts shall generate or acquire these assets locally on the user's machine.

### 2.3 Local-only assets

All downloaded images and derived image assets must be stored in a configurable local directory outside the tracked source tree, or in explicitly ignored local directories.

Add appropriate `.gitignore` rules.

Review release packaging and CI artifact configuration to prevent accidental inclusion of downloaded or derived image assets.

Do not implement functionality that uploads or republishes upstream images.

### 2.4 Meaning of reproducibility

Reproducibility means that a third party can:

1. Obtain the project source code.
2. Install the documented dependencies.
3. Reconstruct the selected local dataset.
4. Execute the documented filter-training procedure.
5. Export compatible RAISR filter coefficients.
6. Execute the documented evaluation procedure.
7. Compare the results against the project's reported results.

It does not require the project to host or distribute the image assets.

---

## 3. Scope and Non-Goals

### 3.1 In scope

- Selective upstream image acquisition.
- Deterministic random sampling.
- Source revision tracking.
- Available license and provenance metadata preservation.
- Local image validation.
- Duplicate detection.
- Training, validation, and test split isolation.
- Storage budget enforcement.
- Reproducible LR/HR generation.
- Existing training pipeline integration.
- Existing evaluation pipeline integration.
- Local dataset reconstruction from a frozen manifest.
- Automated testing.
- Reproduction documentation.

### 3.2 Out of scope

- Publishing a new public image dataset.
- Hosting a dataset download service.
- Redistributing original or processed upstream images.
- Creating a general-purpose dataset management framework.
- Performing an exhaustive legal investigation of every individual image.
- Training neural networks.
- Searching for new RAISR architectures.
- Changing the existing least-squares training algorithm.
- Repeating Phase 5 model optimization.
- Repeating Phase 6–9 GPU optimization experiments.
- Selecting a new production model.
- Replacing existing frozen filters.

Do not expand Phase 9.5 beyond the infrastructure required to reproduce training and evaluation.

---

## 4. Upstream Dataset Sources

Implement independent Python source adapters for the following datasets.

### 4.1 GameIR

Official source:

https://huggingface.co/datasets/LLLebin/GameIR

Purpose:

- Rendering-oriented image content.
- Game-like geometry and surface details.
- Evaluation using native rendered LR/HR pairs.

Requirements:

- Inspect the actual upstream repository structure and dataset card.
- Use GameIR-SR.
- Exclude GameIR-NVS unless explicitly required by a future experiment.
- Prefer the Mini Dataset for initial development and smoke testing.
- Selectively acquire samples or required shards.
- Preserve original source sample identifiers.
- Preserve available town, scene, sequence, frame, and split identifiers.
- Retain RGB images required for training and evaluation.
- Avoid retaining unnecessary GBuffer, depth, camera, or motion-related assets.
- Preserve native LR/HR pairs where required for evaluation.
- Respect original upstream train/test restrictions.

Do not persist entire upstream archives when only a subset of their contents is required.

When shard-level downloads are unavoidable, process shards incrementally and remove temporary archives after successful extraction.

Do not assume that individual files can be downloaded independently without verifying the actual upstream layout.

### 4.2 Open Images Dataset

Official source:

https://storage.googleapis.com/openimages/web/download_v7.html

Purpose:

- General photographic images.
- Natural textures.
- Fine structures.
- Edges and gradients.
- Diverse real-world image content.

Requirements:

- Use Open Images V7.
- Acquire the metadata necessary for image selection.
- Select image identifiers before downloading image payloads.
- Use documented upstream image download mechanisms.
- Preserve official source split information.
- Preserve available license and attribution metadata.
- Preserve original image identifiers and source references.
- Download only selected images.

Do not download complete image archives, detection annotations, segmentation masks, or unrelated metadata collections.

### 4.3 PD12M

Official source:

https://huggingface.co/datasets/Spawning/PD12M

Purpose:

- Additional photographic and visual content.
- Diverse image characteristics.
- Public-domain and CC0-oriented training sources.

Requirements:

- Inspect the actual upstream metadata schema.
- Resolve and record the upstream dataset revision.
- Process metadata incrementally.
- Read only the metadata columns required for sampling and provenance.
- Select image records before downloading image payloads.
- Use documented upstream image storage endpoints.
- Preserve available source identifiers, dimensions, license metadata, and integrity information.
- Prefer records identified as public domain or CC0 under the upstream metadata.

Do not download the complete image collection.

Do not retain unnecessary full metadata caches.

---

## 5. Third-Party Data and License Policy

### 5.1 General principles

The repository's software license applies to the project's own software.

It does not grant additional rights to third-party datasets or images.

Users remain subject to the applicable upstream licenses, terms of use, and local laws.

The absence of image redistribution does not automatically remove restrictions on downloading, training, or distributing derived results.

### 5.2 Source-level review

Before enabling an upstream source:

- Inspect its published dataset card.
- Inspect its published license.
- Inspect relevant download and usage instructions.
- Identify explicit restrictions on the intended training and evaluation use.
- Identify explicit restrictions on derived artifacts or trained models, if any.
- Record the source documentation and license references.

Do not enable a source by default if its published terms clearly prohibit the intended use.

Do not bypass upstream access restrictions.

### 5.3 Image-level metadata

Preserve available licensing and provenance information supplied by upstream sources.

Where available, retain:

- Source image identifier.
- Original image URL.
- License identifier.
- License URL.
- Author or attribution information.
- Source collection.
- Upstream metadata revision.

Do not fabricate missing metadata.

Distinguish:

- Upstream-declared license information.
- Independently verified information.
- Missing information.
- Conflicting information.

Individual manual copyright investigations are not required for every image.

Records with explicit incompatible restrictions must be excluded from the default construction configuration.

Records with missing or ambiguous rights information must be handled according to a documented configurable policy.

Do not silently treat unknown rights as verified permission.

### 5.4 Default source policy

Prefer sources and records whose published conditions are compatible with the intended local filter-training and evaluation activities.

Do not automatically introduce academically restricted datasets, including DIV2K, into the standard configuration.

If a source requires a project-level licensing decision, disable the affected source by default until that decision is made.

Complete the remaining source adapters independently.

### 5.5 Derived filter coefficients

The training procedure shall export generic numerical reconstruction filter coefficients and associated runtime metadata.

Exported model packages must not contain:

- Original image data.
- Extracted image patches.
- Reversible image encodings.
- Cached image tensors.
- Embedded third-party sample images.

Do not claim that all trained artifacts are unrestricted solely because source images are not redistributed.

Review and document any explicit upstream restrictions relevant to the distribution of trained filter coefficients.

### 5.6 Documentation

Create:

```text
docs/training_data.md
```

Document:

- Official upstream sources.
- Published license information.
- Local download behavior.
- The absence of image redistribution.
- User responsibilities.
- Available attribution information.
- Known source-specific limitations.

A legal disclaimer is not a substitute for complying with applicable source terms.

---

## 6. Storage Budget

### 6.1 Hard upper limit

The maximum managed storage footprint is:

```text
100,000,000,000 bytes
```

Use decimal GB consistently.

The limit applies to the managed reproducibility workspace, including:

- Locally downloaded source images.
- Retained native LR/HR pairs.
- Dataset metadata.
- Dataset manifests.
- Download caches.
- Temporary archives.
- Partial downloads.
- Generated evaluation assets.
- Training accumulators.
- Training checkpoints.
- Exported filter packages.
- Intermediate files managed by the pipeline.

Existing operating system files and unrelated development tools are outside this managed workspace.

Any external caches used by the dataset preparation or training scripts must be redirected into managed storage, disabled, or explicitly accounted for.

### 6.2 Suggested storage allocation

| Category | Initial target |
|---|---:|
| Training images | 60 GB |
| Validation and test images | 15 GB |
| Metadata and manifests | 5 GB |
| Temporary downloads and processing | 10 GB |
| Training workspace and outputs | 10 GB |
| Total | 100 GB |

These allocations are configurable engineering targets.

The global storage ceiling takes precedence.

Do not consume the reserved training workspace merely to increase the number of downloaded images.

### 6.3 Budget enforcement

Implement a shared storage budget manager.

Before starting a download, extraction, conversion, or training operation:

- Check current managed storage usage.
- Check available filesystem capacity.
- Estimate or reserve the maximum required additional storage.
- Verify that the operation can complete within the budget.

Concurrent workers must share the same accounting mechanism.

Unknown-length downloads must be bounded.

Archive extraction must account for both compressed and extracted data.

Abort or defer operations before exceeding the configured ceiling.

Use conservative accounting for metadata databases, temporary output files, and filesystem allocation overhead.

Record the peak observed managed storage usage.

### 6.4 Budget-limited construction

The image count is a target, not a requirement that overrides the storage limit.

If the budget is exhausted:

- Stop scheduling additional downloads.
- Preserve validated samples.
- Remove abandoned temporary files.
- Save resumable construction state.
- Report the achieved image count.
- Report unmet source quotas.
- Report current and peak storage usage.

Do not silently reduce image quality or modify dataset eligibility requirements to fit more images into the workspace.

---

## 7. Dataset Size and Sampling

### 7.1 Initial dataset target

Use 10,000 unique source samples as the initial standard target.

| Source | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| GameIR | 3,200 | 400 | 400 | 4,000 |
| Open Images | 2,400 | 300 | 300 | 3,000 |
| PD12M | 2,400 | 300 | 300 | 3,000 |
| Total | 8,000 | 1,000 | 1,000 | 10,000 |

Default source proportions:

```text
GameIR       40%
Open Images  30%
PD12M        30%
```

Default split proportions:

```text
Training    80%
Validation  10%
Test        10%
```

These values must remain configurable.

Official upstream split restrictions, group isolation, sample availability, applicable source restrictions, and the storage budget take precedence over exact quotas.

A GameIR native LR/HR pair counts as one source sample.

Multiple crops or derived versions of one source image do not count as independent source samples.

### 7.2 Presets

Provide three construction presets:

| Preset | Target | Purpose |
|---|---:|---|
| smoke | 30 samples | Source adapter and pipeline verification |
| pilot | 1,000 samples | End-to-end environment validation |
| standard | 10,000 samples | Reproducible training and evaluation environment |

Allow custom target counts.

Do not implement an unrestricted dataset acquisition mode.

Every construction operation must have an explicit storage ceiling.

### 7.3 Deterministic sampling

Use deterministic random sampling.

Default seed:

```text
42
```

The sampling procedure must produce the same selected identifiers for identical:

- Upstream source revisions.
- Candidate populations.
- Eligibility conditions.
- Sampling configuration.
- Sampling algorithm version.
- Random seed.

Use stable identifier ordering or deterministic hash-based ranking.

Do not use Python's process-randomized built-in hash function for persistent ordering.

Do not allow worker completion order to determine the final sample population.

When acquisition failures require replacements, use deterministic replacement ordering and record the actual committed sample population.

### 7.4 Sampling complexity

Uniform random sampling is the default.

Feature-stratified sampling may be provided as an optional extension, but it is not required for Phase 9.5 completion.

Do not introduce a neural-network dependency for image classification.

Do not perform a large-scale upstream image analysis solely to construct the initial dataset.

### 7.5 GameIR sequence sampling

GameIR requires sequence-aware selection.

Distribute samples across available scenes, towns, and sequences where practical.

Avoid selecting large numbers of consecutive frames from the same sequence.

Use configurable temporal spacing or per-sequence sample limits.

Keep the sampling policy deterministic.

Respect official test scenes.

---

## 8. Image Acquisition

### 8.1 Selective downloads

Implement selective and bounded image acquisition.

Prefer metadata-first selection.

The pipeline shall not download the full upstream datasets before selecting samples.

Use official or documented acquisition endpoints.

Respect upstream access policies and rate limits.

### 8.2 Download behavior

Support configurable:

- Worker count.
- Per-host concurrency.
- Connection timeout.
- Read timeout.
- Retry count.
- Retry backoff.
- Maximum individual download size.
- Maximum temporary archive size.

Handle interrupted downloads and temporary upstream failures.

Do not bypass authentication requirements or access restrictions.

### 8.3 Atomic commits

Write incomplete downloads to temporary files.

For example:

```text
sample.jpg.part
```

Before committing a downloaded image:

1. Verify transfer completion.
2. Verify the expected size where available.
3. Verify upstream integrity information where available.
4. Decode the image successfully.
5. Validate dimensions.
6. Calculate a local SHA-256 hash.
7. Verify the storage budget.
8. Atomically commit the file.
9. Update persistent construction state.

Incomplete files must not appear as valid dataset entries.

### 8.4 Resume support

The preparation process must be resumable.

Persist:

- Selected source identifiers.
- Successfully acquired samples.
- Pending samples.
- Failed downloads.
- Rejected samples.
- Committed file hashes.
- Storage usage.
- Split assignments.

Do not download an already validated local file again.

If a source file changes, detect the integrity mismatch.

### 8.5 Local import

Support importing previously downloaded source files or archives.

This enables the two development workstations to reuse locally available data.

Imported samples must pass the same integrity, provenance, and validation checks as directly acquired samples.

Local import is a convenience for users who already have legitimate access to the upstream data.

The project shall not provide a redistributed image archive.

---

## 9. Image Validation and Representation

### 9.1 Resolution

Use a configurable minimum short-edge resolution.

Initial default:

```text
720 pixels
```

Prefer retaining original image dimensions.

Do not resize all images to a fixed small resolution.

Do not upscale low-resolution images to satisfy the eligibility requirement.

Deterministic crops may be generated during training.

### 9.2 Supported image formats

Support common source image formats compatible with the existing project dependencies, including:

- JPEG.
- PNG.
- WebP.
- TIFF, where practical.

Reject unsupported or corrupted images.

Exclude animated content by default.

Protect against malformed images, decompression bombs, and unsafe archive extraction paths.

### 9.3 Canonical image representation

Prefer storing the original compressed image file when it can be decoded reproducibly.

Avoid retaining multiple physical representations of the same image.

In particular, do not persist:

- Unnecessary normalized image copies.
- Full-resolution FP32 arrays.
- Every generated LR image.
- Every training crop.
- Every augmented sample.
- Extracted training patches.

Generate derived representations on demand.

### 9.4 Color and normalization

Inspect the existing Phase 1–5 training pipeline.

Preserve its established:

- RGB channel ordering.
- Luminance conversion.
- Color representation.
- Transfer function.
- Input normalization.
- Alpha handling.
- Boundary behavior.
- Numerical precision.

Apply EXIF orientation and ICC handling only according to an explicit documented policy.

Do not silently switch the training domain from encoded RGB to linear-light RGB or vice versa.

Do not introduce automatic sharpening, denoising, exposure correction, or tone mapping.

### 9.5 Rejection reporting

Record rejected images and reasons.

Do not reject low-contrast or smooth images merely because they contain fewer useful edge samples.

Such content is relevant to DC behavior, smooth gradients, and reconstruction stability.

---

## 10. Duplicate Detection and Split Isolation

### 10.1 Exact duplicates

Detect exact duplicates using:

- File SHA-256.
- Decoded pixel hashes.

Detect duplicates within a source and across different sources.

Preserve the source provenance of retained samples.

### 10.2 Near duplicates

Use lightweight perceptual hashing or another inexpensive similarity mechanism where practical.

Apply near-duplicate detection to the selected candidate population.

Do not perform unrestricted comparisons across millions of upstream images.

Record the algorithm and thresholds.

Avoid treating every visually similar image as a confirmed duplicate.

### 10.3 Split isolation

Prevent the following from crossing training, validation, and test splits:

- Exact duplicate images.
- Confirmed near-duplicate groups.
- Frames from the same GameIR sequence or related scene group.
- Crops of the same source image.
- Generated degradation variants of the same source image.
- Native and generated LR/HR pairs derived from the same HR source.

Respect official upstream splits.

Do not move official test images into the training split to satisfy a sample quota.

### 10.4 Frozen model training overlap

Where the original Phase 5 training images or manifests are available, check for overlap with the new evaluation population.

Record one of:

```text
confirmed_overlap
no_detected_overlap
unknown
```

Do not claim that the new test population is independent of the frozen models when their original training data cannot be inspected.

For newly trained models, enforce strict isolation using the new dataset manifest.

---

## 11. LR/HR Generation

### 11.1 Primary training degradation

Recover and document the actual degradation process used by the existing RAISR filter-training pipeline.

Inspect:

- Downsampling algorithm.
- Anti-aliasing behavior.
- Pixel-center convention.
- Coordinate convention.
- Boundary handling.
- Crop alignment.
- Input normalization.
- Color representation.
- Numerical precision.

Reuse the existing implementation.

Do not substitute a different downsampling algorithm merely because another image-processing library is easier to use.

### 11.2 Scale

The initial supported scale is:

```text
2× upsampling
```

Preserve the existing polyphase alignment conventions.

When HR dimensions are not compatible with the required scale, use deterministic cropping and record the crop coordinates.

Do not distort image aspect ratios.

### 11.3 Dataset tracks

Provide the following logical tracks.

**D0 — Matched training degradation**

- Use HR images from all enabled sources.
- Generate LR images using the original RAISR training degradation.
- Use this track for the primary reproducible filter-training procedure.

**D1 — Native GameIR pairs**

- Use the original GameIR LR/HR image pairs.
- Preserve sample correspondence.
- Verify dimensions, scale, spatial alignment, and source identifiers.
- Use this track for rendering-oriented evaluation.

Do not silently combine native rendering pairs with synthetic downsampling pairs.

Native GameIR training may be provided as a separately configured experiment if the existing training infrastructure supports it.

**D2 — Alternative degradation**

Optional robustness evaluation using explicitly configured alternative degradation methods.

D2 is not a mandatory Phase 9.5 deliverable.

### 11.4 Lazy generation

Generate training LR images and patches on demand.

Avoid materializing the complete training patch population.

Store generated evaluation pairs only when required by the existing evaluation infrastructure and permitted by the storage budget.

Derived assets must inherit the source image's split and provenance.

---

## 12. Existing Filter-Training Integration

### 12.1 Repository audit

Before modifying the training pipeline, inspect the existing implementation.

Identify:

- Training entry points.
- Training configurations.
- Image loaders.
- Degradation implementation.
- Patch extraction.
- Polyphase indexing.
- Hash classification.
- Effective thresholds.
- Coefficient accumulation.
- Least-squares solver.
- Regularization.
- Model export format.

Document the actual training procedure.

Do not implement a second incompatible training system.

### 12.2 Manifest-backed image loader

Implement or adapt a dataset loader that consumes the generated manifest.

The loader must support:

- Training split selection.
- Validation split selection.
- Test split selection.
- Source filtering.
- Deterministic image ordering.
- Deterministic cropping.
- On-demand LR generation.
- Bounded-memory decoding.
- Existing training configuration semantics.

The loader must not load the entire dataset into host memory.

### 12.3 Training statistics

Reuse the existing coefficient accumulation and solver implementation.

Where compatible with the existing mathematics, use incremental sufficient statistics:

```text
Q = sum(x * transpose(x))
V = sum(x * y)
```

Accumulate statistics using bounded batches.

Do not persist all extracted training patches or a complete global design matrix.

Do not replace the existing validated solver without a demonstrated requirement.

### 12.4 Supported model configurations

The preparation environment must support the existing frozen model families:

| Model | Kernel | Hash configuration | Active taps |
|---|---|---|---:|
| J0 | S25 dense | 8×3×2 | 25 |
| J3 | D13 sparse | 8×3×2 | 13 |
| J7 | D13 sparse | 8×1×1 | 13 |
| J9 | D13 sparse | 1×1×1 | 13 |
| J10 | S9 dense | 1×1×1 | 9 |

Preserve existing model definitions.

Do not change the kernel geometry, hash configuration, or polyphase convention.

### 12.5 Thresholds

Use the existing effective thresholds for the initial reproduction configuration.

If the original training procedure includes threshold estimation, expose it as a separate documented option.

Threshold estimation and coefficient fitting must use training data only.

Do not use validation or held-out test images to derive thresholds.

### 12.6 Frozen model preservation

The existing Phase 5 model packages must remain unchanged.

Newly trained models shall use separate output directories and identifiers.

A model trained on a newly constructed dataset is a reproduction of the training procedure, not necessarily an exact reproduction of the original coefficients.

Do not overwrite or automatically replace the existing runtime defaults.

---

## 13. Training Reproducibility Verification

### 13.1 Required training smoke tests

Execute real filter-training runs using the constructed local dataset.

Include at least:

- J0, representing an adaptive model.
- J9, representing a non-adaptive model.

Use a bounded deterministic subset for the initial tests.

Verify:

- Image loading.
- LR generation.
- Patch extraction.
- Polyphase indexing.
- Hash classification.
- Coefficient accumulation.
- Least-squares solving.
- Model export.
- Runtime metadata compatibility.
- CPU reconstruction.

Where the existing GPU validation infrastructure is available, validate the newly exported models using the corresponding runtime shaders.

### 13.2 Repeatability

Repeat representative training runs using identical:

- Dataset manifest.
- Sample ordering.
- Training configuration.
- Random seeds.
- Software dependencies.

Record whether the resulting coefficients are:

- Bit-identical.
- Numerically equivalent within a documented tolerance.
- Different due to identifiable numerical or implementation factors.

Record relevant NumPy, BLAS, solver, threading, and floating-point environment information.

Do not claim exact coefficient reproducibility without evidence.

### 13.3 Dataset coverage

Report basic training coverage, including:

- Number of training images processed.
- Number of extracted samples.
- Samples per source.
- Samples per polyphase.
- Samples per hash bucket.
- Empty or underrepresented buckets.
- Solver failures or fallbacks.
- Coefficient statistics.

This is sufficient for Phase 9.5.

A large-scale dataset-size convergence study, model search, and production coefficient selection are deferred to Phase 10 or a later explicitly defined experiment.

### 13.4 Full training execution

Provide a verified command or configuration for executing the full existing filter-training procedure against the standard dataset.

Executing a complete new model search is not required for Phase 9.5.

The representative training smoke tests must exercise the actual training and export implementation, not a substitute mock solver.

---

## 14. Evaluation Integration

Connect the reconstructed local dataset to the existing evaluation infrastructure.

Support evaluation of:

- Bilinear interpolation.
- Bicubic interpolation.
- Frozen J0.
- Frozen J3.
- Frozen J7.
- Frozen J9.
- Frozen J10.

Preserve the existing evaluation metrics where applicable:

- PSNR.
- SSIM.
- MAE.
- RMSE.
- Artifact-specific metrics.
- Ground-truth-relative gradient measurements.

Support the existing Phase 9 suppression configurations when compatible.

Verify that evaluation can run on:

- The matched-degradation test population.
- Native GameIR LR/HR pairs.

Keep the results of these evaluation tracks separate.

Do not conduct a new exhaustive model-selection experiment during Phase 9.5.

The required result is a working evaluation environment and a successful representative evaluation run.

The final natural-image and rendering-image model comparisons belong to Phase 10.

---

## 15. Dataset Manifest and Reproduction

### 15.1 Portable manifest

Generate a portable manifest containing the exact committed source sample population.

Use Parquet or another suitable portable structured format consistent with the existing project dependencies.

A mutable SQLite database may be used for construction state, but the frozen manifest must not depend on it.

### 15.2 Required sample metadata

Include at least:

```text
sample_id
source
source_revision
source_sample_id
source_split
source_locator
local_relative_path
file_size_bytes
file_sha256
decoded_pixel_hash
width
height
image_format
license_id
license_url
author
attribution
license_metadata_status
group_id
scene_id
sequence_id
frame_id
split
normalization_id
degradation_tracks
training_overlap_status
validation_status
```

Use nullable fields for metadata that is not available.

Source locators must contain enough information to retrieve the selected sample again, including shard and member identifiers where necessary.

For native GameIR pairs, record independent file references and integrity hashes for LR and HR assets.

Do not embed image payloads in manifests.

### 15.3 Dataset-level information

Generate `dataset_info.json` containing:

- Dataset identifier and version.
- Manifest schema version.
- Source revisions.
- Random seed.
- Sampling algorithm version.
- Configuration hash.
- Source target counts.
- Actual source counts.
- Split counts.
- Normalization specification.
- Degradation specification.
- License metadata policy.
- Deduplication policy.
- Dataset fingerprint.
- Current storage usage.
- Peak storage usage.
- Construction status.

### 15.4 Dataset identity

Calculate a stable dataset fingerprint from canonical sample identifiers, content hashes, split assignments, and relevant configuration.

Exclude workstation-specific absolute paths and incidental timestamps from the stable identity calculation.

Two workstations that reconstruct the same sample population must obtain the same dataset fingerprint.

### 15.5 Restore behavior

Provide a restore command that uses the frozen manifest.

Restore must:

- Acquire the recorded samples rather than resampling.
- Verify downloaded file integrity.
- Restore the recorded split assignments.
- Reproduce the recorded normalization and degradation configuration.
- Detect missing or changed upstream assets.
- Report unavailable samples explicitly.

Do not silently substitute another image when restoring an exact manifest.

If exact restoration is impossible, the user may create a new dataset revision through an explicit operation.

### 15.6 Manifest publication

A manifest may be published when its metadata content is permitted by the applicable source terms.

Do not include:

- Image bytes.
- Embedded thumbnails.
- Private access credentials.
- Temporary signed URLs.
- Workstation-specific personal paths.

If particular upstream metadata cannot be redistributed, keep that metadata local and document how the preparation script reconstructs the required information from the official source.

---

## 16. Python Implementation

Use Python and uv, following the existing project conventions.

Suggested structure:

```text
tools/
    dataset/
        __init__.py
        __main__.py
        cli.py
        config.py
        budget.py
        state.py
        sampling.py
        downloader.py
        validation.py
        deduplication.py
        splitting.py
        manifest.py
        training_loader.py
        sources/
            __init__.py
            gameir.py
            openimages.py
            pd12m.py

configs/
    dataset/
        smoke.yaml
        pilot.yaml
        standard.yaml

tests/
    unit/
        dataset/
    integration/
        dataset/

docs/
    dataset_preparation.md
    training_data.md
    training_reproduction.md
    phase9_5_report.md
```

Adapt the layout to the actual repository structure.

Prefer extending existing modules over duplicating training and evaluation functionality.

### 16.1 Dependencies

Prefer a small dependency set.

Potential dependencies include:

- NumPy.
- Pillow.
- PyArrow.
- HTTPX or Requests.
- Hugging Face Hub.
- PyYAML.
- Python standard-library SQLite.

Reuse existing project dependencies where practical.

Do not introduce PyTorch or another neural-network runtime solely for dataset preparation.

Pin dependencies through the existing uv lockfile.

---

## 17. Command-Line Interface

Provide a documented Python CLI.

The following interface is proposed and may be adapted to existing repository conventions.

### 17.1 Help

```powershell
uv run python -m tools.dataset --help
```

### 17.2 Plan

```powershell
uv run python -m tools.dataset plan `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR
```

Report:

- Enabled sources.
- Source revisions.
- Target sample counts.
- Estimated download size.
- Estimated retained storage.
- Temporary storage requirements.
- Configured storage ceiling.
- Available filesystem capacity.

The plan operation must not download image payloads.

Any required metadata acquisition must be bounded and accounted for.

### 17.3 Smoke dataset

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/smoke.yaml `
    --root D:\Datasets\RAISR-Smoke
```

### 17.4 Pilot dataset

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/pilot.yaml `
    --root D:\Datasets\RAISR
```

### 17.5 Standard dataset

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --max-storage-gb 100 `
    --resume
```

### 17.6 Source-specific acquisition

```powershell
uv run python -m tools.dataset build `
    --config configs/dataset/standard.yaml `
    --root D:\Datasets\RAISR `
    --sources gameir `
    --resume
```

Support equivalent source selection for Open Images and PD12M.

### 17.7 Status

```powershell
uv run python -m tools.dataset status `
    --root D:\Datasets\RAISR
```

### 17.8 Validation

```powershell
uv run python -m tools.dataset validate `
    --root D:\Datasets\RAISR
```

### 17.9 Freeze

```powershell
uv run python -m tools.dataset freeze `
    --root D:\Datasets\RAISR `
    --version raisr-dataset-v1
```

### 17.10 Restore

```powershell
uv run python -m tools.dataset restore `
    --manifest path\to\manifest.parquet `
    --root D:\Datasets\RAISR
```

### 17.11 Temporary cleanup

```powershell
uv run python -m tools.dataset cleanup `
    --root D:\Datasets\RAISR `
    --temporary-only
```

Provide a dry-run option.

Do not delete committed source images by default.

### 17.12 Training reproduction

Provide verified commands for the existing training entry point using the prepared dataset manifest.

Do not invent new training CLI arguments without implementing and testing them.

Document the actual commands required to train J0, J3, J7, J9, and J10.

### 17.13 Evaluation reproduction

Provide verified commands for evaluating frozen or newly trained models using the prepared dataset.

Document how to select:

- Validation or test split.
- Model configuration.
- Matched-degradation track.
- Native GameIR track.
- Evaluation output directory.

All documented commands must match the actual implemented interface.

---

## 18. Configuration

Provide human-readable configuration files.

Example standard configuration:

```yaml
dataset:
  name: raisr-dataset
  version: v1
  seed: 42
  target_samples: 10000

storage:
  max_bytes: 100000000000
  working_reserve_bytes: 10000000000

sources:
  gameir:
    enabled: true
    repository: LLLebin/GameIR
    ratio: 0.40
    subset: GameIR-SR
    prefer_mini: true
    preserve_official_splits: true

  openimages:
    enabled: true
    version: v7
    ratio: 0.30
    preserve_official_splits: true

  pd12m:
    enabled: true
    repository: Spawning/PD12M
    ratio: 0.30

sampling:
  method: deterministic_random
  group_aware: true

splits:
  training: 0.80
  validation: 0.10
  test: 0.10

images:
  minimum_short_edge: 720
  preserve_original_resolution: true
  allow_animated: false

downloads:
  workers: 4
  per_host_concurrency: 2
  retries: 3

degradation:
  scale: 2
  primary_track: matched_training
  retain_native_gameir_pairs: true
  generate_training_pairs_on_demand: true

training:
  preserve_existing_thresholds: true
  preserve_existing_solver: true
  persist_training_patches: false
```

This example is illustrative.

Inspect actual upstream schemas and the repository's training configuration before finalizing field names.

Validate source ratios, split ratios, storage settings, image constraints, and download settings.

Resolve upstream revisions during preparation and preserve them in the frozen manifest.

---

## 19. Local Workspace Layout

Use a configurable external directory.

Example:

```text
RAISR-Dataset/
    dataset_info.json
    manifest.parquet
    configuration.yaml
    source_revisions.json
    checksums.sha256

    images/
        gameir/
        openimages/
        pd12m/

    native_pairs/
        gameir/

    metadata/
    state/
    temporary/

    training/
        accumulators/
        checkpoints/
        models/
        reports/

    evaluation/

    reports/
        acquisition_report.json
        validation_report.json
        storage_report.json
```

All image-containing directories are local-only assets.

Do not create separate physical copies of images for every split.

Use manifest-based split assignments.

Do not require symbolic links or administrator privileges for ordinary operation.

Keep the complete managed workspace within the configured storage ceiling.

---

## 20. Multi-Workstation Support

The project is developed on two separate workstations.

The preparation pipeline must not assume a specific workstation name or GPU.

Requirements:

- Configurable local dataset roots.
- Relative paths in portable manifests.
- Deterministic source selection.
- Exact restoration from frozen manifests.
- Local import of existing verified samples.
- Independent environment configuration.
- Stable dataset fingerprints.

Dataset preparation must be CPU-capable and must not require a specific GPU.

Training and evaluation may use the existing supported CPU or GPU execution paths.

Separate dataset identity from hardware identity.

Do not combine incompatible performance measurements collected on different workstations.

A second physical copy of the dataset on another workstation is not part of the first workstation's local storage budget.

---

## 21. Testing

### 21.1 Unit tests

Cover:

- Configuration validation.
- Deterministic sampling.
- Deterministic replacement ordering.
- Source quota allocation.
- Storage budget enforcement.
- Concurrent download accounting.
- Interrupted download recovery.
- File integrity validation.
- Image decoding.
- Archive extraction safety.
- Duplicate detection.
- Group-aware split assignment.
- Official split preservation.
- Manifest serialization.
- Dataset fingerprint stability.
- Relative path handling.
- On-demand LR generation.
- Training loader integration.

### 21.2 Source adapter fixtures

Provide small synthetic or otherwise distributable local fixtures.

Do not embed upstream image samples in the test suite unless their inclusion is explicitly permitted.

Normal unit tests must not require network access.

Test actual upstream access separately through opt-in integration tests.

### 21.3 Storage tests

Use small artificial storage ceilings.

Verify:

- Concurrent reservations.
- Unexpectedly large downloads.
- Temporary archive limits.
- Partial download cleanup.
- Resume after interruption.
- Insufficient filesystem capacity.
- Preservation of the training reserve.
- Reconciliation of storage accounting with actual files.

Do not require 100 GB of physical test data.

### 21.4 Reproduction tests

Verify that:

- The same configuration and source revision select the same identifiers.
- Frozen manifests restore the same committed population.
- Dataset fingerprints are independent of absolute local paths.
- Training and test splits remain isolated.
- Existing training code accepts the prepared dataset.
- Existing evaluation code accepts the prepared dataset.

### 21.5 Publication safety tests

Verify that:

- Downloaded images are ignored by Git.
- Generated image pairs are ignored by Git.
- Training patches and image caches are ignored by Git.
- Release archives exclude local dataset assets.
- CI artifacts do not accidentally contain third-party image data.

---

## 22. Execution Plan

Execute the work in the following order.

### Stage A — Audit

- Inspect the existing training and evaluation implementation.
- Inspect all three upstream sources.
- Identify actual source layouts and metadata schemas.
- Review published source usage conditions.
- Recover the original training degradation configuration.

### Stage B — Implementation

- Implement configuration handling.
- Implement the storage budget manager.
- Implement deterministic sampling.
- Implement source adapters.
- Implement downloads, validation, and resumable state.
- Implement portable manifests.

### Stage C — Smoke construction

- Acquire a small sample population from each enabled source.
- Verify actual source access.
- Verify image decoding and integrity.
- Verify storage accounting.
- Verify split assignment.
- Verify resume and temporary cleanup.

### Stage D — Pilot construction

- Construct the 1,000-sample pilot environment.
- Measure actual storage requirements.
- Verify source diversity and split isolation.
- Verify training compatibility.
- Execute representative adaptive and non-adaptive training runs.
- Execute a representative evaluation run.

### Stage E — Standard construction

- Construct the standard target population within the 100 GB ceiling.
- Preserve deterministic selection.
- Validate committed samples.
- Generate final split manifests.
- Report actual storage usage and any unmet quotas.

### Stage F — Reproduction verification

- Freeze the selected dataset manifest.
- Verify deterministic restoration using an appropriately sized representative subset.
- Verify representative repeated training runs.
- Verify model export and evaluation.
- Preserve frozen Phase 5 models unchanged.

### Stage G — Documentation and final report

- Document actual tested preparation commands.
- Document actual tested training commands.
- Document actual tested evaluation commands.
- Document source licenses and usage limitations.
- Document reproducibility limitations.
- Generate the Phase 9.5 completion report.

Do not stop after implementing scripts.

Execute the smoke and pilot workflows and demonstrate that the prepared dataset is usable by the actual RAISR training and evaluation code.

Attempt the standard construction target within the configured storage budget.

---

## 23. External Blocker Policy

Do not classify internally solvable engineering tasks as external blockers.

The following are internal tasks:

- Inspecting upstream metadata.
- Implementing source adapters.
- Implementing selective downloads.
- Implementing archive processing.
- Implementing storage accounting.
- Handling invalid images.
- Implementing manifests.
- Integrating the existing training loader.
- Running representative training and evaluation tests.

Request user intervention only when a demonstrated external constraint requires it.

Examples:

- Insufficient physical disk capacity.
- Required upstream credentials.
- Upstream source unavailability.
- Explicit access restrictions.
- A source usage restriction requiring a project-level decision.
- Missing original training configuration required for exact reproduction.

For each genuine blocker, provide:

- The failed operation.
- The exact command or request.
- The observed error.
- The affected source or experimental stage.
- Attempted remediation.
- The minimum required user action.

Complete all independent tasks before requesting intervention.

Do not require users to manually download complete upstream datasets.

---

## 24. Required Deliverables

### 24.1 Repository deliverables

- Dataset preparation Python CLI.
- Three upstream source adapters.
- Deterministic sampling implementation.
- Storage budget enforcement.
- Resumable selective downloads.
- Image validation.
- Duplicate detection.
- Group-aware splits.
- Portable manifest generation.
- Existing training pipeline integration.
- Existing evaluation pipeline integration.
- Automated tests.
- Smoke, pilot, and standard configurations.
- Updated dependency lockfile.
- Publication-safe ignore and packaging rules.

### 24.2 Reproducibility metadata

Generate:

- Frozen source sample manifest.
- Source revision information.
- Random seed.
- Dataset fingerprint.
- Source and split statistics.
- Available license and provenance metadata.
- File integrity hashes.
- Storage usage report.

Publish only metadata whose redistribution is permitted.

Do not include image content.

### 24.3 Local verification artifacts

Generate locally:

- Training verification logs.
- Representative newly trained filter packages.
- Training repeatability results.
- Evaluation verification results.
- Local dataset validation reports.

Ensure that image-containing verification artifacts remain local.

### 24.4 Documentation

Produce:

```text
docs/dataset_preparation.md
docs/training_data.md
docs/training_reproduction.md
docs/phase9_5_report.md
```

Update the Phase 10 recommendation with the prepared dataset identity and verified evaluation procedure.

---

## 25. README Requirements

Add a section equivalent to the following:

### Training Data and Reproducibility

This repository provides RAISR source code, dataset preparation scripts, training configurations, evaluation tools, and numerical reconstruction filter coefficients.

The original training images, generated image pairs, and processed datasets are not included or redistributed.

The dataset preparation scripts retrieve selected images directly from their official upstream sources:

- GameIR
- Open Images Dataset
- PD12M

Each upstream dataset and its individual images remain subject to their respective licenses, terms of use, and applicable laws.

The repository's software license does not grant additional rights to third-party datasets or images.

Users must comply with the applicable upstream conditions when downloading and using the datasets.

The preparation environment records source identifiers, available provenance and license information, random seeds, and integrity hashes to support reproducibility.

Exported reconstruction filter packages do not contain the original training images or extracted image patches.

The documented preparation procedure enables users to reconstruct the local training and evaluation environment without downloading the complete upstream datasets.

---

## 26. Completion Gate

Generate a machine-readable completion report based on actual execution results.

Report:

```text
GAMEIR_ADAPTER_IMPLEMENTED
OPENIMAGES_ADAPTER_IMPLEMENTED
PD12M_ADAPTER_IMPLEMENTED

UPSTREAM_SOURCE_TERMS_DOCUMENTED
UPSTREAM_REVISIONS_RECORDED
AVAILABLE_PROVENANCE_PRESERVED
NO_IMAGE_REDISTRIBUTION_POLICY_ENFORCED

DETERMINISTIC_SAMPLING_VALIDATED
SELECTIVE_DOWNLOAD_VALIDATED
RESUME_VALIDATED
STORAGE_BUDGET_ENFORCED
PEAK_STORAGE_WITHIN_100GB

SMOKE_DATASET_COMPLETE
PILOT_DATASET_COMPLETE
STANDARD_DATASET_STATUS

IMAGE_VALIDATION_COMPLETE
DUPLICATE_DETECTION_COMPLETE
SPLIT_ISOLATION_VALIDATED

MATCHED_DEGRADATION_REPRODUCED
NATIVE_GAMEIR_PAIRS_VALIDATED
TRAINING_LOADER_INTEGRATED
EVALUATION_LOADER_INTEGRATED

ADAPTIVE_MODEL_TRAINING_VALIDATED
NON_ADAPTIVE_MODEL_TRAINING_VALIDATED
MODEL_EXPORT_VALIDATED
TRAINING_REPEATABILITY_CHARACTERIZED
EVALUATION_EXECUTION_VALIDATED

DATASET_MANIFEST_FROZEN
MANIFEST_RESTORE_VALIDATED
PUBLICATION_SAFETY_VALIDATED
REGRESSION_SUITE_COMPLETE

PHASE10_DATASET_READY
PHASE9_5_COMPLETE
```

Use explicit status values:

```text
YES
NO
PARTIAL
FAILED
BLOCKED
BUDGET_LIMITED
NOT_REQUIRED
```

The standard image count may be lower than the initial target when constrained by the hard storage budget or legitimate upstream limitations.

Such limitations must be documented.

Do not claim production dataset sufficiency solely from the achieved image count.

Phase 9.5 is complete when:

1. The preparation pipeline is implemented and tested.
2. Enabled upstream sources can be selectively accessed, or concrete external limitations are documented.
3. The local workspace remains within 100 GB.
4. Dataset selection and restoration are reproducible.
5. Training, validation, and test populations are isolated.
6. Representative adaptive and non-adaptive filter training succeeds.
7. Newly trained models can be exported.
8. Representative image-quality evaluation succeeds.
9. Frozen Phase 5 models remain unchanged.
10. The local image assets are excluded from repository and release publication.
11. The documented commands enable third parties to reproduce the environment.

A complete new model optimization study is not required.

---

## 27. Final Engineering Principles

Provide reproducible procedures, not a redistributed dataset.

Download only the samples required for the intended experiments.

Keep third-party image assets local.

Preserve available upstream provenance and applicable usage conditions.

Prefer deterministic random selection over unnecessary dataset-selection complexity.

Generate derived training representations on demand.

Preserve the original RAISR training mathematics.

Preserve the existing frozen models.

Treat 100 GB as a hard upper bound, not a storage utilization target.

Keep the implementation small, maintainable, and compatible with Windows development environments.

The expected outcome is a third party being able to clone the RAISR repository, prepare the local dataset, reproduce the filter-training procedure, and evaluate the resulting models using the documented tools.

The project must not need to host or redistribute the upstream images to achieve this objective.
