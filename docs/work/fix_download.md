# Phase 9.5 — GameIR Archive-Based Acquisition Fix

## 1. Observed Problem

The previous Hugging Face repository-type error has been resolved.

However, the standard dataset construction now reports:

```text
--- gameir: fetching metadata ---
  gameir: no candidates available from upstream.

Build partial — quotas unmet for: gameir
```

Current dataset population:

- GameIR: 0 / 4000
- Open Images: 3000 / 3000
- PD12M: 3000 / 3000

The GameIR adapter is failing to discover eligible samples.

Preserve all 6000 existing validated samples and the current construction state.

Do not delete or rebuild the existing dataset directory.

## 2. Root Cause Investigation

Inspect:

- `tools/dataset/sources/gameir.py`
- `tools/dataset/cli.py`
- `tools/dataset/sampling.py`
- `tools/dataset/budget.py`
- `configs/dataset/standard.yaml`

The GameIR repository distributes its samples through TAR archives rather than exposing all RGB images as individually downloadable repository files.

Official dataset:

https://huggingface.co/datasets/LLLebin/GameIR

The documented GameIR-SR directory structure is:

```text
mini_dataset/train/GameIR-SR/
mini_dataset/test/GameIR-SR/
full_dataset/train/GameIR-SR/
full_dataset/test/GameIR-SR/
```

The official extraction instructions refer to:

```text
GameIR-SR-*.tar
```

Verify whether the current implementation incorrectly:

- Searches for standalone PNG or JPEG files.
- Uses an incorrect directory prefix.
- Assumes that Hugging Face repository files correspond directly to individual image samples.
- Excludes TAR archives during metadata discovery.
- Applies image-level eligibility filters to archive-level metadata.
- Discards candidates because image dimensions are unavailable before archive inspection.
- Expects a dataset index that the upstream repository does not provide.

Identify and document the actual cause using the current source code and live repository results.

Do not simply suppress the empty-candidate warning.

## 3. Verify Live Repository Access

Use the Hugging Face Hub API with the correct repository type.

```python
from huggingface_hub import HfApi

api = HfApi()

repo_id = "LLLebin/GameIR"

info = api.dataset_info(repo_id)
revision = info.sha

files = api.list_repo_files(
    repo_id=repo_id,
    repo_type="dataset",
    revision=revision,
)

sr_archives = [
    path
    for path in files
    if "/GameIR-SR/" in path
    and path.endswith(".tar")
]

for path in sr_archives:
    print(path)
```

Record:

- Resolved repository revision.
- Total repository file count.
- GameIR-SR archive count.
- Mini Dataset archive count.
- Full Dataset archive count.
- Official train/test archive counts.
- Individual archive sizes.

Do not mark repository discovery as successful unless the actual GameIR-SR archives are discovered.

## 4. Implement Archive-Aware Discovery

Separate archive discovery from individual image sample discovery.

An archive descriptor must contain at least:

- Repository ID.
- Repository revision.
- Archive path.
- Archive size, where available.
- Dataset variant: mini or full.
- Official upstream split.
- Dataset subset.

Do not treat an archive descriptor as a validated image sample.

Use a two-stage discovery process:

1. Discover eligible GameIR-SR archives.
2. Inspect archive members and discover valid native RGB LR/HR pairs.

Image-level eligibility conditions must be evaluated after image metadata or image payloads become available.

Do not reject an archive because it does not provide image-level dimensions.

## 5. Inspect the Actual Archive Layout

Acquire or stream one eligible Mini Dataset archive under the storage budget.

Inspect its actual member names and internal structure.

Determine:

- RGB image naming conventions.
- Native LR naming conventions.
- Native HR naming conventions.
- Pair identifiers.
- Scene identifiers.
- Sequence identifiers.
- Frame identifiers.
- Town identifiers.
- Static/dynamic identifiers.
- GBuffer and auxiliary data naming conventions.

Inspect the official GameIR-SR demonstration notebook where useful:

https://huggingface.co/datasets/LLLebin/GameIR/blob/main/demo/sr_demo.ipynb

Do not invent filename conventions.

Do not assume that a filename containing `lr` or `hr` is sufficient to establish valid pair correspondence.

Create parser tests using the actual discovered naming structure, with synthetic test payloads.

## 6. Implement Shard-Level Processing

GameIR must not repeatedly download the same archive for each selected image.

Implement archive-level processing.

The preferred sequence is:

1. Select an eligible archive.
2. Reserve the required storage.
3. Open or download the archive.
4. Discover valid image pairs.
5. Apply deterministic sampling and sequence constraints.
6. Extract only the selected RGB LR/HR pairs.
7. Validate and commit the selected pairs.
8. Release temporary archive storage.
9. Continue with the next archive.

Adapt the existing source adapter interface if necessary.

Do not force GameIR into an inefficient individual-image download interface.

Keep the Open Images and PD12M adapters unchanged unless a shared interface adjustment is necessary.

Do not extract the complete archive using unrestricted `extractall()`.

Read only the required members and validate extraction paths.

## 7. Preserve the Storage Budget

The complete upstream GameIR repository is approximately 791 GB.

The complete local RAISR reproducibility workspace must remain below:

```text
100,000,000,000 bytes
```

Account for:

- Existing Open Images assets.
- Existing PD12M assets.
- Existing metadata and SQLite state.
- GameIR temporary archives.
- Extracted GameIR images.
- Partial downloads.
- Hugging Face caches.
- Training workspace reserve.

Process one archive at a time initially.

Prefer bounded HTTP streaming where practical.

If local archive files are required:

- Check archive size before downloading.
- Reserve sufficient storage.
- Redirect all Hugging Face caches into managed storage.
- Remove temporary archives and unnecessary cache entries after successful processing.
- Account for compressed archives and extracted images simultaneously.

Do not invoke unrestricted `snapshot_download()`.

Do not download the complete Mini Dataset or Full Dataset as a preliminary step.

If the selected archive cannot fit within the available budget, implement a bounded streaming alternative or report the concrete storage limitation.

## 8. Deterministic Sampling

Preserve the existing random seed and deterministic sampling policy.

GameIR sampling must operate on actual image-pair identifiers.

Implement deterministic selection across:

- Official upstream splits.
- Towns.
- Scenes.
- Sequences.
- Static and dynamic content.

Preserve the configured sequence spacing and per-sequence sample limits.

Audit whether the current per-sequence cap makes the target of 4000 samples achievable.

Do not silently relax sequence constraints to satisfy the quota.

If the Mini Dataset contains an insufficient eligible population, selectively inspect additional Full Dataset archives.

Avoid duplicates between the Mini and Full Dataset populations.

Use the original sample identity and decoded pixel hashes to detect overlap.

Document whether sampling is globally deterministic or deterministic within a selected shard population.

Do not claim globally uniform random sampling if the implementation only samples selected archives.

## 9. Validate Native LR/HR Pairs

A GameIR sample is a complete native RGB LR/HR pair.

The documented resolutions are:

- HR: 1920 × 1440
- LR: 960 × 720

Verify actual decoded dimensions.

Requirements:

- Matching native pair identifiers.
- Matching scene and frame identity.
- Correct 2× scale relationship.
- Valid RGB image decoding.
- Correct official upstream split.
- Valid file integrity hashes.
- Duplicate detection.
- Available source provenance.

Reject incomplete or mismatched pairs.

Do not count individual LR or HR images separately toward the GameIR quota.

Do not retain unnecessary GBuffer, depth, segmentation, or camera payloads.

## 10. Preserve Training and Evaluation Semantics

For the primary RAISR training track:

- Use GameIR HR images.
- Generate LR images using the existing matched training degradation.

For native rendering evaluation:

- Use the original GameIR LR/HR pairs.

Keep these two tracks separate.

Do not infer that every GameIR sample must use `explicit_pair` degradation solely because a native LR image exists.

Audit `tools/dataset/training_loader.py` to ensure that degradation track selection is explicit.

Do not silently mix native rendering degradation with the matched training degradation.

Preserve the official GameIR test population.

Town05 is designated as the GameIR-SR test town in the published dataset documentation.

Do not place official test images into the training split.

## 11. Update the Manifest

Each committed GameIR sample must preserve:

- Repository ID.
- Resolved repository revision.
- Archive path.
- HR archive member name.
- LR archive member name.
- Source sample identifier.
- Official upstream split.
- Local split.
- Scene identifier.
- Sequence identifier.
- Frame identifier.
- HR relative path.
- LR relative path.
- HR SHA-256.
- LR SHA-256.
- HR dimensions.
- LR dimensions.
- Available license and provenance metadata.

The frozen manifest must contain enough information to reconstruct the exact sample from the original upstream archive.

Do not store temporary archive paths as permanent sample locators.

Do not embed image payloads in published manifests.

## 12. Resume Existing Construction

Use the existing dataset root:

```text
D:\Projects\Cpp\RAISR\datasets\RAISR
```

Preserve:

- All 3000 validated Open Images samples.
- All 3000 validated PD12M samples.
- Existing SQLite construction state.
- Existing file hashes.
- Existing split assignments.
- Existing storage usage.

Implement archive-processing checkpoints where necessary.

An interrupted GameIR archive operation must be recoverable without invalidating previously committed samples.

Do not redownload already validated image pairs.

Recover stale DOWNLOADING states and release abandoned storage reservations safely.

## 13. Improve Diagnostic Logging

Replace the ambiguous message:

```text
gameir: no candidates available from upstream
```

with stage-specific diagnostics.

Report:

```text
Repository revision:
Repository files discovered:
GameIR-SR archives discovered:
Mini train archives:
Mini test archives:
Full train archives:
Full test archives:
Archives inspected:
Archive members discovered:
RGB HR members:
RGB LR members:
Complete native pairs:
Incomplete pairs:
Rejected pairs:
Duplicate pairs:
Eligible pairs:
Validated samples:
Remaining quota:
Current managed storage:
Remaining storage budget:
```

When no candidates are discovered, distinguish:

- Repository listing failure.
- No matching archive paths.
- Archive processing failure.
- Unsupported archive layout.
- Pair discovery failure.
- All pairs rejected by eligibility conditions.
- Sequence sampling limit.
- Storage budget exhaustion.

Do not return an unexplained empty candidate population.

## 14. Regression Tests

Add tests covering:

- Correct GameIR repository type.
- Actual documented directory prefixes.
- TAR archive discovery.
- Mini and Full Dataset selection.
- Archive member parsing.
- Native LR/HR pair discovery.
- Missing LR or HR members.
- Invalid pair identity.
- Invalid resolution ratio.
- Unnecessary GBuffer exclusion.
- Duplicate samples across Mini and Full datasets.
- Official split preservation.
- Sequence-aware sampling.
- Storage reservations.
- Temporary archive cleanup.
- Interrupted archive processing.
- Manifest restoration.
- Existing dataset resume.
- Stage-specific empty-candidate diagnostics.

Normal regression tests must not require live upstream access.

Use synthetic archive fixtures that reproduce the actual inspected upstream structure.

## 15. Mandatory Live Verification

The previous implementation was tested primarily through fixtures.

This time, execute actual upstream acquisition before declaring success.

Required verification sequence:

1. Retrieve the live GameIR repository listing.
2. Discover actual GameIR-SR archives.
3. Record archive sizes.
4. Open or download one eligible archive.
5. Inspect its member structure.
6. Discover actual native RGB LR/HR pairs.
7. Acquire and validate at least ten complete pairs.
8. Verify deterministic sample identifiers.
9. Verify archive cleanup.
10. Verify storage accounting.
11. Verify that the existing dataset can resume.

Do not mark GameIR acquisition as complete solely because unit tests pass.

If actual upstream access fails, report the exact attempted operation, URL, error, and remediation.

## 16. Complete Standard Dataset Acquisition

After successful live verification, resume the standard dataset build.

Target:

```text
GameIR       4000
Open Images  3000
PD12M        3000
Total       10000
```

Count only successfully validated and committed native GameIR pairs.

Continue until:

- The GameIR quota is satisfied.
- The hard storage limit is reached.
- The eligible population is exhausted.
- A demonstrated upstream restriction prevents further acquisition.

Preserve the existing no-image-redistribution policy.

All downloaded and extracted image assets must remain local.

Update the Phase 9.5 report and completion gate with measured acquisition results.

The expected outcome is a working archive-aware GameIR adapter, not another unverified metadata-only implementation.
