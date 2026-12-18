# Training Data

## Overview

This project does **not** distribute images. Users acquire them directly from
upstream sources using the Phase 9.5 dataset pipeline (`tools/dataset/`).
The pipeline downloads only the images you request, records full provenance in
a Parquet manifest, and enforces the storage budget you configure.

## Sources

### GameIR

| Attribute | Value |
|-----------|-------|
| Repository | https://huggingface.co/datasets/LLLebin/GameIR |
| Subset used | `GameIR-SR` (not `GameIR-NVS`) |
| Config key | `sources.gameir.subset: GameIR-SR` |
| Purpose | Rendered game-like content with native LR/HR pairs at 2x scale |
| License | Research / academic use — inspect the dataset card before use in a production or commercial context |

The pipeline uses the `LLLebin/GameIR` repository (`sources.gameir.repository`)
and accesses it via the HuggingFace Hub API. A free HuggingFace account is
required. The `prefer_mini` flag (`smoke.yaml`: `true`, `pilot.yaml`/
`standard.yaml`: `false`) selects a smaller cached shard for fast smoke tests.

GameIR images come with pre-matched native LR/HR pairs. The pipeline retains
these pairs when `degradation.retain_native_gameir_pairs: true` (all three
presets), so GameIR samples bypass the synthetic bicubic degradation track and
use the `explicit_pair` degradation path instead.

### Open Images V7

| Attribute | Value |
|-----------|-------|
| Download page | https://storage.googleapis.com/openimages/web/download_v7.html |
| Config key | `sources.openimages.version: v7` |
| Purpose | General natural photographic images |
| Annotation license | CC BY 4.0 |
| Image licenses | Per-image; ranges from CC0 to CC BY-NC. Stored in manifest. |

The Open Images V7 adapter fetches image URLs and metadata from the official
CSV manifests. Each image carries its own license identifier and URL. The
pipeline records `license_id`, `license_url`, and `license_metadata_status`
per sample in the Parquet manifest so downstream consumers can filter by
license if required.

`preserve_official_splits: true` (all presets) means images originally in the
Open Images train/validation/test splits are assigned to the corresponding
RAISR split, ensuring no test-set leakage.

### PD12M

| Attribute | Value |
|-----------|-------|
| Repository | https://huggingface.co/datasets/Spawning/PD12M |
| Config key | `sources.pd12m.repository: Spawning/PD12M` |
| Purpose | Public-domain and CC0 photographic content |
| License | CC0 / public domain records only |

The PD12M adapter restricts sampling to records with a CC0 or public-domain
designation as declared by the upstream dataset. The pipeline does not download
records with unknown or non-permissive license metadata from this source.

A free HuggingFace account is required.

## License policy

The pipeline enforces the following policies at acquisition time:

1. **No redistribution.** Images are downloaded to the user's local machine
   only. The Parquet manifest contains file paths, SHA-256 checksums, and
   provenance metadata — it does not contain pixel data.

2. **License metadata preserved.** Every sample in the manifest carries the
   license identifier, license URL, and `license_metadata_status` field as
   provided by the upstream source. This metadata travels with any derivative
   JSONL file produced by `training_loader.py`.

3. **PD12M restricted to CC0/public domain.** The PD12M adapter declines
   records where the upstream-declared license is not CC0 or public domain.

4. **Open Images per-image licenses vary.** Users working in commercial or
   production settings must inspect the `license_id` column in the manifest
   before using Open Images samples. The pipeline does not enforce a license
   filter for Open Images because even non-CC0 Creative Commons licenses may be
   acceptable depending on the use case.

5. **GameIR research/academic.** The GameIR dataset card should be reviewed
   before any non-research use.

## User responsibilities

By running the dataset pipeline you agree to:

- Comply with the terms of each upstream source for the images you download.
- Not redistribute the downloaded images or the raw binary content of any image
  file.
- Review the per-sample `license_id` and `license_url` fields in the manifest
  if you intend to use the data beyond personal research.
- Delete any images you are no longer entitled to hold if upstream terms change.

## What the manifest contains

The Parquet manifest (produced by `freeze`) contains one row per sample with
the following fields:

| Field | Description |
|-------|-------------|
| `sample_id` | Deterministic SHA-256-derived identifier |
| `source` | `gameir`, `openimages`, or `pd12m` |
| `source_revision` | Upstream commit/version at acquisition time |
| `source_sample_id` | Upstream identifier (HuggingFace repo path, Open Images image ID) |
| `source_split` | Official split from upstream, if declared |
| `source_locator` | URL or repo-relative path used for download |
| `local_relative_path` | Path relative to workspace root where the file is stored |
| `file_size_bytes` | File size in bytes |
| `file_sha256` | SHA-256 checksum of the downloaded file |
| `decoded_pixel_hash` | SHA-256 of decoded pixel data (format-independent) |
| `width`, `height` | Image dimensions in pixels |
| `image_format` | File format (JPEG, PNG, WebP, …) |
| `license_id` | SPDX or upstream license identifier |
| `license_url` | Canonical license URL |
| `author`, `attribution` | Attribution metadata from upstream |
| `license_metadata_status` | Confidence of the license record |
| `group_id`, `scene_id`, `sequence_id`, `frame_id` | Grouping keys for split isolation |
| `split` | Assigned RAISR split: `train`, `val`, or `test` |
| `training_overlap_status` | Overlap check result (`none` if not overlapping) |
| `validation_status` | `ok` for accepted samples |

## What the manifest does NOT contain

- Pixel data or image thumbnails.
- Any field that would allow reconstruction of an image without re-downloading
  it from the upstream source.
- Private or personal information.
