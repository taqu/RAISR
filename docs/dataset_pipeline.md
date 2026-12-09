# Dataset pipeline (Phase 2)

## Manifest v2 (`*.jsonl`)
Line 1 is a header (`manifest_version: 2`, `name`, `root` relative to the manifest file). Every further line is one image record:
`image_id, dataset, category (natural|urban|synthetic|rendered|line_art), split (train|val|test), hr_path, lr_path|null, scale,
source_group, sequence_id|null, external_benchmark, degradation, hr_sha256, pixel_sha256`. Paths are relative and must not contain
`..`, drive letters or backslashes, so the fingerprint is identical wherever the dataset is stored (tested by copying a dataset).
Legacy Phase 1 directories (`manifest.json`) are still readable through the same `open_dataset` entry point.

## Adapters (`raisr prepare --dataset-type ...`)
`folder`, `div2k`, `flickr2k`, `set5`, `set14`, `bsd100`, `urban100`, `manga109`, `pairs` (explicit HR/LR), `rendered`.
Nothing is downloaded and nothing is redistributed: the user points the adapter at a local directory. Set5/Set14/BSD100/
Urban100/Manga109 are flagged `external_benchmark`, forced to the test split, and **rejected** by every training, calibration
and tuning entry point (`entries(..., for_training=True)` raises).

## Splitting, leakage, duplicates
Splits are assigned per `source_group` (all images of one group land in one split) by a seeded, deterministic hash, before any
augmentation. `validate-dataset --check-duplicates [--perceptual]` reports exact file duplicates, identical decoded pixels and
(optionally) near-duplicates by 8x8 average hash, and cross-split leakage: duplicates, a shared `source_group` or `sequence_id`.
Invalid pairs (wrong LR/HR size relation, unreadable files) are errors; images are **never resized to fit**.

## Profiles and nested subsets
`nested_subsets(ids, sizes, seed)` gives subsets where every smaller one is contained in the larger (learning curves, Stage B).
Intended profile sizes (Smoke / Development / Standard / Extended) are configuration choices; the repository itself contains no
dataset files.

## Augmentation
Lossless D4 transforms (ids 0-7) applied to the HR/LR pair **after** the split. A transform changes which output phase a target
belongs to; `augmentation.phase_after(p, t)` gives the mapping and tests verify it against the actual phase targets.
Hashes are recomputed on the transformed image, never transported.

## Honest limitation
No natural-image dataset was available for Phase 2. All experiments use the procedural synthetic set (`tools/make_phase2_synthetic.py`,
520 images, category `synthetic`); see `docs/phase2_report.md` for what that does and does not show.
