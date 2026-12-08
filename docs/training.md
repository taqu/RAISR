# Training

1. `raisr prepare` — image-level split (seeded) *before* any patch extraction; writes `manifest.json`
   (id, HR path, LR path, sizes, split, degradation, SHA-256) and float32 LR arrays. Fingerprint = hash of
   (id, checksum, split, degradation).
2. `raisr train` — per training image (sorted by id): luma LR -> bilinear initial HR -> features -> filter ids;
   samples = pixels at least `margin = max(r, 1 + window//2)` (= 5 canonical) from the border; target = HR luma
   at the patch center. Samples are processed in `batch_size` batches from a sliding-window view; only
   one batch of patches exists at a time. Limits: `max_images`, `max_pixels_per_image` (seeded subsample without
   replacement; RNG = `default_rng([seed, image_index])`, so resume is deterministic), `max_samples`, `batch_size`.
3. Accumulate `Q += X^T X`, `V += X^T y` in float64 per filter (864 x 121 x 121 = 97.3 MiB for `Q`+`V`),
   plus counts, target sums, rejected/accepted counts.
4. Checkpoint (`--checkpoint`, every `checkpoint_every` images and at the end): atomic temp-file + `os.replace`;
   contains Q, V, counts, target stats, config, manifest/split fingerprint, completed ids, RNG scheme, version.
   `--resume` loads it, rejects mismatching version/config/fingerprint, and skips completed images.
5. Solve (see algorithm.md §6) and write the model. Progress is logged as JSON lines (`--verbose`) with processed
   images, accepted/rejected samples, active/empty buckets, elapsed, samples/s, checkpoint status.

Reproducibility: float64 BLAS (`X^T X`) accumulation order and threading can change low-order bits; hash/bin
assignments and sample selection are deterministic.
