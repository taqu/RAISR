# Evaluation

`raisr evaluate` runs bilinear, bicubic, `raisr` (raw), `raisr-structure`, `raisr-hamming`, `raisr-bp` on the same
LR inputs, ground truth, crop and metric settings. Metrics (data range 1.0): PSNR, SSIM (scikit-image, 7x7 uniform
window, per-channel for RGB), MAE, RMSE, max abs error — for **luma** and **RGB**, each **full** and
**border-cropped** (`--border`, default 8 px, reduced for tiny images; the used value is in `metrics.csv`).
`raisr-bp` is the only method with back projection (`--back-projection-iterations`, default 3); every row records it.
Outputs: `summary.json`, `metrics.csv`, `report.md` (per-image + aggregate, training config, degradation,
runtime config, time, peak memory with `--measure-memory` via tracemalloc), `images/`, `comparisons/`
(methods..., ground truth), `error_maps/` (4x|luma error|, visualization only). Lossless PSNR (inf) is capped at 100 dB
only when averaging.
