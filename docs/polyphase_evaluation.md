# Polyphase evaluation

`raisr compare-models --dataset D --models m0.npz m1.npz ... --output O` (also `raisr evaluate`). Outputs:
`metrics.csv`, `summary.json`, `report.md`, `images/`, `comparisons/`, `error_maps/`, `phase_error_maps/`.
Metrics: luma PSNR/SSIM (full and border-cropped), RGB PSNR/SSIM, edge/flat RMSE (regions from GT gradient), overshoot /
undershoot, out-of-range ratio, per-phase RMSE and a phase-periodicity ratio, block-boundary ratio, time.
The first model is the reference for deltas and the **provisional quality budget** (V3 5×5 vs V0: ΔPSNR ≥ −0.2 dB and
ΔSSIM ≥ −0.005). The budget is a provisional engineering target on synthetic data; it is applied as written and a failure is
reported as a failure. `raisr validate-conversion` checks V1 against an independent scalar oracle and the Phase 0 runtime.
Benchmarks: `benchmarks/benchmark_polyphase.py` (stage timers, tracemalloc, theoretical MACs labelled as such).
