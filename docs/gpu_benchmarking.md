# GPU benchmarking (RAISR Studio headless)

* **Timestamps:** `EndQuery(TIMESTAMP)` before and after each `Dispatch`, resolved into a readback buffer once after all iterations; `ms = Δticks·1000/frequency` with the frequency of the issuing (compute) queue. No CPU wait between dispatches, no readback inside the loop.
* **Boundary:** dispatch only. A UAV barrier separates consecutive dispatches and sits outside the timestamp pair. Excludes: presentation, GUI, readback, metrics, diagnostic output (disabled; recorded `diagnostic_outputs: false`).
* **Output resource:** the same UAV is rewritten by every dispatch (recorded in `environment.json`).
* **Protocol:** default 100 warm-up + 500 measured (Phase 3 protocol); actual counts are written to the results. Steady-state, warm-cache numbers; cold first-dispatch timing is not reported.
* **Statistics:** min, max, mean, median, population standard deviation, p95, p99 (linear interpolation), output Mpix/s from the median.
* **Config:** TOML subset (`configs/phase4/benchmarks/*.toml`); the resolved config, `environment.json`, `summary.json`, `timings.csv`, `workload_results.csv`, `model_metadata.json`, `report.md` are written to a new `<run-id>` directory (existing runs are never overwritten).
* **Inputs:** deterministic native patterns (flat, gradient, diagonal, texture, noise, mixed; xorshift32 seed) — benchmark inputs only, not the Python evaluation fixtures. The SHA-256 of each input is recorded.
* **Limitations:** compute queue only; RGBA32F only (RGBA16F/RGBA8, hardware-sampler bilinear and the 12×3×2 / 24×3×3 GPU experiments are not implemented); no GPU clock/power state recorded; no DXC version in the app's environment record (see `outputs/phase3/shaders/compilation_report.json`); no 5K/8K resolutions run.
* Do not use `--debug-layer` timings: the layer distorts them; it is recorded when on.
