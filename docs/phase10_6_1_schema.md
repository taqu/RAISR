# Phase 10.6.1 data schema (`raisr-timing/2`)

## `raw_samples.jsonl` (one GPU operation per line)
`protocol`, `block` (execution order), `method` (canonical id), `lr_w`, `lr_h`, `repetition`, `iteration`, `batch_size`
(1 = submit-and-wait), `warmup`, `empty_bracket`, `start_tick`, `end_tick` (integer queue ticks), `frequency_hz`.
`ms = 1000 * (end_tick - start_tick) / frequency_hz`.

## `validated_timings.json` (27 rows)
`method` / `native_method` / `label` (`raisr` + label maps to `j10_r1`, `j3_r1`, `j3_d1`, `j9_d1`), `resolution_label`
and `resolution` (legacy consumers), `lr_w..hr_h`, `gpu_time_ms_median` (median of repetition medians),
`median_of_repetition_p95_ms`, `pooled_ms` (linear-interpolation percentiles over all samples), `repetitions[].gpu_ms`,
`protocol`, `adapter`.

Three separate states:
- `smoke_check` - finite/non-zero only; never evidence of accuracy.
- `numerical_validation.status` - `PASS`, `FAIL`, `NOT_RUN`. `validated` is true only for `PASS`.
- `timing_validity` - `VALID_TICKS` / `SUMMARY_ONLY`, plus `COMPETING_GPU_LOAD` and diagnostic flags.

## Legacy data
`analyze.py --import-legacy` converts Phase 10.6 summary rows (`raw_samples: UNAVAILABLE`, `numerical_validation:
NOT_RUN`); samples are never reconstructed. `tools/convert_phase10_6_timings.py` remains usable as before.

## Tolerances
`tools/phase10_6_1/tolerances.json`, fixed before the first comparison.
