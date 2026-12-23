# Phase 10.6.1 report: GPU benchmark integrity and numerical validation


Copy of the report in `artifacts/phase10_6_1/20261224-023550/`; file names below are relative to that (untracked) run directory.
Run `20261224-023550`, seed 1061, RTX 4070 Ti SUPER, driver 610.88. Commit and working-tree diff: `manifest.json`,
`working_tree.diff`.

## Decisions

| Question | Decision | Basis |
|---|---|---|
| RAISR correctness, J10-R1 and J9-D1 | **PASS** | All numerical cases within tolerance; DXIL reads, weights and dispatch verified |
| RAISR correctness, J3-R1 and J3-D1 | **FAIL** | 14 of 72 RAISR comparisons exceed the predefined tolerance through classification differences |
| FSR1 GPU implementation | **PASS** | 45/45 bit-exact against passes built from AMD's headers (EASU, RCAS on identical input, combined) |
| FSR1 CPU port | **FAIL** | 40/45 comparisons fail (only constants pass), max error 0.89 |
| Typical latency | **CONDITIONAL** | Reproducible fast mode, but measured only beside a competing GPU workload |
| Tail latency | **BLOCKED** | Dominated by that workload; needs an idle GPU |
| Ready for Phase 10.7 | **No** | See next steps |

## Does "RAISR latency is near Bilinear" hold?
**Yes for uninterrupted execution on this GPU, provisionally.**
- 4K submit-and-wait, paired over 12 rounds: J9-D1 minus Bilinear -0.0014 ms (range -0.013 to +0.008), J3-D1 -0.0032 ms;
  Bilinear is about 0.29 ms. FSR1 EASU is +0.080 ms.
- All four models: FHD/QHD audited medians are at or near Bilinear, and the 4K fast mode (10th percentile) matches it.
  J10-R1 and J3-R1 were not measured submit-and-wait in the 4K investigation.
- It says nothing about tails under load, other GPUs, or other texture formats. The J3 shaders are fast but do not meet
  the numerical tolerance. No model is promoted on latency.

## Which Phase 10.6 claims survive
| Claim | Status |
|---|---|
| RAISR runs at about Bilinear latency | Survives, conditionally (above) |
| FSR1 is slower than RAISR | EASU survives for typical latency with a smaller 4K gap (+0.080 ms uninterrupted); tails were compared across different submission strategies |
| FSR1 / FSR1+RCAS image quality is far below RAISR | **Does not survive.** It measured the CPU port, not FSR1 |
| Human preference for J10-R1 / G1 J9-D1 over FSR1+RCAS (20 trials) | **Flag for reevaluation**; original responses preserved |
| Quality and preference results not involving FSR1 | Unaffected by this phase's FSR1 finding |
| GPU rows marked `validated: true` | Were finite/non-zero smoke checks, not numerical validation |

RGB PSNR against HR, three GameIR frames (indicative only, not a re-run of the evaluation):

| image source | frame 0 | frame 1 | frame 2 |
|---|---|---|---|
| Bicubic | 29.126 | 29.250 | 29.506 |
| FSR1 EASU, CPU port | 27.394 | 27.486 | 27.650 |
| FSR1 EASU, GPU reference | 29.208 | 29.331 | 29.596 |
| FSR1 EASU+RCAS, CPU port | 27.395 | 27.491 | 27.658 |
| FSR1 EASU+RCAS, GPU reference | 28.728 | 28.856 | 29.107 |
| J10-R1 | 28.701 | 28.834 | 29.083 |
| J3-R1 | 28.649 | 28.772 | 29.022 |
| J3-D1 | 29.302 | 29.422 | 29.690 |
| J9-D1 | 29.177 | 29.299 | 29.541 |

Affected files and human trial ids: `fsr1_reevaluation.json`.

## J3 classification failures
Convolution, weights and tap order are not the cause: replaying each case with the GPU's own hash indices passes
everywhere (max about 4e-7), and every differing pixel has an identified cause (0 unexplained).
- GameIR: hash agreement 99.38-99.45 %, below the 99.9 % gate used in Phase 3; max output error 0.0018.
- Causes: angle-bin boundaries (FP32 `atan2`), and isotropic neighbourhoods where the CPU snaps with `1e-12`, which FP32
  cannot resolve. Worst case 0.0033 on the threshold-edge fixture.
- Not changed here: altering classification is a model/shader design decision outside this phase.

## Timing
See `timing_audit.md`: competing workload, a +0.575 ms slow mode, mixed submission strategies and an always-on debug layer
in Phase 10.6. 27 primary rows: `validated_timings.json` (audited protocol). Original-order reproduction:
`legacy/validated_timings.json`; investigation: `investigation/`; earlier data imported: `phase10_6_imported.json`.

## Tests executed
- `ctest` on a fixture-model build with Studio on: `model_loader`, `gpu_suite`, `studio_unit` pass.
- `pytest tests/unit/phase10_6_1`: 28 pass; together with `tests/unit/phase10_6`: 46 pass.
- Numerical validation twice (normal and debug layer): baselines 54/54, FSR1 GPU 45/45, RAISR 58/72, CPU port 5/45.
- Shader audit 56/56.
- `Run-Phase10_6_1.ps1 -Mode All` completed every step; it exited 1 for the two recorded validation failures.

## Unresolved and next steps
1. With the GPU idle (stop training yourself), rerun:
   `.\scripts\Run-Phase10_6_1.ps1 -Mode Benchmark -Seed 1061` and `-Mode Investigate -Seed 1061` in a new run directory.
   Expected: `validated_timings.json` without `COMPETING_GPU_LOAD`; if the slow mode remains, the time-slicing inference is wrong.
2. PIX durations and a timing capture (runbook) - pending.
3. Decide how J3 should classify: give CPU and GPU the same FP32-aware rule, or accept a documented hash-agreement gate.
4. Regenerate FSR1 images with the GPU implementation, rerun the FSR1 metrics and temporal results, and redo the 20 trials.
