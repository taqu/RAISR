# Filter solving and regularization

All solvers work from the accumulated normal equations (Q, V) of a bucket; Q is never inverted explicitly. Re-solving with a new
solver needs no feature recomputation (`raisr solve --accumulator`).

| mode | system | notes |
|---|---|---|
| reference | min-norm least squares (`lstsq`/pinv on rank deficiency) | Phase 1 behaviour |
| tikhonov | (Q + a I) W = V, a = reg * max(trace(Q)/T, 1e-12) | candidate strengths 0, 1e-8 ... 1e-2 |
| dc | KKT system with sum(w) = 1 per output phase | |
| prior | (Q + a I) W = V + a W_prior, W_prior = phase-specific bilinear filter | shrinks toward bilinear, not toward zero |
| first moment | adds sum(w*dx) = +-0.25, sum(w*dy) = +-0.25 per phase | affine fields reproduced in the interior (tested) |

Eligibility for a directly solved filter uses sample count, rank and (optionally) condition number; ineligible buckets fall back
through the pooled levels 0-4 to the bilinear filter. Solver codes are stored per filter (`solve_codes`).

## Measured (validation split, 78 synthetic images, V3 5x5 / 3x3 window / Phase 0 thresholds, difference to V0)
| solver | dPSNR | max abs coef |
|---|---|---|
| none | -0.146 | 2.11 |
| Tikhonov 1e-4 | -0.093 (paired vs none +0.053 [+0.016,+0.093]) | 1.85 |
| DC | -0.144 (paired +0.001) | 2.12 |
| bilinear prior 1e-3 | +0.008 (paired +0.154 [+0.028,+0.292]) | 1.50 |
| prior 1e-2 / 1e-1 | -0.291 / -1.460 | 0.97 / 0.69 (over-shrunk towards bilinear) |
| Tikhonov 1e-2 | -1.361 | 0.84 (over-regularized) |

The optimum sits at a small strength (prior 1e-3); both ends are worse. The value was chosen on validation data and **must be
re-tuned on natural images**. Large coefficients depend strongly on the thresholds: the Phase 1 style model (quantile thresholds, no solver) has max |coef| 8.71 and
4 filters with condition number > 1e8; the same model with Phase 0 thresholds has max |coef| 2.11; the regularized finalists have 1.2-1.5 and no
poorly conditioned filter (`outputs/phase2/analysis`). All 864 filters are directly solved at 338 training images and min_samples 250.
