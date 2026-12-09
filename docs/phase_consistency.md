# Phase consistency

## Metrics (`quality/phase_metrics.py`, computed per image on the luma error)
Per-phase mean/MAE/RMSE/variance and their spread; boundary vs within-block gradient error of the **error image** (so content edges
do not count); periodic 2x2 energy (x, y, xy), global and windowed (signed errors that flip sign between regions cancel in the global
version). Diagnostic test images (constants, ramps, sinusoids, thin lines, slanted edge, checkerboards) live in `phase_metrics.diagnostic_images`.

## Analytic result (tested in `test_solvers_phase2.py`)
For L(W) = tr(R S R^T), R = XW - Y, S = I + beta D D^T with D the within-block phase differences (P1-P0, P2-P0, P3-P1, P3-P2):
the solution of the *unconstrained* problem, and of problems whose constraint matrix is shared by all four outputs (DC, first moments),
does not depend on beta, because the four outputs share the same design matrix X. The difference term can only matter when outputs are
coupled by something that is not shared (a per-phase prior, per-phase targets). Hence a within-block difference objective is not a
useful lever for V3 by itself. A cross-block objective (neighbouring 2x2 blocks) would couple differently; it is **deferred**, not tested.

## Measured (validation, 78 synthetic images)
| model | phase bias spread | boundary-gradient error | windowed periodic energy |
|---|---|---|---|
| bilinear | 3.6e-4 | 0.0262 | 1.96e-3 |
| V0 | 5.9e-4 | 0.0210 | 5.82e-3 |
| V3 5x5 (no solver) | 6.2e-4 | 0.0214 | 6.35e-3 |
| V3 + DC + first moment | 5.3e-4 | 0.0214 | 5.88e-3 |
| V3 + prior 1e-2 + first moment | 4.4e-4 | 0.0212 | 3.92e-3 |

V3 shows no block-boundary excess relative to V0 (boundary-minus-within is similar for all methods), and phase bias is small
everywhere. First-moment constraints give a small, statistically detectable gain (+0.034 dB [+0.007,+0.070]) but do not change the verdict.
