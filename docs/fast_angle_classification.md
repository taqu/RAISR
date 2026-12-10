# Direct angle classification (H1)

`theta = 0.5*atan2(y, x)` with `x = A - C`, `y = 2B` (snapped) is the dominant **gradient** orientation, wrapped to `[0, pi)`.  The doubled angle
`phi = atan2(y, x)` lives in `[0, 2*pi)` after wrapping, so for `N = 8` bins each bin is a half-open doubled-angle sector of width 45 degrees:
`bin k = [45k, 45(k+1))`, lower edge inclusive.

```
bin 0 [0,45)   x>0, 0<=y<x             bin 4 [180,225)  y>=0,x<0,y==0  or  y<0, x<0, |y|<|x|
bin 1 [45,90)  x>0, y>=x               bin 5 [225,270)  y<0, x<0, |y|>=|x|
bin 2 [90,135) y>0, x<=0, y>-x         bin 6 [270,315)  y<0, x>=0, |y|>x
bin 3 [135,180) y>0, x<0, y<=-x        bin 7 [315,360)  y<0, x>=0, |y|<=x   (x==0,y==0 -> 0)
```

Boundaries (`x = 0`, `y = 0`, `|x| = |y|`) are decided by sign tests and one exact comparison.  `+0` and `-0` behave identically (`y >= 0`
treats both as non-negative; the reference gives the same bin because `atan2(+-0, x<0) = +-pi` both map to bin 4).  The audited overrides are
applied *after* the sector decision: `iso` (tolerance based, orientation only) and `flat` force bin 0 - without them a tiny negative `x` inside
the isotropy tolerance would be classified bin 4.

`ClassifyAngle8_B0` (nested branches, the readable reference) and `ClassifyAngle8_B1` (selects, `-D RAISR_ANGLE_IMPL=1`) are implemented and
were bit-identical on the GPU (0 mismatches over about 4 million tensors).  B2 (bitwise), B3/B4 (threshold specialisation, early exit) and
lookup tables were **not implemented**.

General `N`: `boundary_vectors(N)` + quadrant-aware cross products (`classify_angle_general`), constants generated offline.  Exact for `N` dividing 8
(integer boundary vectors); for other `N` the rounded cos/sin constants make boundaries inexact, so only agreement away from boundaries is claimed
(tested for N = 6, 12, 16, 24).  Not used by any retained model (all are 8-angle).

Reference-side effects found while testing (reproducible examples in `tests/unit/phase8`):
* `theta + pi` rounds to `pi` for a direction a hair below the +x axis, so the reference wraps it to bin 0 instead of 7
  (`test_reference_wrap_rounding_documented`; only 0 < |y/x| < ~ulp(pi) is affected because |B| <= 1e-12*tr is snapped to 0 first).
* `atan2` cannot resolve directions within an ulp of an axis, so ulp-neighbour tests use an independent exact rational oracle, not `atan2`.
