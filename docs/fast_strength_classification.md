# Direct strength classification (H2)

`strength = lambda1 = 0.5 (tr + sqrt(disc))`.  For a threshold `s`, `lambda1 >= s  <=>  sqrt(disc) >= k` with `k = 2s - tr`:
if `k <= 0` the condition holds (the root is non-negative), otherwise squaring is monotone and gives `disc >= k*k`.  No square root remains.

## Inclusive and strict forms (kept distinct)

| Predicate | Use | Form |
|---|---|---|
| `lambda1 >= s` | strength bin (equality -> upper bin) | `k <= 0 or disc >= k*k` |
| `lambda1 > e` | complement of flat | `k < 0 or disc > k*k` |
| `lambda1 <= e` | **flat** | `kf = 2e - tr; kf >= 0 and disc <= kf*kf` |

The two differ exactly at equality; `test_strict_flat_vs_inclusive_strength_distinguished` checks `lambda1 == e` (flat) against `lambda1 == s`
(upper bin) with representable values.  A flat tensor quantises strength 0, i.e. bin `#{s <= 0}` (a compile-time constant); with one strength bin
the classifier performs no arithmetic at all.

## FP32 behaviour

For finite FP32 inputs the computed margin `disc - k*k` differs from the exact margin by at most `eps (4 disc + 3 k^2 + 2 |k| tr)`
(`eps = 2^-24`): `x` rounding, two squares and a sum for `disc`; a rounded subtraction and a rounded `tr` for `k`.  Cancellation in `2s - tr` is
inside this bound.  For the reference R32 path the corresponding statement is `|l1 - s| <= 6 eps l1 + eps s` (threshold rounded to FP32).
Equality with representable thresholds is exact (`test_strength_inclusive_equality_with_representable_thresholds`, FP32 and FP64, thresholds and their
FP32 neighbours).  Overflow: `k*k` overflows only for `|tr| > ~1.8e19`, far outside the SDR contract; such tensors must be rejected by the caller.
