# Phase 8 — Fast Hash Computation and Algebraic Feature Classification

## 1. Objective

Optimize RAISR adaptive hash computation by eliminating unnecessary continuous feature calculations.

The primary objective is to classify structure tensors directly into discrete angle, strength, and coherence bins without evaluating expensive intermediate mathematical functions whenever possible.

Investigate the elimination of:

- `atan2()` and continuous orientation calculation.
- Eigenvalue square-root operations.
- Coherence square-root operations.
- Coherence division.
- Angle normalization.
- Redundant feature calculations.
- Unnecessary feature-dependent branching.

Preserve the trained reconstruction models, feature definitions, feature thresholds, sparse filter supports, coefficient representations, and previously validated numerical behavior.

The preferred optimization strategy is mathematically equivalent algebraic classification rather than approximate continuous feature computation.

Do not introduce arbitrary approximation functions merely because they are faster.

The final objective is reduced complete GPU reconstruction time with no unacceptable reconstruction-quality regression.

All performance conclusions must be supported by actual hardware measurements.

## 2. Existing Implementation Status

Review:

- `docs/phase3_report.md`
- `docs/phase4_5_report.md`
- `docs/phase5_report.md`
- `docs/phase5_benchmark_contract.md`
- `docs/phase6_report.md`
- `docs/phase7_report.md`
- `docs/phase8_recommendation.md`
- `docs/stable_identity.md`

Inspect:

```text
shaders/RAISRHash.hlsli
shaders/RAISRStructureTensor.hlsli
shaders/RAISRGradient.hlsli
shaders/generated/RAISRModelConfig.hlsli

outputs/phase5/
outputs/phase6/
outputs/phase7/

scripts/Run-Phase7GpuValidation.ps1
```

Adapt paths to the actual repository.

Do not assume that all components proposed during previous phases have been implemented or validated.

## 3. Phase 7 Handoff Requirements

The current `phase8_recommendation.md` establishes the following intended model configuration.

| Model | Support | Taps | Angle | Strength | Coherence | Hashes |
|---|---|---:|---:|---:|---:|---:|
| J0 | S25 | 25 | 8 | 3 | 2 | 48 |
| J3 | D13 | 13 | 8 | 3 | 2 | 48 |
| J7 | D13 | 13 | 8 | 1 | 1 | 8 |
| J9 | D13 | 13 | 1 | 1 | 1 | 1 |
| J10 | S9 | 9 | 1 | 1 | 1 | 1 |

The authoritative model packages and their metadata must determine the actual configurations.

The recommendation also identifies unresolved blockers:

- Frozen model files were unavailable on the Phase 7 completion machine.
- Exact strength and coherence thresholds were unavailable.
- Historical integer model fingerprints were not reproducible.
- Stable SHA-256 identities must be established from actual model files.
- D13 sparse-model execution remains compile-only in the existing harness.
- Selected Phase 6 hardware architectures have not been established.
- Phase 7 coefficient representations have not been selected through hardware measurements.

Do not treat the handoff specification as production approval or completed hardware validation.

## 4. Phase 8.0 — Mandatory Readiness Audit

Create:

```text
docs/phase8_initial_audit.md
```

Record:

- Current source revision.
- Available model packages.
- Complete SHA-256 model identities.
- Coefficient payload identities.
- Actual model metadata.
- Exact active feature definitions.
- Exact feature thresholds.
- Gradient operator.
- Tensor aggregation method.
- Gaussian weights.
- Boundary behavior.
- Degeneracy policy.
- Existing hash implementation.
- Selected coefficient representation.
- Available Phase 6 shader variants.
- Available hardware baselines.
- Benchmark contract version.
- Available GPU adapters.
- Shader compiler version.
- Existing numerical discrepancies.
- Remaining blockers.

Classify each item as implemented, verified, measured, unavailable, or blocked.

Do not substitute historical stand-in measurements for measurements of the actual trained models.

## 5. Resolve the Sparse Model Loader Blocker

The Phase 7 handoff identifies missing D13 sparse-model execution support in the existing GPU harness.

Resolve this before attempting complete J3 and J7 GPU validation.

The runtime and validation harness must support:

- Explicit signed tap offsets.
- Active tap counts.
- Sparse model metadata.
- Phase-interleaved coefficient layout.
- Model-specific hash dimensions.
- Model-specific feature thresholds.
- Compatible shader specialization.
- FP32 coefficient buffers.
- Validated packed FP16 coefficient buffers where applicable.

For D13, execute exactly 13 active filtering taps.

Do not expand sparse runtime coefficients into zero-padded dense 5×5 buffers.

Use the existing sparse CPU inference implementation as the reference.

Execute fixed-hash validation before complete adaptive inference.

Do not report successful sparse shader compilation as successful sparse model execution.

## 6. Recover Frozen Model Packages and Thresholds

Obtain the actual J0, J3, and J7 model packages from the workstation or preserved project artifacts.

Recover the exact feature thresholds used during training and inference.

The handoff references:

```text
outputs/phase5/reference/r1/thresholds.json
```

and threshold adaptation through:

```text
adjust_thresholds
```

Inspect the actual implementation and exported model metadata.

Do not assume that every model uses the original R1 thresholds without adaptation.

Prefer the effective thresholds serialized in the corresponding model package.

Verify:

- Strength threshold count equals `strength_bins - 1`.
- Coherence threshold count equals `coherence_bins - 1`.
- Threshold ordering.
- Threshold precision.
- Threshold domain.
- Equality classification policy.
- Disabled-feature threshold handling.

Preserve exact runtime threshold values.

Do not generate guessed thresholds when the original values are unavailable.

Do not recalibrate or retrain models during Phase 8.

## 7. Stable Model Identity

Use the stable SHA-256 identity scheme introduced during Phase 7.

Maintain distinct identities for:

- Original FP32 coefficients.
- Complete model configuration.
- Derived FP16 coefficient payload.
- Generated shader configuration.
- Compiled shader bytecode.

Historical process-dependent Python hash values are legacy identifiers only.

Do not claim historical identity verification based solely on coefficient shape, dtype, or DC residual.

If original model identity cannot be independently established, document the limitation and establish a new explicitly identified immutable reference baseline.

Preserve all original model files.

## 8. Hardware Readiness

Before claiming Phase 8 GPU speedups, complete or recover the corresponding Phase 4.5 through Phase 7 hardware baselines.

Recommended execution order:

1. Recover and verify frozen model packages.
2. Complete sparse model loading.
3. Execute Phase 4.5 resource-format validation.
4. Establish Phase 5 direct-load numerical references.
5. Execute applicable Phase 6 architecture benchmarks.
6. Execute applicable Phase 7 coefficient-layout benchmarks.
7. Freeze the Phase 8 reference configurations.
8. Execute Phase 8 numerical validation.
9. Execute Phase 8 performance comparisons.

Reuse existing workstation scripts.

Do not compare Phase 8 against a historical model with different coefficients, input format, thread group, or shader architecture.

## 9. Hardware-Independent Development Policy

The following work may proceed without a hardware GPU or frozen trained model files:

- Mathematical derivation.
- Algebraic classification implementation.
- Synthetic tensor generation.
- Angle-sector classification tests.
- Strength classification tests using explicitly identified synthetic thresholds.
- Coherence classification tests using explicitly identified synthetic thresholds.
- Degenerate tensor tests.
- FP32 boundary analysis.
- Shader source implementation.
- Shader compilation where DXC is available.
- Sparse-loader implementation.
- Test infrastructure.

Synthetic thresholds must never be represented as the actual trained model thresholds.

Model-specific quality and hash-distribution experiments remain blocked until the real models and thresholds are available.

Do not block hardware-independent mathematical validation on missing D3D12 hardware.

## 10. Model and Shader Freeze

Freeze the following properties before primary Phase 8 comparisons:

- Trained coefficients.
- Coefficient storage representation.
- Sparse support.
- Active tap ordering.
- Feature thresholds.
- Feature definitions.
- Gradient operator.
- Tensor window.
- Gaussian coefficients.
- Phase mapping.
- Boundary extension.
- Color reconstruction.
- Thread group configuration.
- Groupshared architecture.
- Resource formats.

The primary experimental variable is hash classification.

Do not combine hash optimization with coefficient quantization, model retraining, or thread group optimization in the same uncontrolled comparison.

## 11. Scope

### 11.1 In Scope

- Direct orientation-bin classification.
- Direct strength-bin classification.
- Direct coherence-bin classification.
- Algebraic elimination of square roots.
- Algebraic elimination of division.
- Specialization for eight angle bins.
- General angle-boundary classification where useful.
- Angle-only model specialization.
- Degenerate tensor handling.
- Floating-point boundary analysis.
- Branch and branchless classification.
- Optional boundary-safe reference fallback.
- CPU mathematical validation.
- GPU numerical validation.
- Hash mismatch analysis.
- Hardware performance evaluation.

### 11.2 Out of Scope

Do not implement:

- Model retraining.
- Feature recalibration.
- New hash dimensions for existing models.
- Coefficient normalization.
- FP16 tensor arithmetic.
- FP16 gradient arithmetic.
- FP16 filtering accumulation.
- New coefficient quantization schemes.
- Dynamic filter interpolation.
- Soft hash blending.
- Artifact suppression.
- Temporal hash hysteresis.
- Arbitrary upscaling ratios.
- New image degradation operators.

These changes would prevent isolation of the effects of hash optimization.

## 12. Implementation Sequence

Execute Phase 8 in the following order:

```text
8.0  Readiness audit and prerequisite integration

8.1  Reference feature and hash audit

8.2  Direct angle classification

8.3  Direct strength classification

8.4  Direct coherence classification

8.5  Combined algebraic hash

8.6  Angle-only specialization

8.7  Numerical boundary investigation

8.8  Branch and branchless optimization

8.9  GPU numerical and performance evaluation

8.10 Final architecture selection and Phase 9 handoff
```

Validate each individual transformation before combining it with other transformations.

## 13. Repository Structure

Extend the repository using the following proposed organization:

```text
RAISR/
├── configs/
│   └── phase8/
│       ├── classification/
│       ├── numerical_validation/
│       └── experiments/
├── src/
│   └── raisr/
│       ├── hashing/
│       │   ├── algebraic_angle.py
│       │   ├── algebraic_strength.py
│       │   ├── algebraic_coherence.py
│       │   ├── fast_hash.py
│       │   ├── degeneracy.py
│       │   └── boundary_analysis.py
│       └── evaluation/
│           ├── hash_agreement.py
│           └── hash_sensitivity.py
├── shaders/
│   ├── RAISRHash.hlsli
│   ├── RAISRFastHash.hlsli
│   ├── RAISRAngleClassification.hlsli
│   ├── RAISRStrengthClassification.hlsli
│   ├── RAISRCoherenceClassification.hlsli
│   ├── RAISRHashDegeneracy.hlsli
│   ├── RAISRHashDebug.hlsli
│   └── generated/
├── experiments/
│   └── phase8/
│       ├── run_tensor_validation.py
│       ├── run_angle_search.py
│       ├── run_strength_search.py
│       ├── run_coherence_search.py
│       ├── run_hash_agreement.py
│       ├── run_boundary_analysis.py
│       ├── run_gpu_benchmarks.py
│       └── select_hash_variants.py
├── scripts/
│   └── Run-Phase8GpuValidation.ps1
├── tests/
│   ├── unit/
│   │   └── phase8/
│   ├── integration/
│   └── gpu/
├── outputs/
│   └── phase8/
└── docs/
    ├── phase8_initial_audit.md
    ├── algebraic_hash_classification.md
    ├── fast_angle_classification.md
    ├── fast_strength_classification.md
    ├── fast_coherence_classification.md
    ├── hash_boundary_behavior.md
    ├── phase9_recommendation.md
    └── phase8_report.md
```

Reuse existing modules where appropriate.

Do not create a second incompatible feature or model representation.

## 14. Hash Variant Registry

Maintain independently selectable implementations.

| Variant | Description |
|---|---|
| H0 | Existing feature computation and hash reference |
| H1 | Direct angle-bin classification |
| H2 | Direct strength-bin classification |
| H3 | Direct coherence-bin classification |
| H4 | Combined algebraic classification |
| H5 | Specialized angle-only classification |
| H6 | Boundary-safe hybrid classification |
| H7 | Selected branch or branchless implementation |

H0 must remain available.

H1, H2, and H3 must initially change only their corresponding feature classification path.

H4 combines individually validated transformations.

H5 targets orientation-only models.

H6 is conditional and must be justified by actual numerical boundary results.

H7 identifies implementation-level optimization of the selected mathematical classification.

Use compile-time shader specialization.

Do not introduce per-pixel variant-selection branches into the primary benchmark shader.

## 15. Reference Structure Tensor

Preserve the existing structure tensor:

```text
G = [ A  B ]
    [ B  C ]
```

where:

```text
A = weighted sum of gx * gx

B = weighted sum of gx * gy

C = weighted sum of gy * gy
```

Define:

```text
trace = A + C

x = A - C

y = 2 * B

discriminant = x*x + y*y
```

The eigenvalues are:

```text
delta = sqrt(discriminant)

lambda1 = 0.5 * (trace + delta)

lambda2 = 0.5 * (trace - delta)
```

The tensor is mathematically positive semidefinite when constructed from valid nonnegative weighted gradient products.

However, FP32 accumulation and rounding may produce small deviations from ideal positive-semidefinite behavior.

Do not assume that every numerical tensor satisfies the exact real-valued identities without qualification.

## 16. Preserve Existing Feature Definitions

According to the Phase 7 handoff, the intended features are:

### Orientation

```text
theta = 0.5 * atan2(2B, A-C)
```

Wrap to:

```text
0 <= theta < pi
```

This represents the dominant gradient orientation, not the perpendicular edge tangent.

### Strength

```text
strength = lambda1
```

Do not replace strength with:

```text
sqrt(lambda1)
```

or with the tensor trace.

### Coherence

```text
coherence =
    (sqrt(lambda1) - sqrt(lambda2))
    /
    (sqrt(lambda1) + sqrt(lambda2))
```

### Hash

```text
hash =
    ((angleBin * strengthBins) + strengthBin)
    * coherenceBins
    + coherenceBin
```

Audit these definitions against the actual CPU and HLSL source.

If the source differs from the handoff document, record the discrepancy and preserve the behavior associated with the validated frozen model.

## 17. Reference Quantization Rules

Preserve the existing angle quantization:

```text
angleBin =
    min(int(theta / pi * angleBins),
        angleBins - 1)
```

For ordered strength and coherence thresholds:

```text
bin =
    number of thresholds
    for which value >= threshold
```

Equality belongs to the upper bin.

Do not silently replace `>=` with `>`.

Do not add threshold biases.

Do not adjust model thresholds to force agreement between reference and optimized implementations.

All optimized classifications must return valid bin indices.

## 18. Degeneracy Policy Audit

The Phase 7 recommendation reports:

```text
tensor_snap_rel = 1e-12

flat_epsilon = 1e-12
```

with behavior including:

```text
abs(B) <= tensor_snap_rel * trace
    -> B = 0

lambda1 <= flat_epsilon
    -> all feature values are zero

lambda2 = max(lambda2, 0)

isotropic tensor
    -> orientation is zero
```

These definitions must be audited against the actual source.

Determine:

- Whether tensor snapping occurs before or after eigenvalue calculation.
- Whether snapping affects only orientation or every feature.
- Whether isotropic detection uses exact equality or a tolerance.
- Whether a coherence denominator epsilon exists.
- Whether eigenvalue clamping affects classification.
- Whether flat tensors return hash zero directly or quantize zero-valued features.
- Whether signed zero affects the reference orientation path.
- Whether CPU and GPU implement identical policies.

Do not assume that zero-valued features always produce hash zero when thresholds can contain zero.

Preserve the actual policy.

Do not introduce additional snapping or tolerance-based hash remapping during Phase 8.

## 19. Reference Implementations

Maintain three independently identified mathematical references.

### R64 — High-Precision CPU Reference

Use FP64 to evaluate the existing mathematical feature definitions.

This reference is useful for understanding ideal classification.

### R32 — Shader-Like CPU Reference

Use FP32 inputs and explicitly documented operation ordering.

Where applicable, reproduce:

- FP32 rounding.
- Fused multiply-add behavior.
- Existing eigenvalue clamping.
- Existing tensor snapping.
- Existing threshold values.

Do not assume NumPy FP32 automatically reproduces GPU transcendental instruction behavior exactly.

### R-GPU — Existing GPU Hash

Use the original H0 shader.

This is the primary GPU implementation regression reference.

Distinguish:

```text
Mathematical equivalence

FP32 implementation equivalence

Actual hardware hash equivalence
```

These are not interchangeable.

## 20. H1 — Direct Angle Classification

The reference orientation is:

```text
theta = 0.5 * atan2(y, x)
```

where:

```text
x = A - C

y = 2 * B
```

After wrapping the orientation into `[0, pi)`, the corresponding doubled angle belongs to `[0, 2*pi)`.

For eight angle bins, each doubled-angle sector has width:

```text
2*pi / 8 = pi/4
```

Therefore, classification can be performed directly using:

- The sign of `x`.
- The sign of `y`.
- The relative magnitude of `abs(x)` and `abs(y)`.

No continuous angle needs to be calculated.

## 21. Eight-Sector Classification

Implement a dedicated eight-sector classifier.

The ideal doubled-angle bin mapping is:

| Bin | Doubled Angle Range |
|---|---|
| 0 | [0°, 45°) |
| 1 | [45°, 90°) |
| 2 | [90°, 135°) |
| 3 | [135°, 180°) |
| 4 | [180°, 225°) |
| 5 | [225°, 270°) |
| 6 | [270°, 315°) |
| 7 | [315°, 360°) |

For an exactly degenerate direction:

```text
x = 0
y = 0
```

return the reference isotropic orientation bin.

The following HLSL implementation illustrates the ideal sector classification after the existing degeneracy and snapping policy has been applied:

```hlsl
uint ClassifyAngle8(float x, float y)
{
    if (x == 0.0f && y == 0.0f)
    {
        return 0u;
    }

    if (y >= 0.0f)
    {
        if (x > 0.0f)
        {
            return (y < x) ? 0u : 1u;
        }

        if (y > 0.0f)
        {
            return (y > -x) ? 2u : 3u;
        }

        // Negative X axis.
        return 4u;
    }

    if (x < 0.0f)
    {
        return (-y < -x) ? 4u : 5u;
    }

    return (-y > x) ? 6u : 7u;
}
```

This example implements the mathematical half-open sector convention.

It is not a guarantee of bitwise agreement with the historical `atan2` implementation at floating-point boundaries.

Validate it against the actual orientation wrapping, snapping, and degeneracy policy.

## 22. Angle Boundary Tests

Explicitly validate the eight sector boundaries.

| x | y | Ideal Bin |
|---:|---:|---:|
| 1 | 0 | 0 |
| 1 | 1 | 1 |
| 0 | 1 | 2 |
| -1 | 1 | 3 |
| -1 | 0 | 4 |
| -1 | -1 | 5 |
| 0 | -1 | 6 |
| 1 | -1 | 7 |
| 0 | 0 | Reference isotropic policy |

For every boundary:

- Test exactly on the boundary.
- Test immediately below the boundary.
- Test immediately above the boundary.
- Test multiple magnitudes.
- Test signed zero.
- Test FP32 neighboring representable values.

Include valid structure tensors corresponding to these direction vectors.

Do not validate only unit vectors or ordinary random angles.

## 23. General Angle Classification

Eight angle bins are mandatory because all retained adaptive models currently use eight orientations.

Optionally support other existing model configurations using precomputed sector boundaries.

For `N` angle bins:

```text
boundaryAngle[k] = 2*pi*k/N
```

Generate corresponding boundary vectors:

```text
boundary[k] =
    (cos(boundaryAngle[k]),
     sin(boundaryAngle[k]))
```

Classify direction using quadrant-aware cross-product comparisons.

A boundary cross product is:

```text
cross(boundary, direction) =
    boundary.x * direction.y
    -
    boundary.y * direction.x
```

Handle circular ordering explicitly.

A single cross-product sign is not sufficient to classify arbitrary directions across the complete circle.

Preserve half-open interval semantics.

Do not call trigonometric functions per output pixel merely to generate boundary constants.

Generate constants offline.

Prioritize the dedicated eight-bin implementation over a general-purpose implementation.

## 24. H2 — Direct Strength Classification

The reference strength is:

```text
lambda1 =
    0.5 * (trace + sqrt(discriminant))
```

For a threshold `s`, the classification condition is:

```text
lambda1 >= s
```

Rearrange:

```text
sqrt(discriminant) >= 2*s - trace
```

Define:

```text
k = 2*s - trace
```

If:

```text
k <= 0
```

the condition is true for a valid nonnegative discriminant.

Otherwise:

```text
discriminant >= k*k
```

This removes the square root from strength classification.

## 25. Strength Threshold Implementation

Implement the following conceptual classification:

```hlsl
bool StrengthAtLeast(
    float trace,
    float discriminant,
    float threshold)
{
    float k =
        2.0f * threshold - trace;

    return
        (k <= 0.0f)
        ||
        (discriminant >= k * k);
}
```

For multiple thresholds:

```hlsl
uint ClassifyStrength(
    float trace,
    float discriminant)
{
    uint bin = 0u;

    [unroll]
    for (uint i = 0;
         i < RAISR_STRENGTH_BINS - 1;
         ++i)
    {
        bin += StrengthAtLeast(
            trace,
            discriminant,
            RAISR_STRENGTH_THRESHOLDS[i])
            ? 1u : 0u;
    }

    return bin;
}
```

Adapt the implementation to actual shader configuration conventions.

If strength has only one bin, return zero without evaluating strength thresholds.

Do not calculate an eigenvalue solely to obtain an always-zero strength bin.

## 26. Strict Versus Inclusive Strength Comparisons

The flat-tensor condition reported by the handoff is:

```text
lambda1 <= flat_epsilon
```

Its complement is:

```text
lambda1 > flat_epsilon
```

This is a strict comparison.

Do not implement it using the same inclusive `StrengthAtLeast()` helper without accounting for equality.

For a mathematically valid nonnegative discriminant:

```hlsl
bool StrengthGreaterThan(
    float trace,
    float discriminant,
    float threshold)
{
    float k =
        2.0f * threshold - trace;

    if (k < 0.0f)
    {
        return true;
    }

    return discriminant > k * k;
}
```

This distinction is mandatory.

Validate equality at the flat threshold independently from equality at ordinary strength-bin thresholds.

Preserve the original order of snapping, flat detection, and feature quantization.

## 27. Strength Numerical Robustness

The algebraic comparison is mathematically equivalent under its stated assumptions.

FP32 implementation can nevertheless introduce differences due to:

- Cancellation in `2*s - trace`.
- Discriminant rounding.
- Multiplication rounding.
- Overflow.
- Underflow.
- Fused multiply-add differences.
- Reference eigenvalue rounding.

Evaluate these issues over the supported tensor range.

Do not square unbounded values without verifying numerical safety.

If the supported image range and actual gradient normalization establish a safe numerical range, document that bound.

For out-of-contract tensors, use an explicitly defined rejection or reference fallback policy.

Do not silently clamp valid tensor values solely to make the algebraic classifier pass tests.

## 28. H3 — Direct Coherence Classification

The reference coherence is:

```text
c =
    (sqrt(lambda1) - sqrt(lambda2))
    /
    (sqrt(lambda1) + sqrt(lambda2))
```

For a non-flat positive-semidefinite tensor, define:

```text
r =
    (lambda1 - lambda2)
    /
    (lambda1 + lambda2)
```

The relationship is:

```text
r = 2*c / (1 + c*c)
```

Let `tau` be a coherence threshold satisfying:

```text
0 <= tau <= 1
```

Then:

```text
c >= tau
```

is equivalent to:

```text
sqrt(discriminant) / trace
    >=
2*tau / (1 + tau*tau)
```

For positive trace, both sides are nonnegative.

Squaring gives:

```text
discriminant >=
    K[tau] * trace * trace
```

where:

```text
K[tau] =
    (2*tau / (1 + tau*tau))^2
```

Generate `K[tau]` offline from the actual model threshold.

The runtime classification can then avoid coherence square roots and division.

## 29. Coherence Threshold Generation

Generate transformed thresholds during model specialization.

Conceptual Python implementation:

```python
def transform_coherence_threshold(threshold):
    tau = float(threshold)

    if not 0.0 <= tau <= 1.0:
        raise ValueError(
            "Invalid coherence threshold"
        )

    ratio = (
        2.0 * tau
        /
        (1.0 + tau * tau)
    )

    return ratio * ratio
```

The production generator must:

1. Read the effective runtime threshold.
2. Preserve its source precision.
3. Calculate the transformed constant using documented precision.
4. Round to the intended shader representation.
5. Serialize both the original and transformed threshold.
6. Include both values in the shader specialization identity.

Do not use manually chosen transformed thresholds.

Do not substitute the coherence definition:

```text
(lambda1 - lambda2) / (lambda1 + lambda2)
```

without transforming the original threshold.

That quantity is not numerically identical to the trained coherence feature.

## 30. Coherence Threshold Implementation

Illustrative HLSL:

```hlsl
bool CoherenceAtLeast(
    float trace,
    float discriminant,
    float transformedThreshold)
{
    return discriminant >=
        transformedThreshold
        * trace
        * trace;
}
```

For multiple thresholds:

```hlsl
uint ClassifyCoherence(
    float trace,
    float discriminant)
{
    uint bin = 0u;

    [unroll]
    for (uint i = 0;
         i < RAISR_COHERENCE_BINS - 1;
         ++i)
    {
        bin += CoherenceAtLeast(
            trace,
            discriminant,
            RAISR_COHERENCE_THRESHOLDS_K[i])
            ? 1u : 0u;
    }

    return bin;
}
```

This path is eligible only when the assumptions of the algebraic transformation are satisfied.

Flat tensors, invalid numerical tensors, and existing special-case policies must be handled separately.

## 31. Eigenvalue Clamping and Coherence

The existing reference clamps the second eigenvalue to a nonnegative value.

For a mathematically positive-semidefinite tensor:

```text
discriminant <= trace*trace
```

However, FP32 rounding may produce:

```text
discriminant > trace*trace
```

This corresponds to a negative computed second eigenvalue before clamping.

Inspect the actual reference behavior.

For example, a non-flat tensor whose reference second eigenvalue is clamped to zero may produce coherence one, subject to its exact denominator and degeneracy policy.

Do not assume the ordinary algebraic inequality reproduces every such case.

Implement and validate the required special-case behavior.

Test:

- Exact rank-one tensors.
- Nearly rank-one tensors.
- Slightly negative computed eigenvalues.
- Repeated eigenvalues.
- Flat tensors.
- Extremely low-energy tensors.
- Thresholds exactly zero or one.

If the existing reference includes an additive denominator epsilon, the ordinary algebraic transformation is not automatically equivalent.

Derive the applicable modified condition or retain the reference path.

Do not remove numerical safeguards without justification.

## 32. H4 — Combined Algebraic Hash

Combine H1, H2, and H3 only after their individual validation results are available.

The intended architecture is:

```text
Input structure tensor

Preserved degeneracy policy

Trace and direction calculation

Discriminant calculation

Direct angle-bin classification

Direct strength-bin classification

Direct coherence-bin classification

Combined integer hash
```

Conceptual implementation:

```hlsl
uint ComputeAlgebraicHash(
    float A,
    float B,
    float C)
{
    // Apply the audited reference tensor
    // and degeneracy policy.

    float trace = A + C;

    float x = A - C;
    float y = 2.0f * B;

    float discriminant =
        x * x + y * y;

    // Resolve flat and isotropic behavior.

    uint angleBin =
        ClassifyAngle8(x, y);

    uint strengthBin =
        ClassifyStrength(
            trace,
            discriminant);

    uint coherenceBin =
        ClassifyCoherence(
            trace,
            discriminant);

    return
        ((angleBin * RAISR_STRENGTH_BINS)
            + strengthBin)
            * RAISR_COHERENCE_BINS
            + coherenceBin;
}
```

This is a structural example.

The final implementation must include the actual audited special-case handling.

Do not deploy the example as a complete implementation without validating those cases.

## 33. Common Subexpression Reuse

In the combined path, compute reusable tensor quantities once.

Potential shared quantities include:

```text
trace

traceSquared

x

y

discriminant
```

Reuse the discriminant for:

- Flat detection.
- Strength threshold classification.
- Coherence threshold classification.

Reuse the direction vector for angle classification.

Avoid recomputing the discriminant independently for each threshold.

Do not change numerical precision or operation ordering unnecessarily.

Where FMA changes rounding behavior, validate the resulting classifications.

## 34. H5 — Specialized Angle-Only Classification

J7 has:

```text
Angle bins:     8

Strength bins:  1

Coherence bins: 1
```

The hash is therefore:

```text
hash = angleBin
```

Implement a dedicated angle-only path.

The target architecture is:

```text
Structure tensor

Required reference degeneracy policy

Direction vector

Eight-sector classification

Hash index
```

Do not compute:

- Strength bins.
- Coherence bins.
- Continuous orientation.
- Coherence square roots.
- Coherence division.
- Unused eigenvalues.

If the reference flat or isotropic policy requires an eigenvalue-related decision, use the validated algebraic predicate where possible.

Do not remove required degeneracy checks merely because the model does not use strength.

The ideal J7 implementation should contain no transcendental function calls in the hash stage.

Confirm this using DXIL inspection.

## 35. Non-Adaptive Model Behavior

J9 and J10 must continue to bypass adaptive feature extraction entirely.

Their hash remains:

```text
hash = 0
```

Do not introduce:

- Gradient calculation.
- Tensor calculation.
- Angle classification.
- Strength classification.
- Coherence classification.
- Boundary fallback logic.

Phase 8 must not regress these models.

Retain them as non-adaptive performance references.

## 36. Numerical Boundary Analysis

A mathematically equivalent classifier is not necessarily bitwise equivalent to the existing FP32 feature pipeline.

For example:

```text
Reference:

Compute atan2

Multiply by 0.5

Wrap orientation

Divide by pi

Multiply by angle-bin count

Convert to integer
```

and:

```text
Optimized:

Compare tensor direction against sector boundaries
```

can disagree near exact sector boundaries because the intermediate rounding operations are different.

This behavior must be investigated explicitly.

Do not classify every mismatch as an algorithmic error.

Do not classify every mismatch near a boundary as acceptable without evidence.

## 37. Boundary Margin Metrics

Record classification margins for every observed mismatch.

### Angle Margin

For eight-sector classification, relevant decision surfaces include:

```text
x = 0

y = 0

abs(x) = abs(y)
```

Use a scale-aware distance to the nearest applicable decision boundary.

Account for the flat and isotropic policies.

### Strength Margin

For each threshold:

```text
k = 2*s - trace
```

When `k` is positive:

```text
margin =
    discriminant - k*k
```

Record the sign and magnitude.

Also record the original eigenvalue-to-threshold difference.

### Coherence Margin

For every transformed threshold:

```text
margin =
    discriminant - K*trace*trace
```

Record both algebraic and reference feature margins.

Use FP64 diagnostics to distinguish mathematical boundary cases from FP32 arithmetic effects.

## 38. Mismatch Classification

Classify discrepancies into:

```text
EXACT_MATCH

HISTORICAL_REFERENCE_BOUNDARY_DIFFERENCE

NEW_FLOATING_POINT_BOUNDARY_DIFFERENCE

DEGENERACY_POLICY_DIFFERENCE

THRESHOLD_CONFIGURATION_ERROR

INVALID_TENSOR_HANDLING_ERROR

ANGLE_CLASSIFICATION_ERROR

STRENGTH_CLASSIFICATION_ERROR

COHERENCE_CLASSIFICATION_ERROR

UNEXPLAINED_MISMATCH
```

Every mismatch class must have a reproducible example.

Unexplained mismatches must not be hidden inside aggregate agreement percentages.

Require exact classification agreement outside the documented numerical boundary region for supported tensors.

The boundary region must be justified by numerical analysis, not expanded arbitrarily until tests pass.

## 39. Historical Hash Agreement

The Phase 3 reference reported approximately:

```text
Adversarial fixture:
    99.803% CPU/GPU hash agreement

Representative synthetic dataset:
    99.9971% CPU/GPU hash agreement
```

Preserve these historical observations.

The exact current agreement rate must be reproduced using the actual model, shader, thresholds, and fixture.

Do not assume that these historical percentages apply unchanged to newly trained models.

Do not establish Phase 8 acceptance solely as:

```text
hash agreement >= 99.80%
```

A new optimized shader can match the same aggregate percentage while introducing mismatches at entirely different pixels.

Compare mismatch locations and reconstruction impact.

Maintain separate comparisons:

```text
R64 versus R32

R64 versus H0 GPU

H0 GPU versus optimized GPU

R64 versus optimized GPU
```

An optimized shader may agree more closely with the mathematical reference while differing from historical GPU behavior at exact boundaries.

Such a change requires explicit evaluation rather than automatic acceptance or rejection.

## 40. H6 — Boundary-Safe Hybrid Classification

Implement a hybrid variant only if numerical investigation demonstrates a need.

The normal path uses algebraic classification.

For numerically uncertain decisions, evaluate the original reference classification for the affected feature or complete hash.

Conceptual architecture:

```hlsl
uint ComputeHybridHash(Tensor tensor)
{
    ClassificationResult result =
        ComputeAlgebraicClassification(
            tensor);

    if (result.requiresReferenceFallback)
    {
        return ComputeReferenceHash(
            tensor);
    }

    return result.hash;
}
```

This is an experimental implementation strategy.

Do not introduce an arbitrary fixed epsilon without analyzing tensor scale and floating-point rounding.

The fallback region must be established using:

- Actual arithmetic precision.
- Error-bound analysis where practical.
- Existing numerical behavior.
- Development validation.
- Explicit boundary fixtures.

Freeze the fallback policy before independent confirmation.

## 41. Hybrid Fallback Cost

For H6, report:

- Number of fallback pixels.
- Fraction of fallback pixels.
- Fallback count by feature.
- Fallback count by tensor magnitude.
- Fallback count by image.
- Spatial distribution of fallback pixels.
- Fraction of thread groups containing fallback pixels.
- GPU execution time.
- Remaining hash mismatches.

A low per-pixel fallback rate does not necessarily imply low GPU overhead.

A small number of fallback lanes may introduce divergent execution in many waves.

Evaluate the actual complete shader cost.

Do not describe H6 as fully transcendental-free.

If H4 provides acceptable numerical behavior without fallback, prefer the simpler implementation when supported by measurements.

## 42. H7 — Branch and Branchless Optimization

Evaluate alternative implementations of the same validated classification.

Candidate strategies:

### B0 — Nested Branches

Use straightforward quadrant and threshold branches.

This is the readable reference implementation.

### B1 — Predicated Selection

Express bin decisions using comparisons and conditional selection.

### B2 — Bitwise Classification

Derive angle-sector indices from sign and magnitude-comparison flags.

### B3 — Specialized Threshold Counting

For the known strength and coherence dimensions, use compile-time unrolled threshold comparisons.

### B4 — Early Threshold Termination

Investigate ordered-threshold early exits where appropriate.

Preserve classification semantics for every variant.

Do not assume that source-level branchless code becomes branchless machine code.

Inspect DXIL and measure actual hardware performance.

## 43. Angle Classification Lookup Tables

A small lookup table may map sign and comparison flags to an angle bin.

Investigate only if it produces simpler generated code.

Potential inputs include:

```text
sign(x)

sign(y)

abs(x) > abs(y)

abs(x) == abs(y)
```

Handle axis-aligned directions and signed zero correctly.

Do not introduce a large sampled angular approximation table.

The primary eight-sector classifier requires no texture lookup.

Any lookup-table implementation must preserve the validated half-open sector convention.

## 44. Shader Configuration

Extend the existing shader specialization configuration.

Illustrative definitions:

```hlsl
#define RAISR_HASH_VARIANT           4

#define RAISR_ANGLE_BINS             8
#define RAISR_STRENGTH_BINS          3
#define RAISR_COHERENCE_BINS         2

#define RAISR_FAST_ANGLE             1
#define RAISR_FAST_STRENGTH          1
#define RAISR_FAST_COHERENCE         1

#define RAISR_HASH_BOUNDARY_FALLBACK 0
```

Generate transformed threshold constants from actual model metadata.

Do not hardcode threshold values shared across incompatible models.

The specialization key must include:

- Hash variant.
- Feature dimensions.
- Original thresholds.
- Transformed thresholds.
- Degeneracy policy.
- Boundary fallback policy.
- Model identity.
- Coefficient representation.
- Phase 6 architecture.
- Thread group dimensions.
- Compiler flags.
- Shader source fingerprint.

Do not reuse an incompatible cached pipeline.

## 45. Runtime Integration

Allow independent selection of:

- Model.
- Shared-memory architecture.
- Coefficient representation.
- Hash classification variant.
- Thread group dimensions.
- Texture formats.
- Benchmark timing mode.

Illustrative configuration:

```toml
[[workloads]]
name = "j3_algebraic_hash"

model = "outputs/phase5/models/j3"

hash_variant = "algebraic"

shader_variant = "shared_gradient_products"

weight_layout = "packed_fp16"

group_size_x = 8
group_size_y = 8

input_width = 1920
input_height = 1080
```

The shader architecture, coefficient layout, and group size above are examples only.

Use actual validated Phase 6 and Phase 7 selections.

Do not treat these illustrative values as established optimal configurations.

## 46. CPU Algebraic Reference

Implement scalar CPU reference functions for:

```text
classify_angle8

classify_strength

classify_coherence

classify_fast_hash
```

Implement separate precision modes where appropriate:

- FP64 mathematical classification.
- FP32 shader-oriented classification.

Reuse the existing model metadata and feature definitions.

The CPU implementation must support direct classification from supplied tensor values without requiring image reconstruction.

This permits mathematical testing independently of datasets and trained coefficients.

## 47. Synthetic Tensor Generation

Generate valid positive-semidefinite tensors from controlled eigenvalues and orientation.

For eigenvalues:

```text
lambda1 >= lambda2 >= 0
```

and orientation `theta`, construct:

```text
A =
    lambda1*cos(theta)^2
    +
    lambda2*sin(theta)^2

B =
    (lambda1-lambda2)
    *sin(theta)
    *cos(theta)

C =
    lambda1*sin(theta)^2
    +
    lambda2*cos(theta)^2
```

Use these tensors to control:

- Orientation.
- Strength.
- Coherence.
- Tensor magnitude.
- Eigenvalue ratio.
- Distance to classification boundaries.

Generate in FP64 and convert to FP32 explicitly.

Evaluate the actual rounded tensor values rather than assuming the requested mathematical features remain exact after conversion.

## 48. Direct Tensor Test Matrix

Generate deterministic cases covering:

- Zero tensors.
- Isotropic tensors.
- Rank-one tensors.
- Nearly isotropic tensors.
- Nearly rank-one tensors.
- Horizontal orientations.
- Vertical orientations.
- Diagonal orientations.
- All eight angle boundaries.
- All strength thresholds.
- All coherence thresholds.
- Flat epsilon boundaries.
- Tensor-snap boundaries.
- Signed-zero cases.
- Small negative eigenvalues caused by numerical rounding.

Use dense boundary-focused sampling in addition to random tensor generation.

Random testing alone is insufficient to validate discrete classifiers.

## 49. Threshold Boundary Fixtures

For every actual model threshold, generate values:

```text
Immediately below the threshold

Exactly at the threshold

Immediately above the threshold
```

Use adjacent representable FP32 values where appropriate.

For example:

```python
below = np.nextafter(
    threshold,
    np.float32(-np.inf),
)

above = np.nextafter(
    threshold,
    np.float32(np.inf),
)
```

Construct compatible tensors.

Verify the classification against both the mathematical and shader-like references.

Include threshold values at:

```text
0

1

flat_epsilon
```

where applicable.

Do not overwrite actual model thresholds with artificial test thresholds.

Synthetic thresholds belong only to mathematical test configurations.

## 50. Randomized Tensor Validation

Execute a large deterministic randomized validation suite.

Proposed initial scale:

```text
Smoke:
    10,000 tensors

Development:
    1,000,000 tensors

Extended:
    10,000,000 tensors
```

These counts are proposed engineering defaults.

Use vectorized and chunked execution where practical.

Include:

- Uniform orientation distributions.
- Logarithmic tensor-magnitude distributions.
- Different eigenvalue ratios.
- Boundary-enriched sampling.
- Actual tensor distributions captured from image workloads when available.

Record random seeds and generation parameters.

Do not report random test counts as image-quality evidence.

## 51. Mathematical Property Tests

Validate appropriate mathematical properties for nondegenerate tensors away from numerical boundaries.

### Positive Scale Invariance

For positive `k`:

```text
G' = k * G
```

Angle and coherence should remain unchanged under the mathematical definitions.

Strength scales by `k`.

Account for absolute flat thresholds, underflow, overflow, and other numerical special cases.

### Isotropic Addition

For nonnegative `k`:

```text
G' = G + k*I
```

The principal orientation remains unchanged for nondegenerate tensors.

Strength increases by `k`.

Coherence generally decreases for anisotropic tensors.

### Rotation

Rotate the tensor through known angles.

Verify corresponding angle-bin transformations away from quantization boundaries.

### Reflection

Reflect tensor orientation.

Verify the corresponding angle-sector mapping.

Do not assume exact bin permutations at half-open quantization boundaries without explicit tests.

## 52. Tensor Range and Numerical Safety

Analyze the actual tensor range produced by the supported SDR input pipeline.

Record:

- Maximum absolute gradient.
- Maximum trace.
- Maximum discriminant.
- Minimum nonzero trace.
- Minimum nonzero discriminant.
- Frequency of subnormal intermediate values.
- Frequency of invalid numerical tensors.

Determine whether unscaled squared comparisons are safe within the documented input domain.

If a scaled comparison is required, implement it as a separate variant.

Do not introduce unnecessary division merely to protect against tensor ranges that cannot occur under the supported input contract.

At the same time, do not silently accept arithmetic overflow or invalid tensor values.

## 53. GPU Tensor-Only Diagnostic Shader

Implement a diagnostic compute shader that accepts supplied structure tensors.

Example input:

```hlsl
StructuredBuffer<float3> InputTensors;
```

Each element contains:

```text
A

B

C
```

Write output containing:

- Angle bin.
- Strength bin.
- Coherence bin.
- Combined hash.
- Degeneracy flags.
- Fallback flags where applicable.

Execute H0 and optimized variants on exactly the same supplied tensor values.

This isolates hash classification from:

- Input texture sampling.
- Gradient calculation.
- Tensor aggregation.
- Filter coefficient access.
- Output image reconstruction.

Compare against matching CPU references.

Do not use tensor-only timings as complete RAISR reconstruction timings.

## 54. Shader Numerical Validation

Validate each HLSL classifier separately.

Required checks:

```text
H0 versus H1:
    Angle classification

H0 versus H2:
    Strength classification

H0 versus H3:
    Coherence classification

H0 versus H4:
    Complete hash

H0 versus H5:
    Angle-only hash

H0 versus H6:
    Boundary-safe classification
```

For individual feature experiments, compare unchanged features as well.

A compiler configuration change can affect mathematical operations outside the intended optimized path.

Investigate unexpected changes.

## 55. Full Image Hash Agreement

Use actual model-specific CPU and GPU image fixtures.

Evaluate:

- Input luminance.
- Gradient values.
- Tensor components.
- Angle bins.
- Strength bins.
- Coherence bins.
- Complete hash maps.

Phase 8 must preserve the input tensor for the primary controlled comparison.

Do not simultaneously change tensor aggregation order.

For each image, report:

```text
lr_pixel_count

angle_match_count

strength_match_count

coherence_match_count

complete_hash_match_count

reference_boundary_mismatch_count

new_boundary_mismatch_count

unexplained_mismatch_count

fallback_count
```

Use per-pixel comparisons.

Hash histogram equality is insufficient.

## 56. Hash Confusion Matrices

Generate confusion matrices for each feature.

For the complete hash:

```text
rows:
    Reference hash

columns:
    Optimized hash
```

Generate:

- Angle confusion matrix.
- Strength confusion matrix.
- Coherence confusion matrix.
- Complete hash confusion matrix.

Identify whether mismatches occur primarily between neighboring bins.

For angle bins, account for circular adjacency:

```text
Bin 0 and bin 7 are adjacent
```

Do not automatically classify adjacent-bin mismatches as harmless.

Their corresponding trained filters can produce different reconstruction results.

## 57. Hash Occupancy Analysis

Complete or reuse the previously planned runtime hash occupancy export.

For each model and variant, record:

- Per-pixel hash map.
- Hash counts.
- Hash fractions.
- Angle-bin distribution.
- Strength-bin distribution.
- Coherence-bin distribution.
- Number of occupied buckets.

Verify that:

```text
sum(hash_counts) =
    input_width * input_height
```

Perform diagnostic readback outside timed benchmark intervals.

Use occupancy differences to understand classification changes.

Do not replace per-pixel agreement analysis with occupancy statistics.

## 58. Reconstruction Impact of Hash Differences

For every mismatched LR pixel, compare reconstruction using:

```text
Reference hash and original selected coefficients

Optimized hash and original selected coefficients
```

Use identical input samples.

Measure:

- Raw luma difference.
- Maximum per-phase difference.
- Final RGB difference.
- Local edge error.
- Overshoot and undershoot.
- Block-boundary error.

Record the corresponding:

- Reference hash.
- Optimized hash.
- Tensor values.
- Feature values.
- Threshold distances.
- Selected filter coefficients.

This determines whether a small number of hash differences causes visible reconstruction artifacts.

Do not infer reconstruction impact solely from the mismatch rate.

## 59. Complete Reconstruction Quality Evaluation

For every retained model, compare the selected optimized hash against its matching H0 reconstruction.

Measure:

- Luma PSNR against HR ground truth.
- RGB PSNR against HR ground truth.
- Luma SSIM.
- RGB SSIM.
- Reconstruction-to-reconstruction PSNR.
- Mean absolute reconstruction difference.
- Maximum raw luma difference.
- Maximum final RGB difference.
- Per-phase reconstruction difference.
- Worst-image quality regression.
- Edge preservation.
- Overshoot and undershoot.
- Periodic 2×2 residual energy.
- Block-boundary error.

Use the same coefficient representation for both shaders.

Do not attribute FP16 coefficient error to hash optimization.

If packed FP16 and FP32 are both evaluated, maintain separate matched comparison series.

## 60. Image Workloads

Reuse existing Phase 5 through Phase 7 evaluation fixtures.

Required workload categories:

- Flat fields.
- Horizontal gradients.
- Vertical gradients.
- Diagonal gradients.
- Slanted edges.
- Checkerboards.
- Siemens stars.
- Zone plates.
- Thin lines.
- Impulses.
- Repeating textures.
- Random noise.
- High-contrast geometry.
- Low-contrast geometry.
- Mixed synthetic scenes.
- Saturated colors.

Include natural-image and rendered-image workloads where available.

Use explicitly identified development and independent confirmation splits.

Do not describe synthetic-only results as production quality approval.

## 61. Orientation Boundary Stress Tests

Generate slanted edges and oriented textures across the complete orientation domain.

Focus additional samples near trained angle-bin boundaries.

Evaluate:

- Exact nominal boundary angles.
- Small positive orientation perturbations.
- Small negative orientation perturbations.
- Multiple contrast levels.
- Multiple subpixel positions.
- Multiple edge widths.
- Multiple image resolutions.

Remember that the geometric edge orientation is perpendicular to the gradient orientation.

Generate fixtures according to the actual trained orientation convention.

Report:

- Reference angle bin.
- Optimized angle bin.
- Mismatch location.
- Reconstruction difference.
- Sensitivity to small changes.

Do not introduce temporal stabilization or hash hysteresis during this phase.

## 62. Small-Perturbation Stability

Compare reference and optimized classifiers under small input changes.

Examples:

- Small normalized luminance perturbations.
- Small contrast changes.
- Small edge-position changes.
- Small tensor perturbations.
- One-code-value SDR changes where appropriate.

Measure:

```text
Reference hash transition rate

Optimized hash transition rate

Difference in transition locations

Resulting reconstruction variation
```

The objective is to detect unintended numerical instability introduced by optimization.

This is a static sensitivity experiment.

Do not describe it as temporal reconstruction validation.

Temporal stability remains a later project phase.

## 63. Numerical Acceptance Policy

Freeze the final acceptance criteria before independent confirmation.

Separate the following categories.

### Mathematical Correctness

Require correct classification for supported nondegenerate tensors away from documented numerical boundaries.

Require the ideal mathematical half-open interval behavior in the mathematical reference tests.

### Implementation Correctness

Require:

- Valid hash indices.
- Preserved feature definitions.
- Preserved thresholds.
- Preserved tensor values.
- Preserved degeneracy policy.
- No unexplained mismatches.
- No invalid numerical outputs.

### Practical Reconstruction Quality

Initial proposed engineering targets relative to H0:

| Metric | Preferred Target |
|---|---:|
| Mean luma PSNR loss | ≤ 0.001 dB |
| Mean SSIM loss | ≤ 0.0001 |
| Worst-image PSNR loss | ≤ 0.01 dB |
| Unexplained hash mismatches | 0 |
| Out-of-range hash indices | 0 |

These are proposed targets, not previously established project guarantees.

Also establish localized reconstruction-error and artifact limits.

A variant that satisfies aggregate PSNR but introduces unacceptable localized artifacts must not be selected.

Do not relax acceptance criteria after observing independent confirmation failures.

## 64. Hash Agreement Acceptance

For ordinary representative workloads, target complete hash agreement with H0 wherever practical.

For mathematically valid but numerically ambiguous boundary cases:

- Identify the affected pixels.
- Confirm proximity to the relevant threshold.
- Evaluate against R64 and R32.
- Measure reconstruction impact.
- Apply the previously frozen acceptance policy.

A mismatch-rate target alone is insufficient.

Preserve historical adversarial discrepancies in regression reports.

If a mathematically correct algebraic implementation reduces historical CPU/GPU discrepancies, report that improvement separately from H0 equivalence.

Do not claim exact equivalence when the measured hash maps differ.

## 65. Statistical Quality Evaluation

Use paired per-image comparisons.

Proposed final evaluation:

```text
Bootstrap iterations:
    10,000

Confidence level:
    95%

Seed:
    Configurable
```

Report:

- Mean PSNR difference.
- Mean SSIM difference.
- Paired confidence intervals.
- Worst-image regression.
- Regression frequency.
- Hash mismatch distribution.
- Artifact regression frequency.

Use source-group resampling where images are related.

Do not treat millions of individual pixels as independent image-level observations.

## 66. GPU Benchmark Contract

Use the frozen benchmark contract established during earlier phases.

Keep identical:

- GPU adapter.
- Driver.
- Model identity.
- Coefficient payload.
- Coefficient representation.
- Phase 6 architecture.
- Thread group configuration.
- Input and output resource formats.
- Input workload.
- Resource reuse policy.
- Queue type.
- Timing boundaries.
- Barrier policy.
- Compiler settings where applicable.

The primary variable is hash classification.

Maintain separate timing series for:

```text
DispatchOnly

CompleteGpuWorkload
```

Do not mix the two measurement scopes.

## 67. Primary Benchmark Resolution

Use:

```text
LR input:
    1920 × 1080

HR output:
    3840 × 2160

Scale:
    2×
```

Derive dispatch dimensions from the selected thread group.

For an 8×8 LR thread group:

```text
Dispatch:
    240 × 135 × 1
```

Use the actual selected group size if it differs.

Additional resolution workloads:

```text
640 × 360   -> 1280 × 720

960 × 540   -> 1920 × 1080

1280 × 720  -> 2560 × 1440

1920 × 1080 -> 3840 × 2160
```

## 68. Required Hardware Benchmark Matrix

Use staged comparisons.

### Stage A — Reference

```text
J0 / H0

J3 / H0

J7 / H0
```

### Stage B — Individual Transformations

```text
J0 / H1

J0 / H2

J0 / H3
```

Repeat selected experiments for J3.

Keep other feature computations unchanged.

### Stage C — Combined Algebraic Classification

```text
J0 / H4

J3 / H4
```

### Stage D — Angle-Only Specialization

```text
J7 / H0

J7 / H5
```

### Stage E — Boundary-Safe Hybrid

Execute H6 only if justified by numerical findings.

### Stage F — Branch Optimization

Compare promising branch and predicated implementations.

### Stage G — Final Confirmation

Execute the full benchmark protocol for all selected configurations.

Retain J9 and J10 as unchanged non-adaptive references.

Do not perform an unnecessary full Cartesian product of earlier phase variants.

## 69. Hash-Only Diagnostic Benchmark

Implement a diagnostic workload that measures tensor classification independently.

Possible output:

```text
One integer hash per input tensor
```

Compare H0 and optimized implementations using identical tensor inputs and output storage.

Prevent dead-code elimination.

Record actual diagnostic dispatch time.

However, hash-only performance is affected by its own input and output memory traffic.

Do not subtract hash-only timing from complete RAISR timing and describe the result as an exact cost breakdown.

Use it only as supporting diagnostic evidence.

## 70. Full Reconstruction Benchmark

The primary practical benchmark must execute complete RAISR reconstruction.

Include:

- Input sampling.
- Gradient calculation.
- Tensor aggregation.
- Hash classification.
- Coefficient loading.
- Polyphase filtering.
- Chrominance reconstruction.
- Final RGB conversion.
- Output storage.

The selected Phase 8 hash must be used in the real reconstruction shader.

Do not select a faster diagnostic classifier that does not improve the complete workload unless a separate documented objective justifies it.

## 71. Benchmark Repetitions

Preserve the frozen benchmark contract.

If earlier defaults remain applicable:

```text
Warm-up dispatches:
    100

Measured dispatches:
    500

Independent repetitions:
    3
```

use them for final comparisons.

Interleave variant execution order.

Record actual independent-run variability.

For screening experiments, shorter runs may be used if clearly identified.

Rebenchmark finalists using the complete protocol.

## 72. Performance Metrics

Report:

- Minimum GPU time.
- Maximum GPU time.
- Median GPU time.
- Mean GPU time.
- Standard deviation.
- p1.
- p95.
- p99.
- Independent-run variability.
- Output megapixels per second.
- Speedup relative to H0.
- Relative execution-time reduction.
- Fallback fraction where applicable.

Calculate:

```text
Speedup =
    H0_time / optimized_time
```

and:

```text
TimeReduction =
    1 - optimized_time / H0_time
```

Do not report speedup using unmatched models or resource formats.

Do not classify timing differences smaller than observed measurement uncertainty as established improvements.

## 73. DXIL Inspection

Inspect compiled shader variants.

Record:

- `atan2` or equivalent transcendental operations.
- Square-root operations.
- Reciprocal-square-root operations.
- Floating-point division.
- Reciprocal operations.
- Floating-point multiplication.
- Fused multiply-add.
- Comparisons.
- Conditional selection.
- Branch instructions.
- Integer arithmetic.
- Temporary values.
- Hash indexing.
- Coefficient resource accesses.

Verify whether H4 eliminates the intended continuous feature computations.

Verify whether H5 eliminates all unnecessary strength and coherence calculations.

Inspect the actual reconstruction shader, not only an isolated diagnostic helper.

Source-level removal of a function call does not guarantee a specific hardware instruction sequence.

## 74. Hardware Profiling

Where supported, investigate:

- Instruction throughput.
- Transcendental instruction utilization.
- Arithmetic utilization.
- Branch divergence.
- Predicated execution.
- Register usage.
- Occupancy.
- Instruction dependency stalls.
- Hash-stage scheduling.
- Coefficient-cache behavior.
- Output bandwidth.

Do not require every hardware counter to be available.

Record unavailable counters explicitly.

Keep profiler and graphics-capture measurements separate from ordinary benchmark timing.

DXIL temporary values must not be described as measured physical GPU register counts.

## 75. Branch Divergence Investigation

The angle classifier may introduce nested branches.

The previous continuous feature implementation may already be lowered into a combination of arithmetic, comparisons, and control flow.

Therefore, replacing `atan2()` does not automatically establish lower divergence or lower instruction cost.

Evaluate image workloads containing:

- Uniform orientation.
- Coherent orientation regions.
- Alternating orientations.
- Random orientation distributions.
- Nearly isotropic tensors.
- Frequent boundary cases.

Compare branch-based and predicated implementations.

Measure complete GPU time.

Do not select a branchless implementation solely because its source contains no `if` statements.

## 76. Operation Cost Model

Generate theoretical operation counts for every variant.

Include:

- Tensor trace operations.
- Direction-vector operations.
- Discriminant operations.
- Angle comparisons.
- Strength comparisons.
- Coherence comparisons.
- Square-root operations.
- Division operations.
- Transcendental operations.
- Integer hash construction.
- Conditional operations.
- Fallback evaluations.

Separate:

```text
Theoretical source-level operations

Compiler-generated DXIL operations

Hardware instruction observations

Measured GPU execution time
```

Do not assign arbitrary fixed latency values to every mathematical function and report the resulting total as measured GPU performance.

## 77. Per-Model Selection

Select the most efficient validated hash implementation independently for each adaptive model.

Possible outcomes include:

```text
J0:
    Combined algebraic hash

J3:
    Combined algebraic hash

J7:
    Specialized angle-only hash
```

Alternatively:

```text
J0:
    Fast angle and coherence,
    reference strength

J3:
    Boundary-safe hybrid hash

J7:
    Specialized branchless angle hash
```

These are illustrative outcomes.

Use actual numerical and hardware evidence.

If the existing H0 path is faster or more numerically reliable, retain it.

The objective is an efficient validated implementation, not mandatory adoption of every proposed transformation.

## 78. Result Classification

Use explicit result categories:

```text
MATHEMATICALLY_VALIDATED

CPU_NUMERICALLY_VALIDATED

SHADER_COMPILED

GPU_NUMERICALLY_VALIDATED

VALIDATED_FASTER

VALIDATED_EQUIVALENT_PERFORMANCE

VALIDATED_SLOWER

BOUNDARY_POLICY_FAILED

NUMERICAL_VALIDATION_FAILED

QUALITY_VALIDATION_FAILED

PERFORMANCE_INCONCLUSIVE

BLOCKED_MISSING_MODEL

BLOCKED_MISSING_THRESHOLDS

BLOCKED_MISSING_GPU_BASELINE

BLOCKED_NO_GPU

NOT_EXECUTED
```

A faster variant with unresolved numerical defects must not be selected.

A mathematically correct but slower variant is a valid research result.

Document negative outcomes.

## 79. Automated Unit Tests

Preserve all existing Phase 0 through Phase 7 tests.

Add Phase 8 tests covering:

### Angle Classification

- All eight sectors.
- All eight exact boundaries.
- Adjacent representable values.
- Axis-aligned tensors.
- Signed zero.
- Isotropic tensors.
- Orientation convention.

### Strength Classification

- Positive and zero thresholds.
- Inclusive threshold equality.
- Strict flat-threshold comparison.
- Rank-one tensors.
- Repeated eigenvalues.
- Multiple thresholds.
- Disabled strength dimension.

### Coherence Classification

- Transformed threshold generation.
- Zero and one thresholds.
- Isotropic tensors.
- Rank-one tensors.
- Nearly invalid numerical tensors.
- Eigenvalue clamping.
- Denominator policy.
- Disabled coherence dimension.

### Combined Hash

- Correct flattening.
- Valid hash ranges.
- Full adaptive model.
- Angle-only model.
- Non-adaptive model.

### Numerical Robustness

- FP32 boundary behavior.
- Underflow and overflow detection.
- Tensor scaling properties.
- Invalid input handling.
- Reference fallback behavior.

## 80. GPU Regression Tests

Add hardware tests covering:

- Tensor-only H0 classification.
- Tensor-only optimized classification.
- All exact sector boundaries.
- Model-specific thresholds.
- Full image hash agreement.
- Fixed-hash filtering.
- Complete reconstruction.
- Sparse D13 runtime execution.
- FP32 coefficient representations.
- Selected packed FP16 representations.
- Selected Phase 6 Groupshared architectures.
- Partial thread groups.
- One-pixel-wide images.
- One-pixel-high images.
- Odd dimensions.
- Boundary and corner behavior.

Preserve all previous synchronization requirements.

Hash optimization must not introduce new divergent group barriers or unsafe early returns.

## 81. Deterministic Smoke Test

Implement a Phase 8 smoke test that does not require retraining.

Hardware-independent steps:

1. Generate synthetic positive-semidefinite tensors.
2. Evaluate high-precision reference features.
3. Evaluate shader-like reference features.
4. Execute direct angle classification.
5. Execute direct strength classification.
6. Execute direct coherence classification.
7. Evaluate combined hashes.
8. Generate boundary and degeneracy diagnostics.
9. Execute automated unit tests.
10. Generate shader configurations.

When actual model packages are available:

11. Verify frozen model identities.
12. Load exact thresholds.
13. Generate model-specific hash fixtures.
14. Execute CPU image reconstruction comparisons.

When DXC is available:

15. Compile H0 through supported optimized variants.
16. Inspect generated DXIL.

When hardware is available:

17. Execute GPU tensor classification.
18. Execute full image hash comparison.
19. Execute numerical reconstruction validation.
20. Execute a short hardware benchmark.

Generate actual result artifacts for executed steps only.

## 82. Continuous Integration

Extend existing CI.

| Environment | Required Validation |
|---|---|
| Linux | Mathematical tests, CPU classifiers, serialization |
| Windows | CPU tests, C++ runtime build, DXC shader compilation |
| WARP where supported | Selected functional GPU tests |
| Hardware GPU | Full numerical validation and performance evaluation |

Compile representative variants for:

- Full adaptive S25.
- Full adaptive D13.
- Angle-only D13.
- Non-adaptive S9.
- Reference hash.
- Algebraic hash.
- Angle-only hash.
- Boundary-safe hybrid where implemented.

WARP performance is not hardware GPU performance evidence.

Report actual pass, failure, skip, and blocked counts.

## 83. Workstation Execution Package

Provide a single PowerShell entry point where practical:

```powershell
.\scripts\Run-Phase8GpuValidation.ps1
```

Adapt naming to existing repository conventions.

The script must:

1. Verify required dependencies.
2. Verify frozen model packages.
3. Verify model SHA-256 identities.
4. Verify exact feature thresholds.
5. Verify sparse-model support.
6. Verify required previous-phase baselines.
7. Generate shader configurations.
8. Compile shaders.
9. Build the runtime.
10. Execute CPU regression tests.
11. Execute GPU tensor-classification tests.
12. Execute full image hash comparisons.
13. Execute reconstruction validation.
14. Execute matched hardware benchmarks.
15. Aggregate results.
16. Generate the final report.

Support hardware adapter selection.

Preserve logs and exit codes.

Do not rank variants that fail numerical validation.

Do not report script generation as successful GPU execution.

## 84. Experiment Commands

Provide reproducible commands using existing project conventions.

Illustrative examples:

### Mathematical Validation

```powershell
uv run python experiments/phase8/run_tensor_validation.py `
    --samples 1000000 `
    --seed 123 `
    --output outputs/phase8/tensor_validation
```

### Angle Classification

```powershell
uv run python experiments/phase8/run_angle_search.py `
    --angle-bins 8 `
    --output outputs/phase8/angle_search
```

### Model-Specific Hash Validation

```powershell
uv run python experiments/phase8/run_hash_agreement.py `
    --model outputs/phase5/models/j3 `
    --variant algebraic `
    --output outputs/phase8/hash_agreement/j3
```

### Boundary Investigation

```powershell
uv run python experiments/phase8/run_boundary_analysis.py `
    --model outputs/phase5/models/j7 `
    --output outputs/phase8/boundary_analysis/j7
```

### GPU Benchmark

```powershell
RAISRStudio.exe `
    --headless `
    --benchmark `
    --config configs/phase8/experiments/gpu_benchmark.toml `
    --output-dir outputs/phase8/benchmarks
```

### Final Selection

```powershell
uv run python experiments/phase8/select_hash_variants.py `
    --validation outputs/phase8/numerical_validation `
    --benchmarks outputs/phase8/benchmarks `
    --output outputs/phase8/final
```

Use actual executable names and supported arguments.

Do not create duplicate command-line frameworks.

## 85. Reproducibility Requirements

Record:

- Source revision.
- Model identity.
- Coefficient identity.
- Coefficient representation.
- Original thresholds.
- Transformed thresholds.
- Tensor definition.
- Degeneracy policy.
- Hash classification variant.
- Boundary fallback policy.
- Shader fingerprint.
- Compiler version.
- Compiler flags.
- Phase 6 architecture.
- Thread group dimensions.
- Input and output formats.
- Dataset identity.
- Input workload fingerprint.
- GPU adapter.
- Driver.
- Benchmark contract revision.
- Random seeds.

Preserve historical experiments.

Do not silently overwrite prior results.

## 86. Required Output Artifacts

Generate the following proposed structure:

```text
outputs/phase8/
├── audit/
│   └── readiness.json
├── reference/
│   ├── model_manifest.json
│   ├── feature_contract.json
│   └── baseline_timings.csv
├── thresholds/
│   ├── original_thresholds.json
│   └── transformed_thresholds.json
├── tensor_validation/
│   ├── randomized_results.json
│   ├── degeneracy_results.csv
│   └── boundary_fixtures/
├── angle_search/
│   ├── classification_results.csv
│   └── boundary_results.csv
├── strength_search/
│   └── classification_results.csv
├── coherence_search/
│   └── classification_results.csv
├── hash_agreement/
│   ├── per_image_agreement.csv
│   ├── mismatch_details.csv
│   ├── confusion_matrices/
│   └── occupancy/
├── boundary_analysis/
│   ├── threshold_margins.csv
│   ├── mismatch_classification.csv
│   └── fallback_statistics.csv
├── quality/
│   ├── per_image_metrics.csv
│   ├── quality_comparison.csv
│   └── confidence_intervals.json
├── shader_compilation/
│   ├── compilation_report.json
│   └── instruction_summary.csv
├── gpu_validation/
│   ├── fixtures/
│   ├── tensor_classification.csv
│   └── numerical_results.csv
├── benchmarks/
│   ├── environment.json
│   ├── hash_only_timings.csv
│   ├── raw_timings.csv
│   └── variant_comparison.csv
├── profiling/
└── final/
    ├── candidate_comparison.csv
    ├── selected_hash_variants.json
    ├── phase9_candidates.json
    └── performance_summary.json
```

Generate measurement files only after actual execution.

Do not populate unavailable measurements with zero or theoretical predictions.

Do not create empty result files and classify them as completed experiments.

## 87. Selected Hash Manifest

Generate a machine-readable manifest for every retained adaptive model.

Illustrative example:

```json
{
  "model_id": "J3",
  "model_sha256": "...",
  "coefficient_payload_sha256": "...",
  "shader_sha256": "...",
  "hash_variant": "combined_algebraic",
  "angle_bins": 8,
  "strength_bins": 3,
  "coherence_bins": 2,
  "angle_classification": "direct_sector",
  "strength_classification": "squared_compare",
  "coherence_classification": "squared_compare",
  "degeneracy_policy": "reference_preserved",
  "boundary_fallback": false,
  "fallback_fraction": null,
  "hash_agreement": null,
  "unexplained_mismatches": null,
  "psnr_delta_db": null,
  "reference_gpu_ms": null,
  "optimized_gpu_ms": null,
  "speedup": null,
  "gpu_validation_status": "not_executed",
  "production_approval": "blocked"
}
```

Populate actual values from executed experiments.

Do not treat this example as a selected configuration.

Include the original threshold values and transformed threshold values through the associated model manifest.

## 88. Technical Documentation

Create:

```text
docs/algebraic_hash_classification.md
```

Document:

- Reference structure tensor.
- Existing feature definitions.
- Algebraic derivations.
- Mathematical assumptions.
- Degeneracy handling.
- FP32 numerical limitations.

Create:

```text
docs/fast_angle_classification.md
```

Document:

- Doubled-angle representation.
- Eight-sector classification.
- Exact boundary convention.
- General angle-boundary classification if implemented.
- Branch and branchless implementations.

Create:

```text
docs/fast_strength_classification.md
```

Document:

- Eigenvalue threshold transformation.
- Inclusive and strict comparisons.
- Flat threshold handling.
- Numerical validation.

Create:

```text
docs/fast_coherence_classification.md
```

Document:

- Coherence threshold transformation.
- Valid tensor assumptions.
- Eigenvalue clamping.
- Denominator policy.
- Numerical validation.

Create:

```text
docs/hash_boundary_behavior.md
```

Document:

- Historical boundary discrepancies.
- New mismatches.
- Threshold margins.
- Boundary fixtures.
- Fallback policy.
- Reconstruction impact.
- Final acceptance policy.

## 89. Phase 8 Report

Create:

```text
docs/phase8_report.md
```

Include:

1. Executive summary.
2. Initial repository audit.
3. Previous-phase readiness.
4. Sparse-model runtime integration.
5. Frozen model identities.
6. Actual feature thresholds.
7. Reference feature definitions.
8. Degeneracy policy audit.
9. Direct angle classification.
10. Angle boundary tests.
11. Direct strength classification.
12. Flat threshold classification.
13. Direct coherence classification.
14. Eigenvalue clamping behavior.
15. Combined algebraic hash.
16. Angle-only specialization.
17. Non-adaptive model regression status.
18. Randomized tensor validation.
19. Mathematical property tests.
20. CPU numerical validation.
21. GPU tensor-classification validation.
22. Full image hash agreement.
23. Confusion matrices.
24. Hash occupancy.
25. Boundary mismatch analysis.
26. Hybrid fallback results.
27. Branch and branchless experiments.
28. Reconstruction quality comparison.
29. Local artifact analysis.
30. Static perturbation sensitivity.
31. Statistical quality evaluation.
32. Shader instruction analysis.
33. Hash-only benchmark results.
34. Complete reconstruction benchmark results.
35. Hardware profiling.
36. Performance uncertainty.
37. Selected hash implementation per model.
38. Rejected or slower variants.
39. Automated test results.
40. Remaining blockers.
41. Phase 9 recommendation.
42. Final acceptance status.

Clearly distinguish measured results from mathematical expectations.

## 90. Preparation for Phase 9

Phase 9 will investigate artifact suppression and reconstruction stability.

Create:

```text
docs/phase9_recommendation.md
```

Record the actual retained model and shader configurations.

Provide:

- Selected hash implementation.
- Verified model identity.
- Coefficient representation.
- Phase 6 architecture.
- Numerical hash behavior.
- Remaining boundary discrepancies.
- Observed filter-switching artifacts.
- Overshoot and undershoot statistics.
- Phase-dependent errors.
- Block-boundary errors.
- Thin-line reconstruction behavior.
- Noise amplification.
- Measured GPU execution time.

Identify whether localized reconstruction artifacts arise from:

- Trained filter coefficients.
- Hash quantization.
- Abrupt filter changes.
- Sparse support.
- Coefficient precision.
- Input degradation mismatch.
- Color reconstruction.

Do not implement artifact suppression during Phase 8.

Future Phase 9 experiments may investigate:

- Ringing suppression.
- Local-range constraints.
- Phase artifact reduction.
- Conservative filter blending.
- Confidence-dependent reconstruction.
- Low-contrast stability.

These remain future investigation topics.

Preserve the unmodified Phase 8 reconstruction baseline.

## 91. Acceptance Criteria — Readiness

- [ ] Actual previous-phase implementation status is audited.
- [ ] Frozen model packages are verified where available.
- [ ] Exact model thresholds are recovered.
- [ ] Stable model identities are recorded.
- [ ] D13 sparse-model loader is operational.
- [ ] Applicable FP32 and selected coefficient-layout references remain available.
- [ ] Hardware baselines are established where hardware is available.

## 92. Acceptance Criteria — Mathematical Validation

- [ ] Eight-sector angle classification is implemented.
- [ ] All exact sector boundaries are tested.
- [ ] Direct strength classification is implemented.
- [ ] Strict and inclusive comparisons are distinguished.
- [ ] Direct coherence classification is implemented.
- [ ] Transformed thresholds are generated from actual source thresholds.
- [ ] Algebraic assumptions are documented.
- [ ] Degeneracy handling is preserved.
- [ ] Eigenvalue clamping behavior is validated.
- [ ] Randomized tensor tests are executed.
- [ ] Boundary-specific tests are executed.

## 93. Acceptance Criteria — Shader Implementation

- [ ] H0 reference remains operational.
- [ ] H1 angle optimization is implemented.
- [ ] H2 strength optimization is implemented.
- [ ] H3 coherence optimization is implemented.
- [ ] H4 combined algebraic classification is implemented.
- [ ] H5 angle-only specialization is implemented.
- [ ] H6 is evaluated if justified.
- [ ] Branch and predicated alternatives are evaluated.
- [ ] Compile-time specialization is operational.
- [ ] Disabled features do not introduce unnecessary calculations.
- [ ] FP32 tensor and filtering precision remain unchanged.

## 94. Acceptance Criteria — Numerical Quality

- [ ] CPU mathematical reference tests pass.
- [ ] CPU FP32-oriented tests pass.
- [ ] Actual model threshold tests pass.
- [ ] GPU tensor tests pass where hardware is available.
- [ ] Full image hash maps are compared.
- [ ] Hash mismatches are individually classified.
- [ ] Unexplained mismatches are resolved.
- [ ] Reconstruction impact is measured.
- [ ] Quality criteria are frozen before independent confirmation.
- [ ] Selected variants satisfy applicable quality and artifact limits.
- [ ] Non-adaptive model behavior is preserved.

## 95. Acceptance Criteria — Performance Evaluation

- [ ] Matching H0 baselines are measured.
- [ ] Individual feature transformations are benchmarked.
- [ ] Combined algebraic classification is benchmarked.
- [ ] Angle-only specialization is benchmarked.
- [ ] Hash-only diagnostics are measured.
- [ ] Complete reconstruction timings are measured.
- [ ] DXIL is inspected.
- [ ] Timing uncertainty is reported.
- [ ] Per-model hash implementation is selected using measured evidence.
- [ ] Slower variants and rejected transformations are documented.

## 96. Acceptance Criteria — Integration

- [ ] Runtime hash variant selection is operational.
- [ ] Model compatibility is validated.
- [ ] Shader specialization identities are correct.
- [ ] Original thresholds remain unchanged.
- [ ] Model coefficient files remain unchanged.
- [ ] Workstation execution script is available.
- [ ] Existing regression tests are executed.
- [ ] Phase 8 report contains actual results.
- [ ] Phase 9 recommendation is generated.

## 97. Completion Policy

Distinguish the following completion levels.

### Level A — Mathematical Classification Validated

Direct algebraic classifiers have been implemented and validated using deterministic, randomized, and boundary-specific tensor tests.

This level may be achieved without trained model packages or hardware GPUs.

### Level B — Model-Specific CPU Validation Complete

Actual frozen models and thresholds are available.

Model-specific hash agreement and reconstruction quality have been evaluated.

Selected CPU variants satisfy the applicable numerical and quality criteria.

### Level C — GPU Numerical Validation Complete

Optimized shaders have executed on supported hardware.

Model-specific tensor classification, hash agreement, and complete reconstruction have been validated.

### Level D — GPU Performance Evaluation Complete

Actual matched H0 and optimized hardware timings are available.

Per-model hash implementation selections are supported by measured evidence.

This is the primary Phase 8 performance objective.

### Level E — Production Integration Approved

All broader project quality, performance, portability, and integration gates have been satisfied.

Natural-image and rendered-image production validation remain separate approval requirements.

Do not claim production approval based solely on synthetic tensor tests or synthetic image results.

## 98. Hardware and Model Unavailability Policy

If hardware is unavailable:

- Complete mathematical validation.
- Complete CPU classifier implementation.
- Execute all available unit tests.
- Generate shader configurations.
- Compile available shader variants.
- Prepare GPU validation fixtures.
- Prepare workstation execution commands.

If actual models or thresholds are unavailable:

- Continue synthetic tensor experiments.
- Do not invent trained thresholds.
- Do not fabricate model-specific quality results.
- Mark affected experiments as blocked.

Use explicit statuses:

```text
MATHEMATICAL_CLASSIFICATION_COMPLETE

MODEL_SPECIFIC_VALIDATION_BLOCKED

GPU_EXECUTION_PACKAGE_READY

GPU_NUMERICAL_VALIDATION_BLOCKED

GPU_PERFORMANCE_EVALUATION_BLOCKED
```

Do not repeatedly produce planning-only reports when executable CPU tests are available.

Do not report missing GPU results as completed performance evaluation.

## 99. Final Deliverables

Provide:

1. Phase 8 readiness audit.
2. Sparse model runtime integration.
3. Verified model and threshold manifests.
4. Audited feature and degeneracy contract.
5. Scalar algebraic CPU reference.
6. FP32-oriented CPU reference.
7. Direct angle classifier.
8. Direct strength classifier.
9. Direct coherence classifier.
10. Combined algebraic hash.
11. Angle-only specialization.
12. Optional boundary-safe hybrid.
13. Branch and predicated classification variants.
14. Synthetic tensor generator.
15. Boundary-specific fixtures.
16. Mathematical property tests.
17. Randomized validation results.
18. Model-specific hash maps.
19. Hash confusion matrices.
20. Hash occupancy diagnostics.
21. Reconstruction quality measurements.
22. Boundary mismatch analysis.
23. Shader compilation results.
24. GPU numerical validation results.
25. Hardware performance results.
26. Selected hash implementation manifest.
27. Runtime integration.
28. Workstation execution script.
29. Automated regression tests.
30. Technical documentation.
31. Phase 8 report.
32. Phase 9 recommendation.

## 100. Final Implementation Directive

Throughout Phase 8:

- Preserve frozen reconstruction models.
- Preserve original feature definitions.
- Preserve exact trained thresholds.
- Preserve the existing hash ordering.
- Preserve phase mapping.
- Preserve sparse support.
- Preserve validated boundary behavior.
- Preserve the existing degeneracy policy.
- Preserve FP32 feature arithmetic.
- Preserve FP32 filtering accumulation.
- Preserve selected coefficient representations.
- Preserve selected Groupshared architectures.
- Prefer mathematical classification over approximate feature computation.
- Eliminate continuous feature values when only discrete bins are required.
- Distinguish mathematical equivalence from floating-point equivalence.
- Test exact numerical boundaries.
- Distinguish strict and inclusive comparisons.
- Investigate every unexplained mismatch.
- Measure the reconstruction impact of changed hash assignments.
- Preserve historical discrepancies in regression reports.
- Avoid arbitrary threshold offsets.
- Avoid arbitrary tensor snapping.
- Avoid unnecessary square roots.
- Avoid unnecessary division.
- Avoid unnecessary transcendental functions.
- Avoid model retraining.
- Avoid premature artifact suppression.
- Avoid fabricated hardware measurements.

Phase 8 is successful when the project has reproducible mathematical, numerical, and hardware evidence identifying the most efficient validated hash classification implementation for each retained adaptive RAISR model.

A valid Phase 8 result may retain some reference feature calculations when their elimination cannot satisfy the numerical contract or does not improve practical GPU performance.

Do not begin Phase 9 implementation comparisons until the corresponding Phase 8 hash behavior and numerical reference outputs have been established, or remaining hardware-validation blockers have been explicitly reviewed.
