# Model format (NPZ, version 1, no pickle)

Load with `numpy.load(path, allow_pickle=False)`. Keys:

| key | shape / dtype | meaning |
|---|---|---|
| `weights` | `(A, S, C, T, fs, fs)` float64 (float32 if exported with `precision="fp32"`) | master coefficients; default `(24,3,3,4,11,11)` |
| `metadata` | 0-d unicode string | JSON document (below) |
| `stat_count` | `(F,)` | training samples per filter id |
| `stat_fallback` | `(F,)` int8 | 0 own bucket, 1 pooled angle+strength+type, 2 pooled angle+type, 3 pooled global per type, 4 identity |
| `stat_solver` | `(F,)` int8 | 0 solve, 1 pinv (rank-deficient), 2 tikhonov, 3 dc, 4 identity |
| `stat_coeff_sum, coeff_min, coeff_max, l1, l2, cond, rank, residual` | `(F,)` float64 | per-filter validation stats (of the filter actually used; `residual` = training MSE of the source system) |

Indexing: `flat = weights.reshape(F, fs*fs)`; `filter_id = ((a*S + s)*C + c)*T + t`; tap `= ky*fs + kx`,
center `(r, r)`; prediction `= sum(flat[filter_id] * patch.ravel())` where `patch` is the `fs x fs` window of the
**initially bilinear-upscaled luma** (float [0,1]) centered on the output pixel.

Metadata keys: `format_version` (1), `algorithm` (`raisr-original-cpu-reference`), `filter_domain` (`hr`), `scale`,
`filter_size`, `gradient_operator` (`central_difference`, clamp), `gradient_window`, `gaussian_sigma`
(normalized, sum 1), `angle_bins`, `strength_thresholds` (on lambda1), `coherence_thresholds`,
`pixel_type_layout`, `weight_layout`, `color_space` (`ycbcr_bt601_full`), `intensity_normalization`,
`interpolation`, `chroma_interpolation`, `coordinate_convention`, `boundary`, `solver`, `blend`
(census_threshold, lcc_saturation, hamming_max), `dataset_fingerprint`, `training_samples`, `training_images`,
`weights_dtype`, and the full `config` (enough to rebuild feature extraction). Bin rule:
`angle_bin = min(int(theta/pi*A), A-1)`, `strength_bin = searchsorted(thresholds, lambda1, 'right')`, same for coherence.
Flat pixels (`lambda1 <= 1e-12`) have strength = coherence = angle = 0.

`load_model` rejects: other `format_version`, other `algorithm`, `filter_domain != "hr"`, shape/metadata mismatch,
NaN/inf. `RaisrModel.ensure_compatible(config)` rejects mismatched layouts.
