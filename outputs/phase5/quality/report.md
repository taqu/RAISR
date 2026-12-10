# RAISR evaluation report

- Dataset: `outputs/phase5/datasets/r1_synthetic` split `test` (10 images)
- Manifest fingerprint: `cf1f976ef57d8bb4329ce71482d5c608e4b80622ef848f62bf5df457e51cbda8`
- Model: `outputs/phase5/reference/r1/model.npz`; backend: `vectorized`; tile rows: 32
- Border exclusion for the `*_border` columns: 8 px requested (reduced per image when the image is too small, see the `border` column of metrics.csv); `*_full` uses none
- Back projection: iterations=3 (only for `raisr-bp`; all other methods are raw/blended filter output)
- Degradation: `{"antialias": true, "method": "bicubic", "mode": "synthetic", "prefilter_sigma": 0.0, "scale": 2}`
- Platform: Windows-11-10.0.26200-SP0 / Python 3.14.9 / NumPy 2.5.5
- Peak memory: not measured

## Aggregate (mean over images)

| method | BP | luma PSNR (border) | luma SSIM (border) | RGB PSNR (border) | RGB SSIM (border) | luma MAE | luma RMSE | luma max err | time/img [s] |
|---|---|---|---|---|---|---|---|---|---|
| bilinear | False | 24.454 | 0.7866 | 22.803 | 0.8006 | 0.03961 | 0.06095 | 0.2922 | 0.000 |
| raisr | False | 27.477 | 0.8525 | 24.432 | 0.8320 | 0.02821 | 0.04379 | 0.2552 | 0.001 |

## Per-image (luma, border-cropped)

| image | method | PSNR | SSIM | time [s] |
|---|---|---|---|---|
| scene_18 | bilinear | 23.129 | 0.8169 | 0.000 |
| scene_18 | raisr | 24.712 | 0.8534 | 0.002 |
| scene_21 | bilinear | 24.442 | 0.6074 | 0.000 |
| scene_21 | raisr | 25.360 | 0.6966 | 0.002 |
| scene_27 | bilinear | 27.513 | 0.9075 | 0.000 |
| scene_27 | raisr | 30.304 | 0.9166 | 0.002 |
| scene_33 | bilinear | 24.023 | 0.8471 | 0.000 |
| scene_33 | raisr | 28.853 | 0.9096 | 0.002 |
| scene_42 | bilinear | 23.731 | 0.8021 | 0.000 |
| scene_42 | raisr | 29.613 | 0.9346 | 0.001 |
| scene_50 | bilinear | 21.061 | 0.5557 | 0.000 |
| scene_50 | raisr | 23.162 | 0.7112 | 0.001 |
| scene_56 | bilinear | 25.216 | 0.8703 | 0.000 |
| scene_56 | raisr | 29.039 | 0.9142 | 0.001 |
| scene_59 | bilinear | 24.648 | 0.7421 | 0.000 |
| scene_59 | raisr | 27.096 | 0.8018 | 0.001 |
| scene_71 | bilinear | 24.966 | 0.8965 | 0.000 |
| scene_71 | raisr | 29.179 | 0.9266 | 0.001 |
| scene_92 | bilinear | 25.807 | 0.8203 | 0.000 |
| scene_92 | raisr | 27.456 | 0.8607 | 0.001 |

## Training configuration

```json
{
  "algorithm": "raisr_polyphase",
  "interpolation": "bilinear",
  "chroma_interpolation": "bilinear",
  "color_space": "ycbcr_bt601_full",
  "boundary": "clamp",
  "coordinate_convention": "half_pixel",
  "upscale": {
    "factor": 2
  },
  "filter": {
    "domain": "lr",
    "size": 5
  },
  "features": {
    "domain": "lr",
    "gradient_operator": "central_difference",
    "gradient_window": 3,
    "gaussian_sigma": 1.0,
    "angle_bins": 8,
    "strength_bins": 3,
    "coherence_bins": 2,
    "strength_thresholds": [
      0.0010870805010231852,
      0.008756809715986314
    ],
    "coherence_thresholds": [
      0.6755026134925375
    ],
    "threshold_mode": "file",
    "flat_epsilon": 1e-12,
    "tensor_snap_rel": 1e-12,
    "hash_mode": "auto"
  },
  "degradation": {
    "method": "bicubic",
    "antialias": true,
    "prefilter_sigma": 0.0
  },
  "train": {
    "seed": 42,
    "batch_size": 20000,
    "max_images": 0,
    "max_pixels_per_image": 0,
    "max_samples": 0,
    "checkpoint_every": 10,
    "val_fraction": 0.1,
    "test_fraction": 0.1
  },
  "solver": {
    "mode": "prior",
    "regularization": 0.0,
    "min_samples": 250,
    "rank_rtol": 1e-12,
    "dc": false,
    "first_moment": false,
    "prior_strength": 0.001,
    "max_cond": 0.0,
    "min_rank_fraction": 0.0
  },
  "sampling": {
    "mode": "all_valid",
    "samples_per_stratum": 0,
    "weighting": "none",
    "margin": 0
  },
  "blend": {
    "census_threshold": 0.0,
    "lcc_saturation": 3,
    "hamming_max": 4
  },
  "back_projection": {
    "iterations": 0,
    "beta": 1.0
  }
}
```
