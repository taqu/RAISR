# Degradation models

| profile | operator | notes |
|---|---|---|
| `bicubic_aa` (default) | exactly the Phase 0 operator (antialiased bicubic, half-pixel convention) | tested bit-identical to `DegradationConfig("bicubic", True)` |
| `bilinear_aa` | antialiased bilinear | |
| `area` | box average (exact 2x2 mean) | exactly equivariant under D4, used in augmentation tests |
| `gaussian` | Gaussian blur (sigma 1.0) then decimation | |
| explicit pair | user-supplied LR | LR/HR size relation validated, never resized |
| rendered pair | renderer-supplied LR | same validation |

Every profile records `antialias`, `coordinate_convention` (half-pixel, `lr = (hr + 0.5)/2 - 0.5`) and any random parameters
in the manifest. A model trained under one profile and evaluated under another measures robustness, not accuracy; Phase 2
experiments train and evaluate under `bicubic_aa` only.
