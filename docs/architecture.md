# Architecture

Each stage is an independent module with plain NumPy arrays in/out, so later phases can replace one at a time.

| Stage | Module | Notes |
|---|---|---|
| Config | `config.py` | frozen dataclasses, TOML, strict keys, validation |
| Image I/O | `image_io.py` | float32 RGB [0,1]; 8-bit quantization only on save |
| Color | `color.py` | BT.601 full-range YCbCr, float64 |
| Degradation | `degradation.py` | bicubic/bilinear (Pillow float mode, antialiased), area, optional Gaussian prefilter |
| Interpolation | `interpolation.py` | explicit separable bilinear/bicubic, documented pixel centers |
| Features | `gradients.py`, `structure_tensor.py` | float64 |
| Hash | `hashing.py`, `pixel_type.py` | canonical layout |
| Samples | `patches.py` | bounded batches over a sliding-window view |
| Accumulation | `accumulator.py` | Q, V, counts; atomic versioned checkpoints |
| Solve | `solver.py` | reference / Tikhonov / DC; pooled fallback; per-filter stats |
| Apply | `filters.py` | tiled gather + einsum, reads immutable initial image |
| Blend | `census.py` | Census descriptors, LCC, Hamming |
| Post | `back_projection.py` | optional |
| Model | `model.py` | NPZ, no pickle, validation |
| Pipelines | `trainer.py`, `inference.py`, `evaluation.py`, `cli.py` | |
| Oracle | `reference/scalar.py` | pure-Python loops, shares no numerical code with the vectorized path |

The model records `filter_domain = "hr"`; inference rejects other domains. Feature extraction is one function
(`trainer.compute_filter_ids`) used by both training and inference. Features are computed on the whole image;
only filter application is tiled (`--tile-size` rows), which is exactly tile-independent.
