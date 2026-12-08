# Coordinate conventions

* Origin upper-left; x right, y down; arrays indexed `[y, x]`.
* Pixel centers at integer + 0.5 in continuous coordinates. Resampling:
  `src = (dst + 0.5) / scale - 0.5` with `scale = out/in`; taps clamped to the edge. Bilinear = 2 taps,
  bicubic = Keys a = -0.5 (4 taps). Implemented explicitly (`interpolation.py`), not via library defaults.
  Verified by `tests/unit/test_color_interp.py` and against `reference/scalar.py`.
* Pixel type from **absolute** HR coordinates: `type = (y % 2) * 2 + (x % 2)` (0 1 / 2 3). `pixel_type_map`
  takes `(y0, x0)` so crops and tiles keep their phase.
* Filter taps: row-major `tap = ky * fs + kx`, center at `(r, r)`, applied as **correlation**
  (`out = sum patch[y+ky-r, x+kx-r] * w[ky,kx]`), clamp-to-edge outside the image.
* Hash / filter ids: `hash = (angle*S + strength)*C + coherence`, `filter_id = hash*4 + pixel_type`.
* Angle: dominant **gradient** direction (not the edge tangent) in `[0, pi)`, `theta = 0.5*atan2(2B, A-C)`;
  0 = gradient along +x (vertical edge), pi/2 = gradient along +y (horizontal edge).
* Training/evaluation HR images are cropped top-left to `2 x LR` size; LR arrays are float32, never quantized.
