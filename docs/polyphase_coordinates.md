# Polyphase coordinates and halo

- Origin upper-left; arrays indexed `[y, x]`; ×2 only.
- HR pixel `(Y, X)` → LR cell `(Y>>1, X>>1)`, phase bits `py = Y&1`, `px = X&1`, `phase = py*2 + px`
  (0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right). Identical to Phase 0 pixel types.
- Sampling position of HR pixel in LR space: `(hr + 0.5)/2 − 0.5`, i.e. offset −0.25 for px/py = 0 and +0.25 for 1
  relative to the LR pixel centre. Boundary: clamp-to-edge.
- Phase must be derived from the **absolute** HR coordinate, never from a tile-local index (tests cover crops and
  tile boundaries at odd rows).
- Interleave: `hr[2y+py, 2x+px] = phases[y, x, py*2+px]`; `deinterleave_phases` is the exact inverse.
- Tap order: row-major `tap_y*S + tap_x`, centre `(r, r)`, LR offsets `−r..r` (`S = 2r+1`).

## Halo (LR pixels needed around a tile)
`halo = max(filter_radius, feature_radius)` with `feature_radius = window//2 + 1` (central-difference gradient ±1 plus the window); for
the default 5×5 filter and 3×3 window the halo is 2. `input_tile_size(n, filter, window) = n + 2·halo`. Training margin:
V3 uses the halo; V2 uses `max(radius, ceil((hr_margin+1)/2))`.
