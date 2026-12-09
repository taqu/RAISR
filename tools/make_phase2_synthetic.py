"""Deterministic larger synthetic dataset for Phase 2 (category 'synthetic': NOT natural images).

Piecewise-smooth random scenes with varied shape counts, optional soft focus, texture and sensor-like noise, so that
bucket coverage / learning-curve experiments have more than the 120 Phase 1 images. Family ids (`scene_xxxx`) are unique per
source image; every record is its own source_group.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from raisr.image_io import save_image
from raisr.synthetic import random_scene


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--count", type=int, default=520)
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    for i in range(a.count):
        rng = np.random.default_rng([a.seed, i])
        n = a.size + 2 * int(rng.integers(0, 3))             # a few odd LR sizes
        img = random_scene(n, n, rng, shapes=int(rng.integers(8, 41))).astype(np.float64)
        if rng.random() < 0.5:
            img = gaussian_filter(img, (rng.uniform(0.3, 1.2), rng.uniform(0.3, 1.2), 0), mode="nearest")
        if rng.random() < 0.5:
            yy, xx = np.mgrid[0:n, 0:n]
            f = rng.uniform(0.5, 2.0)
            img = img + rng.uniform(0.02, 0.08) * np.sin(f * (xx * np.cos(i) + yy * np.sin(i)))[..., None]
        if rng.random() < 0.5:
            img = img + rng.uniform(0.003, 0.015) * rng.standard_normal(img.shape)
        save_image(a.output / f"scene_{i:04d}.png", np.clip(img, 0, 1).astype(np.float32))
    print(f"wrote {a.count} images to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
