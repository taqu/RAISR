"""Reusable accumulated normal equations (spec 28).

The cache key contains EVERYTHING that changes which samples are accumulated or their values; solver settings
(Tikhonov / DC / prior / first moment / min_samples) are deliberately NOT part of it. Filter size is kept out of the
`base` key so a smaller centered support can be derived from a larger one -- only when the effective training margin
is identical (same sample coordinates), which the base key enforces.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

from ..polyphase.accumulator import CHECKPOINT_VERSION, PolyAccumulator, PolyCheckpointError


def base_key(cfg, dataset_fingerprint: str, split: str, unit_ids: list[str], transforms=(0,)) -> str:
    f = cfg.features
    payload = dict(
        accumulator_format=CHECKPOINT_VERSION, dataset=dataset_fingerprint, split=split, units=unit_ids,
        augmentation=list(transforms), degradation=dataclasses.asdict(cfg.degradation),
        sampling=dataclasses.asdict(cfg.sampling),
        train=dict(seed=cfg.train.seed, max_images=cfg.train.max_images, max_samples=cfg.train.max_samples,
                   max_pixels_per_image=cfg.train.max_pixels_per_image),
        feature=dict(domain=f.domain, hash_mode=f.hash_mode, window=f.gradient_window, sigma=f.gaussian_sigma,
                     operator=f.gradient_operator, bins=[f.angle_bins, f.strength_bins, f.coherence_bins],
                     thresholds=[list(f.strength_thresholds), list(f.coherence_thresholds)],
                     flat=f.flat_epsilon, snap=f.tensor_snap_rel),
        hash_granularity=cfg.hash_granularity, phase_convention="row_major_2x2/half_pixel",
        boundary=cfg.boundary, interpolation=cfg.interpolation, margin=cfg.margin)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class AccumulatorCache:
    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, key: str, filter_size: int) -> Path:
        return self.dir / f"{key[:24]}_k{filter_size}.npz"

    def store(self, key: str, filter_size: int, acc: PolyAccumulator, compat: dict, manifest_fp: str, seed: int) -> Path:
        p = self.path(key, filter_size)
        acc.save(p, dict(compat, cache_key=key), manifest_fp, seed)
        return p

    def lookup(self, key: str, filter_size: int):
        """-> (accumulator, how) with how in {'exact', 'nested:<k>'} or (None, 'miss')."""
        p = self.path(key, filter_size)
        if p.exists():
            return PolyAccumulator.read(p)[0], "exact"
        for q in sorted(self.dir.glob(f"{key[:24]}_k*.npz")):
            k = int(q.stem.rsplit("_k", 1)[1])
            if k > filter_size:
                try:
                    acc, meta = PolyAccumulator.read(q)
                except PolyCheckpointError:
                    continue
                if meta["compat"].get("cache_key") == key:
                    return acc.nested(filter_size), f"nested:{k}"
        return None, "miss"
