"""One bounded unit of accumulation: one image (x transform), processed in bounded patch batches."""
from __future__ import annotations

import numpy as np

from ..color import luma
from ..polyphase.accumulator import PolyAccumulator
from ..polyphase.features import compute_hashes
from ..polyphase.patches import hr_targets, iter_sample_batches
from .sampling import select_samples


def unit_id(image_id: str, transform: int) -> str:
    return image_id if transform == 0 else f"{image_id}#t{transform}"


def accumulate_unit(acc: PolyAccumulator, lr_rgb, hr_rgb, cfg, rng) -> int:
    """Hashes/phases are computed on the (already transformed) LR image: never reused across transforms."""
    lr_y, hr_y = luma(lr_rgb), luma(hr_rgb)
    hashes, _, feats = compute_hashes(lr_y, cfg)
    h, w = lr_y.shape
    ys, xs, weights, n_valid = select_samples(cfg, hashes, feats, h, w, rng)
    acc.rejected += h * w - n_valid
    acc.subsampled_out += n_valid - ys.size
    bs = cfg.train.batch_size
    targets = hr_targets(hr_y)
    pos = 0
    for X, Y, hh in iter_sample_batches(lr_y, targets, hashes, ys, xs, cfg.filter_size, bs):
        wb = None if weights is None else weights[pos:pos + X.shape[0]]
        acc.add_batch(X, Y, hh, wb)
        pos += X.shape[0]
    return int(ys.size)


def accumulator_bytes(cfg) -> int:
    hc, t = cfg.hash_count, cfg.taps
    per_phase = cfg.hash_granularity == "hr_pixel"
    q = hc * (4 if per_phase else 1) * t * t
    v = hc * t * 4
    small = 6 * hc * (4 if per_phase else 1) + 2 * hc * 4
    return 8 * (q + v + small)


def estimate_worker_bytes(cfg, lr_pixels: int) -> int:
    """Upper-bound estimate of ONE worker's resident memory: its own accumulator + float64 feature/target arrays for
    the largest image + one patch batch. (~ 30 float64 maps of HR size for HR-domain features, of LR size for LR.)"""
    hr_domain = cfg.features.domain == "hr"
    maps = 30 * 8 * lr_pixels * (4 if hr_domain else 1)
    targets = 3 * 8 * lr_pixels * 4
    batch = 3 * 8 * cfg.train.batch_size * (cfg.taps + 4)
    return accumulator_bytes(cfg) + maps + targets + batch
