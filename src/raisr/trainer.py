"""Streaming trainer: dataset -> normal equations -> solved filter bank -> model."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np

from .accumulator import NormalEquationAccumulator
from .color import luma
from .config import RaisrConfig
from .dataset import load_manifest, load_pair, select_entries
from .filters import identity_weights  # noqa: F401  (re-exported convenience)
from .hashing import filter_id, hash_id, quantize_features
from .interpolation import upscale
from .model import RaisrModel, build_metadata
from .patches import iter_batches, select_pixels
from .pixel_type import pixel_type_map
from .solver import solve_filter_bank
from .structure_tensor import compute_features

log = logging.getLogger("raisr.train")


def compute_filter_ids(init: np.ndarray, cfg: RaisrConfig, y0: int = 0, x0: int = 0):
    """Features -> hash -> filter id for an HR-domain luma image (shared with inference)."""
    feats = compute_features(init, cfg.features)
    a, s, c = quantize_features(feats["angle"], feats["strength"], feats["coherence"], cfg.features)
    hid = hash_id(a, s, c, cfg.features)
    pt = pixel_type_map(init.shape[0], init.shape[1], cfg.scale, y0, x0)
    return filter_id(hid, pt, cfg.pixel_types), feats, (a, s, c, hid, pt)


def accumulate_image(acc: NormalEquationAccumulator, lr_rgb, hr_rgb, cfg: RaisrConfig,
                     rng: np.random.Generator, remaining: int | None = None) -> int:
    lr_y = luma(lr_rgb)
    hr_y = luma(hr_rgb)
    init = upscale(lr_y, cfg.scale, cfg.interpolation)
    fids, _, _ = compute_filter_ids(init, cfg)
    h, w = init.shape
    ys, xs, n_valid = select_pixels(h, w, cfg.margin, cfg.train.max_pixels_per_image, rng)
    if remaining is not None and ys.size > remaining:
        ys, xs = ys[:remaining], xs[:remaining]
    acc.rejected += h * w - n_valid
    acc.subsampled_out += n_valid - ys.size
    for X, y, f in iter_batches(init, hr_y, fids, ys, xs, cfg.filter_size, cfg.train.batch_size):
        acc.add_batch(X, y, f)
    return int(ys.size)


def train(cfg: RaisrConfig, dataset_dir: str | Path, output: str | Path | None = None,
          split: str = "train", checkpoint: str | Path | None = None, resume: bool = False,
          progress=None) -> RaisrModel:
    from .datasets.paired import open_dataset    # legacy directory or Phase 2 JSONL manifest
    ds = open_dataset(dataset_dir)
    entries = ds.entries(split, for_training=True)
    if not entries:
        raise ValueError(f"no images in split {split!r}")
    if cfg.train.max_images:
        entries = entries[:cfg.train.max_images]
    fp = _split_fingerprint({"fingerprint": ds.fingerprint}, entries, split)
    cfgd = cfg.to_dict()
    taps = cfg.filter_size ** 2
    if resume:
        if checkpoint is None:
            raise ValueError("--resume requires --checkpoint")
        if Path(checkpoint).exists():
            acc = NormalEquationAccumulator.load(checkpoint, cfgd, fp)
            log.info("resumed checkpoint: %d images done", len(acc.completed))
        else:
            acc = NormalEquationAccumulator(cfg.filter_count, taps)
    else:
        acc = NormalEquationAccumulator(cfg.filter_count, taps)
    done = set(acc.completed)
    t0 = time.perf_counter()
    since_ckpt = 0
    for idx, e in enumerate(entries):
        if e["image_id"] in done:
            continue
        if cfg.train.max_samples and acc.accepted >= cfg.train.max_samples:
            break
        lr, hr = ds.load_pair(e, cfg.scale)
        rng = np.random.default_rng([cfg.train.seed, idx])
        remaining = (cfg.train.max_samples - acc.accepted) if cfg.train.max_samples else None
        accumulate_image(acc, lr, hr, cfg, rng, remaining)
        acc.images += 1
        acc.completed.append(e["image_id"])
        since_ckpt += 1
        ckpt_state = "off"
        if checkpoint and since_ckpt >= cfg.train.checkpoint_every:
            acc.save(checkpoint, cfgd, fp, cfg.train.seed)
            since_ckpt, ckpt_state = 0, "saved"
        el = time.perf_counter() - t0
        rec = dict(event="train_progress", processed_images=acc.images,
                   accepted_samples=acc.accepted, rejected_samples=acc.rejected,
                   active_buckets=int((acc.counts > 0).sum()),
                   empty_buckets=int((acc.counts == 0).sum()), elapsed_s=round(el, 3),
                   samples_per_s=round(acc.accepted / el, 1) if el > 0 else None,
                   checkpoint=ckpt_state)
        log.info(json.dumps(rec))
        if progress:
            progress(rec)
    if checkpoint:
        acc.save(checkpoint, cfgd, fp, cfg.train.seed)
    if acc.accepted == 0:
        raise ValueError("no training samples were accumulated (images too small?)")
    model = model_from_accumulator(acc, cfg, fp)
    if output:
        from .model import save_model
        save_model(model, output)
    return model


def model_from_accumulator(acc: NormalEquationAccumulator, cfg: RaisrConfig, fingerprint: str) -> RaisrModel:
    W, stats = solve_filter_bank(acc.Q, acc.V, acc.counts, acc.target_sq, cfg)
    f = cfg.features
    shape = (f.angle_bins, f.strength_bins, f.coherence_bins, cfg.pixel_types,
             cfg.filter_size, cfg.filter_size)
    meta = build_metadata(cfg, fingerprint, acc.accepted,
                          extra=dict(training_images=acc.images, rejected_samples=acc.rejected,
                                     subsampled_out_samples=acc.subsampled_out))
    return RaisrModel(weights=W.reshape(shape), metadata=meta, stats=stats)


def _split_fingerprint(manifest: dict, entries: list[dict], split: str) -> str:
    import hashlib
    key = [manifest["fingerprint"], split, [e.get("image_id", e.get("id")) for e in entries]]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()
