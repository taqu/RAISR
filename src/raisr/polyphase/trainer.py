"""Direct LR-domain training: V2 (HR features, per-phase hashes) and V3 (shared LR features)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from ..color import luma
from ..dataset import load_manifest, load_pair, select_entries
from .accumulator import PolyAccumulator
from .config import PolyphaseConfig, resolve_thresholds
from .features import compute_hashes
from .filter_conversion import bilinear_phase_filters
from .model import PolyphaseModel, build_metadata, save_polyphase_model
from .patches import hr_targets, iter_sample_batches, select_pixels
from .solver import bank_to_model_arrays, solve_bank

log = logging.getLogger("raisr.polyphase.train")


def checkpoint_compat(cfg: PolyphaseConfig, transforms=(0,)) -> dict:
    f = cfg.features
    return dict(variant=cfg.variant, filter_domain="lr", feature_domain=f.domain, hash_mode=f.hash_mode,
                hash_granularity=cfg.hash_granularity, filter_size=cfg.filter_size,
                hash_config=[f.angle_bins, f.strength_bins, f.coherence_bins],
                thresholds=[list(f.strength_thresholds), list(f.coherence_thresholds)],
                gradient=[f.gradient_operator, f.gradient_window, f.gaussian_sigma, f.flat_epsilon,
                          f.tensor_snap_rel],
                coordinate_convention=cfg.coordinate_convention, interpolation=cfg.interpolation,
                sampling=dataclasses.asdict(cfg.sampling), margin=cfg.margin, augmentation=list(transforms),
                accumulator_layout="shared(hash,T,T|T,4)" if cfg.hash_granularity == "lr_pixel"
                else "per_phase(hash,4,T,T|4,T)",
                seed=cfg.train.seed, max_pixels_per_image=cfg.train.max_pixels_per_image,
                degradation=cfg.degradation.__dict__ if hasattr(cfg.degradation, "__dict__") else {})


def accumulate_image(acc: PolyAccumulator, lr_rgb, hr_rgb, cfg: PolyphaseConfig, rng, remaining=None) -> int:
    """Single-unit accumulation (delegates to the Phase 2 streaming implementation)."""
    from ..training.streaming import accumulate_unit
    return accumulate_unit(acc, lr_rgb, hr_rgb, cfg, rng)


def solve_accumulator(acc: PolyAccumulator, cfg: PolyphaseConfig):
    f = cfg.features
    A, S, C = f.angle_bins, f.strength_bins, f.coherence_bins
    T = acc.taps  # use actual accumulator taps, not cfg (supports sparse projected accumulators)
    if T == cfg.taps:
        bil = bilinear_phase_filters(cfg.filter_size)
    else:
        # Sparse kernel: bilinear prior is not defined for non-square tap sets;
        # zero prior is used (solve_bank handles zero prior correctly as unregularized LS).
        bil = np.zeros((4, T))
    if acc.shared:
        Q = acc.Q.reshape(A, S, C, 1, T, T)
        V = acc.V.reshape(A, S, C, 1, T, 4)
        n, ysq = acc.counts.reshape(A, S, C, 1), acc.target_sq.reshape(A, S, C, 1, 4)
    else:
        Q = acc.Q.reshape(A, S, C, 4, T, T)
        V = acc.V.reshape(A, S, C, 4, T, 1)
        n, ysq = acc.counts.reshape(A, S, C, 4), acc.target_sq.reshape(A, S, C, 4, 1)
    W, st = solve_bank(Q, V, n, ysq, cfg.solver, bil, A, S, C)
    return bank_to_model_arrays(W, st, n, acc.shared)


def model_from_accumulator(acc: PolyAccumulator, cfg: PolyphaseConfig, fingerprint: str,
                           dataset_degradations=None) -> PolyphaseModel:
    weights, stats = solve_accumulator(acc, cfg)
    meta = build_metadata(cfg, "direct_training", fingerprint, acc.accepted,
                          extra=dict(training_images=acc.images, rejected_samples=acc.rejected,
                                     subsampled_out_samples=acc.subsampled_out,
                                     sample_unit="LR pixel (4 HR targets)",
                                     dataset_pair_generation=dataset_degradations or []),
                          tap_count=acc.taps)
    return PolyphaseModel(weights, meta, stats)


def _fingerprint(manifest, entries, split):
    return hashlib.sha256(json.dumps([manifest["fingerprint"], split, [e["id"] for e in entries]]).encode()).hexdigest()


def train(cfg: PolyphaseConfig, dataset_dir, output=None, split="train", checkpoint=None, resume=False,
          thresholds_file=None, progress=None, workers=1, blas_threads=None, memory_budget_mb=None,
          transforms=(0,), chunk_images=None) -> PolyphaseModel:
    """Phase 1 entry point, now a thin wrapper over the Phase 2 engine (one implementation of accumulation).
    chunk_images defaults to train.checkpoint_every so checkpoints keep their Phase 1 cadence."""
    from ..training.parallel import run_accumulation
    cfg = resolve_thresholds(cfg, thresholds_file)
    acc, info = run_accumulation(cfg, dataset_dir, split, workers=workers, blas_threads=blas_threads,
                                 memory_budget_mb=memory_budget_mb, transforms=transforms,
                                 chunk_images=chunk_images or max(1, cfg.train.checkpoint_every),
                                 checkpoint=checkpoint, resume=resume, progress=progress)
    if acc.accepted == 0:
        raise ValueError("no training samples were accumulated (images too small?)")
    from ..datasets.paired import open_dataset
    ds = open_dataset(dataset_dir)
    degs = sorted({json.dumps(e["degradation"], sort_keys=True) for e in ds.entries(split)
                   if e["image_id"] in set(info["entries"])})
    model = model_from_accumulator(acc, cfg, info["fingerprint"], [json.loads(d) for d in degs])
    if output:
        save_polyphase_model(model, output)
    return model
