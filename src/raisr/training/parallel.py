"""Parallel bounded-memory accumulation with deterministic, chunk-ordered reduction and committed checkpoints.

* Work unit = (image x transform). Units are split into FIXED-SIZE chunks (chunk_images) that do not depend on the
  worker count; every chunk is accumulated in a worker-local PolyAccumulator and merged into the global accumulator in
  chunk order, so the floating-point reduction order -- and therefore the result -- is independent of `workers`.
* A checkpoint is written only after a chunk is fully merged (atomic replace). A killed run therefore either repeats an
  uncommitted chunk or continues after a fully committed one; completed ids prevent double merging.
* `spawn` start method (Windows-compatible, no implicit fork). BLAS threads are limited per worker.
"""
from __future__ import annotations

import contextlib
import json
import logging
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..datasets.paired import open_dataset
from ..polyphase.accumulator import PolyAccumulator, PolyCheckpointError
from ..polyphase.config import PolyphaseConfig, polyphase_config_from_dict
from .streaming import accumulate_unit, estimate_worker_bytes, unit_id

log = logging.getLogger("raisr.training")


class MemoryBudgetError(RuntimeError):
    pass


class SimulatedInterrupt(RuntimeError):
    """Raised by stop_after_chunks (tests of checkpoint recovery)."""


def _blas_limit(n):
    if not n:
        return contextlib.nullcontext()
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=n)


def _work_chunk(args):
    cfg_dict, dataset_path, units, blas_threads = args
    cfg = polyphase_config_from_dict(cfg_dict)
    ds = open_dataset(dataset_path)
    acc = PolyAccumulator(cfg.hash_count, cfg.taps, cfg.hash_granularity)
    with _blas_limit(blas_threads):
        for index, entry, t in units:
            lr, hr = ds.load_pair(entry, 2, t)
            before = acc.counts.copy()
            accumulate_unit(acc, lr, hr, cfg, np.random.default_rng([cfg.train.seed, index]))
            acc.commit_image(unit_id(entry["image_id"], t), before)
    return acc


def plan_units(cfg: PolyphaseConfig, ds, split: str, transforms=(0,)):
    entries = ds.entries(split, for_training=True)
    if cfg.train.max_images:
        entries = entries[:cfg.train.max_images]
    units, i = [], 0
    for e in entries:
        for t in transforms:
            units.append((i, e, t))
            i += 1
    return entries, units


def fingerprint_units(ds, units, split) -> str:
    import hashlib
    return hashlib.sha256(json.dumps([ds.fingerprint, split, [unit_id(e["image_id"], t) for _, e, t in units]])
                          .encode()).hexdigest()


def run_accumulation(cfg: PolyphaseConfig, dataset_path, split="train", *, workers=1, blas_threads=None,
                     memory_budget_mb=None, chunk_images=4, checkpoint=None, resume=False, transforms=(0,),
                     compat_extra=None, progress=None, stop_after_chunks=None):
    """-> (accumulator, info). `cfg` must carry frozen thresholds."""
    from ..polyphase.trainer import checkpoint_compat
    ds = open_dataset(dataset_path)
    entries, units = plan_units(cfg, ds, split, transforms)
    if not units:
        raise ValueError(f"no images in split {split!r}")
    fp = fingerprint_units(ds, units, split)
    compat = dict(checkpoint_compat(cfg, transforms), **(compat_extra or {}))
    # ---- memory budget (estimated BEFORE starting) ----
    probe_lr = 0
    for _, e, t in units[:3]:
        lr, _ = ds.load_pair(e, 2, t)
        probe_lr = max(probe_lr, lr.shape[0] * lr.shape[1])
    est = estimate_worker_bytes(cfg, probe_lr)
    eff_workers = max(1, min(workers, len(units)))
    if memory_budget_mb:
        budget = memory_budget_mb * 2 ** 20
        if est > budget:
            raise MemoryBudgetError(f"one worker needs ~{est / 2**20:.0f} MiB (> budget {memory_budget_mb} MiB); "
                                    f"reduce train.batch_size / image size or raise --memory-budget")
        fit = max(1, int(budget // est))
        if fit < eff_workers:
            log.warning(json.dumps(dict(event="workers_reduced", requested=eff_workers, allowed=fit,
                                        estimate_mib_per_worker=round(est / 2**20, 1))))
            eff_workers = fit
    if resume:
        if checkpoint is None:
            raise ValueError("--resume requires --checkpoint")
        acc = PolyAccumulator.load(checkpoint, compat, fp) if Path(checkpoint).exists() else \
            PolyAccumulator(cfg.hash_count, cfg.taps, cfg.hash_granularity)
    else:
        acc = PolyAccumulator(cfg.hash_count, cfg.taps, cfg.hash_granularity)
    done = set(acc.completed)
    todo = [u for u in units if unit_id(u[1]["image_id"], u[2]) not in done]
    chunks = [todo[i:i + chunk_images] for i in range(0, len(todo), chunk_images)]
    t0, n_chunks_done, ckpt_s = time.perf_counter(), 0, 0.0
    ex = None
    if eff_workers > 1:
        # children inherit env at spawn: the only reliable way to cap BLAS threads before numpy loads there
        env_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        saved = {k: os.environ.get(k) for k in env_keys}
        for k in env_keys:
            os.environ[k] = str(blas_threads or 1)
        ex = ProcessPoolExecutor(max_workers=eff_workers, mp_context=mp.get_context("spawn"))
    try:
        cfg_dict = cfg.to_dict()
        tasks = [(cfg_dict, str(dataset_path), c, blas_threads if eff_workers == 1 else (blas_threads or 1))
                 for c in chunks]
        results = ex.map(_work_chunk, tasks) if ex else (_work_chunk(t) for t in tasks)
        for chunk, part in zip(chunks, results):
            if cfg.train.max_samples and acc.accepted >= cfg.train.max_samples:
                break                                  # limit applied at unit granularity, in merge order
            acc.merge(part)
            n_chunks_done += 1
            state = "off"
            if checkpoint:
                tc = time.perf_counter()
                acc.save(checkpoint, compat, fp, cfg.train.seed)
                ckpt_s += time.perf_counter() - tc
                state = "saved"
            el = time.perf_counter() - t0
            rec = dict(event="accumulate_progress", split=split, processed_images=len(acc.completed),
                       total_eligible_images=len(units), accepted_samples=acc.accepted,
                       rejected_samples=acc.rejected, samples_per_s=round(acc.accepted / el, 1) if el else None,
                       elapsed_s=round(el, 2),
                       eta_s=round(el / max(len(acc.completed) - len(done), 1) * (len(units) - len(acc.completed)), 1),
                       active_buckets=int((acc.counts > 0).sum()), checkpoint=state, workers=eff_workers)
            log.info(json.dumps(rec))
            if progress:
                progress(rec)
            if stop_after_chunks and n_chunks_done >= stop_after_chunks:
                raise SimulatedInterrupt(f"simulated interruption after {n_chunks_done} committed chunks")
    finally:
        if ex:
            ex.shutdown(wait=True, cancel_futures=True)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    info = dict(fingerprint=fp, workers=eff_workers, requested_workers=workers, blas_threads=blas_threads,
                chunk_images=chunk_images, units=len(units), resumed_units=len(done),
                estimate_worker_mib=round(est / 2**20, 2), elapsed_s=round(time.perf_counter() - t0, 3),
                checkpoint_write_s=round(ckpt_s, 4), compat=compat, entries=[e["image_id"] for e in entries])
    return acc, info
