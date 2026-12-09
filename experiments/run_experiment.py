"""Build one polyphase model for an experiment: calibrate -> accumulate (cached) -> solve. Reusable by the suite runner.

Selection policy (spec 26/29): experiments are evaluated on the VALIDATION split; only stage J touches the test split.
"""
from __future__ import annotations

import dataclasses
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from raisr.datasets.manifest import Manifest                                    # noqa: E402
from raisr.datasets.paired import open_dataset                                  # noqa: E402
from raisr.polyphase.config import load_polyphase_config                        # noqa: E402
from raisr.polyphase.model import save_polyphase_model                          # noqa: E402
from raisr.training.cache import AccumulatorCache, base_key                     # noqa: E402
from raisr.training.calibration import calibrate_streaming                      # noqa: E402
from raisr.training.parallel import plan_units, run_accumulation                # noqa: E402
from raisr.training.solve import config_fingerprint, solve_model, solver_spec   # noqa: E402
from raisr.training.streaming import unit_id                                    # noqa: E402

MODELS = ROOT / "configs" / "phase2" / "models"


def subset_manifest(manifest_path: Path, n_train: int, out: Path, seed: int = 0) -> Path:
    """Nested training subsets: first n of one seeded permutation of the training ids (val/test untouched)."""
    import numpy as np
    m = Manifest.load(manifest_path)
    tr = sorted(r["image_id"] for r in m.records if r["split"] == "train")
    order = np.random.default_rng(seed).permutation(len(tr))
    keep = {tr[i] for i in order[:n_train]}
    recs = [r for r in m.records if r["split"] != "train" or r["image_id"] in keep]
    out.parent.mkdir(parents=True, exist_ok=True)
    Manifest(recs, m.root).save(out)
    return out


def build_model(spec: dict, manifest: Path, workdir: Path, *, workers: int = 2, cache: AccumulatorCache | None = None) -> dict:
    """spec keys: tag, config (stem in configs/phase2/models), calib (quantile|phase0|phase1|fixed|config), solver
    (reference|tikhonov|dc|prior), strength, prior, dc, first_moment, margin, train_images, transforms, sampling."""
    workdir.mkdir(parents=True, exist_ok=True)
    tag = spec["tag"]
    out = workdir / f"{tag}.npz"
    cfg = load_polyphase_config(MODELS / f"{spec['config']}.toml", need_thresholds=False)
    if spec.get("margin"):
        cfg = dataclasses.replace(cfg, sampling=dataclasses.replace(cfg.sampling, margin=spec["margin"]))
    mpath = Path(manifest)
    if spec.get("train_images"):
        mpath = subset_manifest(mpath, spec["train_images"], workdir / "subsets" / f"n{spec['train_images']}.jsonl")
    ds = open_dataset(mpath)
    t0 = time.perf_counter()
    cal = None
    if cfg.features.threshold_mode == "file":
        strat = spec.get("calib", "quantile")
        thr = workdir / "thresholds" / f"{spec['config']}_{strat}_n{spec.get('train_images', 0)}.json"
        thr.parent.mkdir(parents=True, exist_ok=True)
        if not thr.exists():
            kw = {}
            if strat == "phase1":
                kw["thresholds_file"] = ROOT / "outputs/phase1/calibration/thresholds.json"
            cal = calibrate_streaming(cfg, ds, strat, output=thr, **kw)
        cfg = cfg.with_thresholds(*__import__("raisr.polyphase.config", fromlist=["x"]).load_thresholds_file(thr))
    cfg = dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, seed=spec.get("seed", 42)))
    if spec.get("sampling"):
        cfg = dataclasses.replace(cfg, sampling=dataclasses.replace(cfg.sampling, **spec["sampling"]))
    cfg = cfg.validate()
    tr = tuple(spec.get("transforms", (0,)))
    _, units = plan_units(cfg, ds, "train", tr)
    key = base_key(cfg, ds.fingerprint, "train", [unit_id(e["image_id"], t) for _, e, t in units], tr)
    acc, how, info = None, "miss", None
    if cache is not None:
        acc, how = cache.lookup(key, cfg.filter_size)
    if acc is None:
        acc, info = run_accumulation(cfg, mpath, "train", workers=workers, blas_threads=1, chunk_images=8, transforms=tr)
        if cache is not None:
            cache.store(key, cfg.filter_size, acc, info["compat"], info["fingerprint"], cfg.train.seed)
    t_acc = time.perf_counter() - t0
    sp = solver_spec(spec.get("solver", "reference"), spec.get("strength", 0.0), prior=spec.get("prior", 0.0),
                     dc=spec.get("dc", False), first_moment=spec.get("first_moment", False),
                     min_samples=spec.get("min_samples", cfg.solver.min_samples), max_cond=spec.get("max_cond", 0.0),
                     min_rank_fraction=spec.get("min_rank_fraction", 0.0))
    t1 = time.perf_counter()
    model = solve_model(acc, cfg, sp, ds.fingerprint, extra=dict(experiment=dict(tag=tag, cache=how, spec=spec)))
    t_solve = time.perf_counter() - t1
    save_polyphase_model(model, out)
    st = model.stats["fallback"]
    rec = dict(tag=tag, model=str(out), variant=model.variant, config_fingerprint=config_fingerprint(cfg),
               model_fingerprint=model.metadata["model_fingerprint"], dataset_fingerprint=ds.fingerprint,
               cache=how, accumulate_s=round(t_acc, 2), solve_s=round(t_solve, 2), samples=int(acc.accepted),
               images=int(acc.images), direct_filters=int((st == 0).sum()), filters=int(st.size),
               max_abs_coef=float(abs(model.weights).max()), spec=spec, status="completed")
    (workdir / f"{tag}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    (workdir / f"{tag}.config.json").write_text(json.dumps(cfg.to_dict(), indent=2, default=str), encoding="utf-8")
    return rec


def environment() -> dict:
    import numpy
    import scipy
    return dict(python=sys.version.split()[0], platform=platform.platform(), numpy=numpy.__version__, scipy=scipy.__version__)
