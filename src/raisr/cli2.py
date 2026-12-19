"""Phase 2 CLI commands (registered by raisr.cli.build_parser). Each returns an exit code; errors raise ValueError etc."""
from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path


def _json(o, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(o, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
                          encoding="utf-8")


def cmd_prepare_manifest(args) -> int:
    from .datasets.build import build_manifest
    m = build_manifest(args.dataset_type, args.input, args.output, lr_input=args.lr_input, name=args.dataset_name,
                       category=args.category, val_fraction=args.val_fraction, test_fraction=args.test_fraction,
                       seed=args.seed, degradation=args.degradation, compute_hashes=not args.no_hashes)
    print(f"manifest {args.output}: {len(m.records)} records fingerprint={m.fingerprint()[:12]} "
          f"splits={ {s: len(m.select(s)) for s in ('train', 'val', 'test')} }")
    return 0


def cmd_validate_dataset(args) -> int:
    from .datasets.deduplication import find_duplicates, find_leakage
    from .datasets.manifest import Manifest
    from .datasets.validation import validate_manifest
    m = Manifest.load(args.manifest)
    rep = validate_manifest(m, args.scale, compute_hashes=True)
    rep["leakage"] = find_leakage(m, args.perceptual) if args.check_duplicates else None
    rep["duplicates"] = find_duplicates(m, args.perceptual) if args.check_duplicates else None
    rep["ok"] = bool(rep["ok"] and not rep["leakage"])
    _json(rep, Path(args.output) / "validation_report.json")
    c = rep["counts"]
    print(f"records={c['records']} errors={c['errors']} warnings={c['warnings']} "
          f"leakage={'n/a' if rep['leakage'] is None else len(rep['leakage'])} -> "
          f"{'OK' if rep['ok'] else 'FAILED'}  ({Path(args.output) / 'validation_report.json'})")
    return 0 if rep["ok"] else 3


def _pcfg(path, need_thresholds=False):
    from .polyphase.config import load_polyphase_config
    return load_polyphase_config(path, need_thresholds=need_thresholds)


def cmd_calibrate_phase2(args) -> int:
    from .datasets.paired import open_dataset
    from .training.calibration import calibrate_streaming
    cfg = _pcfg(args.config)
    fixed = None
    if args.strategy == "fixed":
        fixed = ([float(v) for v in args.fixed_strength.split(",") if v], [float(v) for v in args.fixed_coherence.split(",") if v])
    r = calibrate_streaming(cfg, open_dataset(args.dataset), args.strategy, max_images=args.max_images,
                            phase0_config=args.phase0_config, thresholds_file=args.from_thresholds, fixed=fixed,
                            output=args.output)
    print(f"{args.strategy}: strength {['%.3g' % v for v in r['strength_thresholds']]} "
          f"coherence {['%.4g' % v for v in r['coherence_thresholds']]} -> {args.output}")
    return 0


def _transforms(s):
    return tuple(int(t) for t in s.split(",")) if s else (0,)


def cmd_accumulate(args) -> int:
    from .datasets.paired import open_dataset
    from .polyphase.config import resolve_thresholds
    from .training.cache import AccumulatorCache, base_key
    from .training.parallel import fingerprint_units, plan_units, run_accumulation
    from .training.streaming import unit_id
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    cfg = resolve_thresholds(_pcfg(args.config), args.thresholds)
    tr = _transforms(args.augment)
    ds = open_dataset(args.dataset)
    _, units = plan_units(cfg, ds, args.split, tr)
    key = base_key(cfg, ds.fingerprint, args.split, [unit_id(e["image_id"], t) for _, e, t in units], tr)
    cache = AccumulatorCache(args.cache_dir) if args.cache_dir else None
    if cache and not args.resume:
        acc, how = cache.lookup(key, cfg.filter_size)
        if acc is not None:
            acc.save(args.output, {}, ds.fingerprint, cfg.train.seed, extra=dict(config=cfg.to_dict(), cache_key=key, cache=how))
            print(f"accumulator cache hit ({how}) -> {args.output}")
            return 0
    acc, info = run_accumulation(cfg, args.dataset, args.split, workers=args.workers, blas_threads=args.blas_threads,
                                 memory_budget_mb=args.memory_budget, chunk_images=args.chunk_images,
                                 checkpoint=args.checkpoint, resume=args.resume, transforms=tr)
    extra = dict(config=cfg.to_dict(), cache_key=key, run=dict(workers=info["workers"], blas_threads=info["blas_threads"],
                                                               elapsed_s=info["elapsed_s"], units=info["units"]))
    acc.save(args.output, info["compat"], info["fingerprint"], cfg.train.seed, extra=extra)
    if cache:
        cache.store(key, cfg.filter_size, acc, info["compat"], info["fingerprint"], cfg.train.seed)
    print(f"accumulated {acc.images} units, {acc.accepted} samples (rejected {acc.rejected}) workers={info['workers']} "
          f"in {info['elapsed_s']}s -> {args.output}")
    return 0


def cmd_solve(args) -> int:
    from .polyphase.accumulator import PolyAccumulator
    from .polyphase.config import polyphase_config_from_dict
    from .polyphase.model import save_polyphase_model
    from .training.solve import solver_spec, solve_model
    acc, meta = PolyAccumulator.read(args.accumulator)
    acc_extra = meta.get("extra", {})
    cfgd = acc_extra.get("config")
    if cfgd is None:
        raise ValueError("accumulator has no embedded configuration (create it with `raisr accumulate`)")
    cfg = polyphase_config_from_dict(cfgd)
    spec = solver_spec(args.solver, args.regularization, prior=args.prior_strength, dc=args.dc_constraint,
                       first_moment=args.first_moment, min_samples=args.min_samples or cfg.solver.min_samples, max_cond=args.max_cond,
                       min_rank_fraction=args.min_rank_fraction)
    # Carry projection info from accumulator into model metadata
    proj_keys = ("projected_from", "projected_to", "tap_offsets_x", "tap_offsets_y", "projection_tap_indices")
    solve_extra = {k: acc_extra[k] for k in proj_keys if k in acc_extra}
    if "tap_offsets_x" in solve_extra and "tap_offsets_y" in solve_extra:
        solve_extra["sparse_offsets"] = [[x, y] for x, y in zip(solve_extra["tap_offsets_x"], solve_extra["tap_offsets_y"])]
    solve_extra["accumulator_cache_key"] = acc_extra.get("cache_key")
    m = solve_model(acc, cfg, spec, meta["manifest_fingerprint"], solve_extra)
    save_polyphase_model(m, args.output)
    fb = m.stats["fallback"]
    print(f"solved {m.variant}: solver={spec.mode} reg={spec.regularization} dc={spec.dc or spec.mode == 'dc'} "
          f"fm={spec.first_moment} prior={spec.prior_strength} direct={int((fb == 0).sum())}/{fb.size} "
          f"max|coef|={abs(m.weights).max():.3f} -> {args.output}")
    return 0


def cmd_analyze_buckets(args) -> int:
    from .datasets.paired import open_dataset
    from .polyphase.accumulator import PolyAccumulator
    from .polyphase.model import load_polyphase_model
    from .training import conditioning as C
    model = load_polyphase_model(args.model)
    usage = C.bucket_usage(model, open_dataset(args.dataset), args.split, args.max_images) if args.dataset else None
    if args.accumulator:
        acc, _ = PolyAccumulator.read(args.accumulator)
        val = None
        if args.dataset:
            pass
        rows = C.bucket_table(acc, model, model.metadata["solver_configuration"]["min_samples"], usage, val)
    else:
        rows = C.bucket_table_from_model(model, usage)
    out = Path(args.output)
    C.write_csv(rows, out / "bucket_statistics.csv")
    s = C.summary(rows, model.hash_granularity == "lr_pixel", model.hash_count)
    w = [r["coeff_max_abs"] for r in rows]
    s["max_abs_coefficient_percentiles_unweighted"] = C.weighted_percentiles(w, [1] * len(w))
    if usage is not None:
        s["max_abs_coefficient_percentiles_usage_weighted"] = C.weighted_percentiles(w, [r["eval_usage_pixels"] for r in rows])
    _json(s, out / "bucket_summary.json")
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, dict)}, indent=1))
    return 0


def cmd_analyze_conditioning(args) -> int:
    import numpy as np
    from .polyphase.accumulator import PolyAccumulator
    from .training import conditioning as C
    acc, meta = PolyAccumulator.read(args.accumulator)
    rows = C.bucket_table(acc, None, args.min_samples)
    out = Path(args.output)
    C.write_csv(rows, out / "conditioning.csv")
    conds = np.array([r["cond"] for r in rows if r["rank"] > 0])
    s = dict(buckets=acc.hash_count, shared=acc.shared, taps=acc.taps, rank_deficient=sum(r["rank_deficient"] for r in rows),
             poorly_conditioned=sum(r["poorly_conditioned"] for r in rows),
             cond_percentiles={str(q): float(np.percentile(conds, q)) for q in (0, 50, 90, 99, 100)} if conds.size else {},
             samples_per_tap_min=min(r["samples_per_tap"] for r in rows), accepted=acc.accepted)
    _json(s, out / "conditioning_summary.json")
    print(json.dumps(s, indent=1))
    return 0


def cmd_project_accumulator(args) -> int:
    import numpy as np
    from .polyphase.accumulator import PolyAccumulator
    from .polyphase.kernel_support import D13, S25

    acc, meta = PolyAccumulator.read(args.accumulator)

    if args.support == "d13":
        target_ks = D13
        source_ks = S25
    else:
        raise ValueError(f"unsupported target support: {args.support}")

    if acc.taps != source_ks.tap_count:
        raise ValueError(
            f"accumulator has {acc.taps} taps; expected {source_ks.tap_count} for {source_ks.name}→{target_ks.name} projection"
        )

    # Build index map: position of each D13 offset within S25 canonical ordering
    source_offset_index = {off: i for i, off in enumerate(source_ks.offsets)}
    tap_indices = np.array([source_offset_index[off] for off in target_ks.offsets], dtype=np.intp)

    proj = acc.project(tap_indices)

    # Patch config in extra to record the projection
    extra = dict(meta.get("extra", {}))
    extra["projected_from"] = source_ks.name
    extra["projected_to"] = target_ks.name
    extra["projection_tap_indices"] = tap_indices.tolist()
    extra["tap_offsets_x"] = [off[0] for off in target_ks.offsets]
    extra["tap_offsets_y"] = [off[1] for off in target_ks.offsets]

    proj.save(args.output, meta.get("compat", {}), meta["manifest_fingerprint"],
              meta.get("rng", {}).get("seed", 42), extra=extra)

    print(f"projected {source_ks.name}({acc.taps} taps) -> {target_ks.name}({proj.taps} taps) "
          f"tap_indices={tap_indices.tolist()} -> {args.output}")
    return 0


def cmd_inspect_checkpoint(args) -> int:
    from .polyphase.accumulator import PolyAccumulator
    acc, meta = PolyAccumulator.read(args.accumulator)
    d = dict(version=meta["format_version"], granularity=meta["granularity"], hash_count=meta["hash_count"], taps=meta["taps"],
             images=meta["images"], accepted=meta["accepted"], rejected=meta["rejected"], completed=len(meta["completed"]),
             manifest_fingerprint=meta["manifest_fingerprint"], rng=meta.get("rng"),
             compat_keys=sorted(meta["compat"]), empty_buckets=int((acc.counts == 0).sum()),
             weighted=bool((acc.weight_sum != acc.counts).any()))
    print(json.dumps(d, indent=1))
    return 0


def cmd_compare_phase2(args) -> int:
    from .quality.evaluate import evaluate_models
    r = evaluate_models(args.dataset, args.models, args.output, split=args.split, border=args.border,
                        backend=args.backend, tile_rows=args.tile_size, max_images=args.max_images,
                        bootstrap_iterations=args.bootstrap_iterations, seed=args.seed, noise=args.noise)
    for m, d in r["aggregate"].items():
        print(f"{m:36s} luma PSNR={d['luma_border_psnr']:.3f} SSIM={d['luma_border_ssim']:.4f}")
    ref = r["meta"]["reference"]
    for m, d in r["confidence_intervals"].items():
        p, s = d["luma_border_psnr"], d["luma_border_ssim"]
        print(f"{m} vs {ref}: dPSNR {p['mean_diff']:+.3f} [{p['ci_low']:+.3f},{p['ci_high']:+.3f}] {p['status']} | "
              f"dSSIM {s['mean_diff']:+.4f} [{s['ci_low']:+.4f},{s['ci_high']:+.4f}] {s['status']}")
    print(f"artifacts -> {args.output}")
    return 0


def register(sub, add):
    sp = add("validate-dataset", cmd_validate_dataset, "Validate a Phase 2 JSONL manifest (files, sizes, duplicates, leakage).")
    sp.add_argument("--manifest", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--scale", type=int, default=2)
    sp.add_argument("--check-duplicates", action="store_true", help="exact + decoded-pixel duplicates and split leakage")
    sp.add_argument("--perceptual", action="store_true", help="also near-duplicate detection (average hash)")

    sp = add("accumulate", cmd_accumulate, "Accumulate normal equations (parallel, checkpointed, cacheable).")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--config", required=True)
    sp.add_argument("--thresholds", default=None)
    sp.add_argument("--output", required=True, help="accumulator .npz")
    sp.add_argument("--split", default="train")
    sp.add_argument("--workers", type=int, default=1)
    sp.add_argument("--blas-threads", type=int, default=None)
    sp.add_argument("--memory-budget", type=int, default=None, help="MiB, enforced from a per-worker estimate")
    sp.add_argument("--chunk-images", type=int, default=4)
    sp.add_argument("--augment", default="", help="comma list of transform ids 0..7 (default 0 = identity)")
    sp.add_argument("--checkpoint", default=None)
    sp.add_argument("--resume", action="store_true")
    sp.add_argument("--cache-dir", default=None)
    sp.add_argument("--verbose", action="store_true")

    sp = add("solve", cmd_solve, "Solve filters from a stored accumulator (no features/patches recomputed).")
    sp.add_argument("--accumulator", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--solver", default="reference", choices=["reference", "tikhonov", "dc", "prior"])
    sp.add_argument("--regularization", type=float, default=0.0)
    sp.add_argument("--prior-strength", type=float, default=0.0, help="bilinear-prior strength (solver 'prior')")
    sp.add_argument("--dc-constraint", action="store_true")
    sp.add_argument("--first-moment", action="store_true")
    sp.add_argument("--min-samples", type=int, default=None, help="default: the value in the accumulator's config")
    sp.add_argument("--max-cond", type=float, default=0.0)
    sp.add_argument("--min-rank-fraction", type=float, default=0.0)

    sp = add("analyze-buckets", cmd_analyze_buckets, "Bucket occupancy, fallback and coverage analysis of a model.")
    sp.add_argument("--model", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--accumulator", default=None, help="adds Q diagnostics and contributing-image counts")
    sp.add_argument("--dataset", default=None, help="adds evaluation-time usage / direct-filter coverage")
    sp.add_argument("--split", default="val")
    sp.add_argument("--max-images", type=int, default=0)

    sp = add("analyze-conditioning", cmd_analyze_conditioning, "Rank / condition number of every normal-equation matrix.")
    sp.add_argument("--accumulator", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--min-samples", type=int, default=1000)

    sp = add("inspect-checkpoint", cmd_inspect_checkpoint, "Inspect an accumulator / checkpoint file.")
    sp.add_argument("--accumulator", required=True)

    sp = add("project-accumulator", cmd_project_accumulator,
             "Project a dense accumulator to a sparse kernel support (e.g. S25→D13).")
    sp.add_argument("--accumulator", required=True, help="source accumulator .npz")
    sp.add_argument("--support", required=True, choices=["d13"], help="target kernel support")
    sp.add_argument("--output", required=True, help="projected accumulator .npz")
