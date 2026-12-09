"""`raisr` command-line interface."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from .config import ConfigError, load_config

DEFAULT_CONFIG = "configs/original_x2.toml"


def _cfg(args):
    return load_config(args.config)


def cmd_prepare(args) -> int:
    if args.dataset_type:
        from .cli2 import cmd_prepare_manifest
        return cmd_prepare_manifest(args)
    from .dataset import prepare_dataset
    m = prepare_dataset(args.input, args.output, _cfg(args), lr_dir=args.lr_input, split=args.split)
    counts = {}
    for e in m["entries"]:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    print(f"prepared {len(m['entries'])} images -> {args.output}  splits={counts}  "
          f"fingerprint={m['fingerprint'][:12]}")
    return 0


def cmd_train(args) -> int:
    from .polyphase.config import is_polyphase_toml
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
    if is_polyphase_toml(args.config):
        from .polyphase.config import load_polyphase_config
        from .polyphase.trainer import train as ptrain
        pcfg = load_polyphase_config(args.config, need_thresholds=False)
        model = ptrain(pcfg, args.dataset, args.output, split=args.split, checkpoint=args.checkpoint,
                       resume=args.resume, thresholds_file=args.thresholds, workers=args.workers,
                       blas_threads=args.blas_threads, memory_budget_mb=args.memory_budget)
        st = model.stats["fallback"]
        print(f"trained {model.variant} model: samples={model.metadata['training_sample_count']} "
              f"images={model.metadata['training_images']} exact-hash filters={int((st == 0).sum())}/{st.size} "
              f"-> {args.output}")
        return 0
    if args.thresholds:
        raise ValueError("--thresholds applies to polyphase (algorithm = 'raisr_polyphase') configs only")
    from .trainer import train
    cfg = _cfg(args)
    model = train(cfg, args.dataset, args.output, split=args.split, checkpoint=args.checkpoint,
                  resume=args.resume,
                  progress=None if args.verbose else None)
    st = model.stats["fallback"]
    print(f"trained model: samples={model.metadata['training_samples']} "
          f"images={model.metadata['training_images']} own-buckets={int((st == 0).sum())}/{st.size} "
          f"-> {args.output}")
    return 0


def cmd_upscale(args) -> int:
    from .image_io import load_image, normalize_for_display, save_image
    from .inference import InferenceOptions, upscale_rgb
    from .polyphase.model import PolyphaseModel, load_any_model
    model = load_any_model(args.model)
    cfg = model.config
    lr = load_image(args.input)
    bp_it = args.back_projection_iterations
    if isinstance(model, PolyphaseModel):
        from .polyphase.inference import PolyphaseOptions, upscale_rgb as poly_upscale
        popts = PolyphaseOptions(backend=args.backend, blend=args.blend, back_projection_iterations=bp_it,
                                 tile_rows=args.tile_size, degradation=cfg.degradation,
                                 save_intermediates=args.save_intermediates)
        rgb, pres = poly_upscale(lr, model, popts)
        save_image(args.output, rgb)
        if args.save_intermediates:
            d = Path(args.output).with_suffix("")
            d = d.parent / (d.name + "_intermediates")
            d.mkdir(parents=True, exist_ok=True)
            for k, v in pres.intermediates.items():
                np.save(d / f"{k}.npy", v)
                if v.ndim == 2:
                    save_image(d / f"{k}.png", normalize_for_display(v))
            print(f"intermediates -> {d}")
        print(f"wrote {args.output} ({rgb.shape[1]}x{rgb.shape[0]}) {model.variant} backend={args.backend} "
              f"blend={args.blend} feature_evaluations={pres.counter.evaluations} "
              f"hr_initial_luma_materialized={pres.info['hr_initial_luma_materialized']}")
        return 0
    opts = InferenceOptions(backend=args.backend, blend=args.blend, back_projection_iterations=bp_it,
                            tile_rows=args.tile_size, degradation=cfg.degradation,
                            save_intermediates=args.save_intermediates)
    rgb, res = upscale_rgb(lr, model, opts)
    save_image(args.output, rgb)
    if args.save_intermediates:
        d = Path(args.output).with_suffix("")
        d = d.parent / (d.name + "_intermediates")
        d.mkdir(parents=True, exist_ok=True)
        inter = dict(res.intermediates)
        inter["absolute_error"] = None
        for k, v in res.intermediates.items():
            np.save(d / f"{k}.npy", v)
            save_image(d / f"{k}.png", normalize_for_display(v))
        inter.pop("absolute_error")
        print(f"intermediates -> {d}")
    print(f"wrote {args.output} ({rgb.shape[1]}x{rgb.shape[0]}) backend={args.backend} "
          f"blend={args.blend} back_projection={bp_it}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import evaluate
    from .polyphase.model import load_any_model as load_model
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    needs_model = any(m.startswith("raisr") for m in methods)
    if needs_model and not args.model:
        raise ValueError("--model is required for RAISR methods")
    model = load_model(args.model) if args.model else None
    r = evaluate(args.dataset, args.split, methods, model, args.output, border=args.border,
                 backend=args.backend, tile_rows=args.tile_size, bp_iterations=args.back_projection_iterations,
                 measure_memory=args.measure_memory, model_id=str(args.model),
                 max_images=args.max_images)
    for m, d in r["aggregate"].items():
        print(f"{m:16s} luma PSNR(border)={d['luma_border_psnr']:.3f} SSIM={d['luma_border_ssim']:.4f} "
              f"time/img={d['time_s']:.3f}s")
    print(f"artifacts -> {args.output}")
    return 0


def cmd_inspect(args) -> int:
    from .polyphase.model import PolyphaseModel, load_any_model
    from .model_inspect import inspect_text, save_filter_bank
    model = load_any_model(args.model)
    if isinstance(model, PolyphaseModel):
        from .polyphase.analysis import inspect_polyphase_text
        print(inspect_polyphase_text(model))
        return 0
    print(inspect_text(model))
    if args.visualize:
        for p in save_filter_bank(model, args.visualize):
            print("wrote", p)
    return 0


def cmd_convert_model(args) -> int:
    from .polyphase.config import load_conversion_config
    from .polyphase.conversion import convert_model
    from .polyphase.model import save_polyphase_model
    from .model import load_model
    src = load_model(args.input)
    conv, rep = convert_model(src, load_conversion_config(args.config))
    save_polyphase_model(conv, args.output, precision=args.precision)
    print(f"converted {args.input} -> {args.output}: {rep['source_filter_size']}x{rep['source_filter_size']} HR -> "
          f"{rep['derived_lr_filter_size']}x{rep['derived_lr_filter_size']} LR, {rep['filters']} filters, "
          f"max coefficient-sum error {rep['max_coefficient_sum_error']:.2e}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(rep, indent=2))
    return 0


def cmd_analyze_support(args) -> int:
    from .polyphase.analysis import analyze_support
    from .polyphase.model import load_any_model
    s = analyze_support(load_any_model(args.model), args.output, args.model)
    for k in ("outer_l1_ratio", "outer_l2_ratio", "retained_l2_5x5", "retained_l2_3x3"):
        if k in s["aggregate"]:
            a = s["aggregate"][k]
            print(f"{k}: mean={a['unweighted_mean']:.4g} occupancy-weighted={a['occupancy_weighted_mean']}")
    print(f"artifacts -> {args.output}")
    return 0


def cmd_calibrate(args) -> int:
    if args.strategy:
        from .cli2 import cmd_calibrate_phase2
        return cmd_calibrate_phase2(args)
    from .polyphase.calibration import calibrate
    from .polyphase.config import load_polyphase_config
    cfg = load_polyphase_config(args.config, need_thresholds=False)
    r = calibrate(cfg, args.dataset, args.output, split="train")
    d = r["domains"]["lr"]
    print(f"LR strength thresholds {d['strength_thresholds']} coherence {d['coherence_thresholds']} "
          f"flat ratio {d['flat_ratio']:.3f} -> {args.output}")
    return 0


def cmd_compare_models(args) -> int:
    if args.bootstrap_iterations:
        from .cli2 import cmd_compare_phase2
        return cmd_compare_phase2(args)
    from .polyphase.analysis import compare_models
    r = compare_models(args.dataset, args.models, args.output, split=args.split, border=args.border,
                       backend=args.backend, tile_rows=args.tile_size, max_images=args.max_images)
    for m, d in r["aggregate"].items():
        print(f"{m:34s} luma PSNR(border)={d['luma_border_psnr']:.3f} SSIM={d['luma_border_ssim']:.4f} "
              f"time/img={d['time_s']:.3f}s")
    if r["quality_budget"]:
        b = r["quality_budget"]
        print(f"quality budget ({b['model']} vs {b['reference']}): dPSNR={b['d_psnr_db']:+.3f} dB "
              f"dSSIM={b['d_ssim']:+.4f} -> {'PASS' if b['passed'] else 'FAIL'}")
    print(f"artifacts -> {args.output}")
    return 0


def cmd_validate_conversion(args) -> int:
    from .model import load_model
    from .polyphase.analysis import validate_conversion
    from .polyphase.model import load_polyphase_model
    s = validate_conversion(load_model(args.source), load_polyphase_model(args.converted), args.dataset,
                            args.split, args.output, max_images=args.max_images)
    print(json.dumps({k: s[k] for k in ("passed", "coefficient_sum_max_error", "oracle_max_error",
                                        "runtime_max_error", "runtime_mean_error", "images")}, indent=2))
    return 0 if s["passed"] else 3


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="raisr", description="RAISR Phase 0 CPU reference (2x).")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(func=fn)
        return sp

    sp = add("prepare", cmd_prepare, "Prepare a dataset (LR arrays + manifest.json).")
    sp.add_argument("--input", required=True, help="directory of HR images")
    sp.add_argument("--output", required=True, help="prepared dataset directory")
    sp.add_argument("--config", default=DEFAULT_CONFIG)
    sp.add_argument("--lr-input", default=None, help="directory of LR images (paired mode, matched by stem)")
    sp.add_argument("--split", default="train", choices=["train", "val", "test", "auto"],
                    help="assign every image to this split, or 'auto' = seeded image-level split")
    sp.add_argument("--dataset-type", default=None,
                    choices=["folder", "div2k", "flickr2k", "set5", "set14", "bsd100", "urban100", "manga109", "pairs", "rendered"],
                    help="Phase 2: write a versioned JSONL manifest (--output ends in .jsonl) instead of a legacy directory")
    sp.add_argument("--dataset-name", default=None)
    sp.add_argument("--category", default=None, choices=["natural", "urban", "synthetic", "rendered", "line_art"])
    sp.add_argument("--degradation", default="bicubic_aa", choices=["bicubic_aa", "bilinear_aa", "area", "gaussian"])
    sp.add_argument("--val-fraction", type=float, default=0.1)
    sp.add_argument("--test-fraction", type=float, default=0.1)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-hashes", action="store_true", help="skip sha256/pixel hashes (faster; disables duplicate checks)")

    sp = add("train", cmd_train, "Train the filter bank (streaming normal equations).")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--config", default=DEFAULT_CONFIG)
    sp.add_argument("--output", required=True, help="model .npz")
    sp.add_argument("--split", default="train")
    sp.add_argument("--checkpoint", default=None)
    sp.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
    sp.add_argument("--verbose", action="store_true", help="log structured progress")
    sp.add_argument("--thresholds", default=None,
                    help="calibrated/user threshold JSON for polyphase LR-feature models (from `raisr calibrate`)")
    sp.add_argument("--workers", type=int, default=1, help="polyphase: parallel accumulation workers (spawn)")
    sp.add_argument("--blas-threads", type=int, default=None)
    sp.add_argument("--memory-budget", type=int, default=None, help="MiB")

    sp = add("upscale", cmd_upscale, "Upscale an image 2x with a trained model.")
    sp.add_argument("--input", required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--backend", choices=["scalar", "vectorized"], default="vectorized")
    sp.add_argument("--blend", choices=["none", "structure", "hamming"], default="none")
    sp.add_argument("--back-projection-iterations", type=int, default=0)
    sp.add_argument("--save-intermediates", action="store_true")
    sp.add_argument("--tile-size", type=int, default=32, help="rows per filtering tile")

    sp = add("evaluate", cmd_evaluate, "Evaluate baselines and RAISR variants on a prepared dataset.")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--model", default=None)
    sp.add_argument("--methods", default="bilinear,bicubic,raisr")
    sp.add_argument("--output", required=True)
    sp.add_argument("--split", default="test")
    sp.add_argument("--border", type=int, default=8, help="border (HR px) excluded in *_border metrics")
    sp.add_argument("--backend", choices=["scalar", "vectorized"], default="vectorized")
    sp.add_argument("--tile-size", type=int, default=32)
    sp.add_argument("--back-projection-iterations", type=int, default=3, help="used by raisr-bp")
    sp.add_argument("--measure-memory", action="store_true")
    sp.add_argument("--max-images", type=int, default=0)

    sp = add("inspect", cmd_inspect, "Print model metadata, statistics, occupancy and fallback usage.")
    sp.add_argument("--model", required=True)
    sp.add_argument("--visualize", metavar="PREFIX", default=None, help="write filter-bank PNGs (Phase 0 models)")

    sp = add("convert-model", cmd_convert_model, "Exactly convert a Phase 0 HR model into an LR polyphase model (V1).")
    sp.add_argument("--input", required=True, help="Phase 0 model .npz")
    sp.add_argument("--output", required=True)
    sp.add_argument("--method", default="exact-polyphase", choices=["exact-polyphase"])
    sp.add_argument("--config", default=None, help="optional conversion TOML (tolerances)")
    sp.add_argument("--precision", default="fp64", choices=["fp64", "fp32"])
    sp.add_argument("--report", default=None, help="write conversion statistics JSON")

    sp = add("analyze-support", cmd_analyze_support, "Filter support / coefficient-energy analysis.")
    sp.add_argument("--model", required=True)
    sp.add_argument("--output", required=True)

    sp = add("calibrate", cmd_calibrate, "Calibrate LR (and report HR) feature thresholds from TRAINING data.")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--config", required=True, help="polyphase TOML")
    sp.add_argument("--output", required=True, help="thresholds .json (histograms/occupancy written beside it)")
    sp.add_argument("--strategy", default=None, choices=["phase0", "phase1", "quantile", "fixed", "conditional"],
                    help="Phase 2 streaming calibration (training split only); omit for the Phase 1 behaviour")
    sp.add_argument("--max-images", type=int, default=0)
    sp.add_argument("--phase0-config", default=None)
    sp.add_argument("--from-thresholds", default=None, help="strategy phase1: the Phase 1 thresholds JSON")
    sp.add_argument("--fixed-strength", default="")
    sp.add_argument("--fixed-coherence", default="")

    sp = add("compare-models", cmd_compare_models, "Compare Phase 0 / polyphase models on a prepared dataset.")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--models", nargs="+", required=True, help="first model is the reference for deltas")
    sp.add_argument("--output", required=True)
    sp.add_argument("--split", default="test")
    sp.add_argument("--border", type=int, default=8)
    sp.add_argument("--backend", choices=["scalar", "vectorized"], default="vectorized")
    sp.add_argument("--tile-size", type=int, default=32)
    sp.add_argument("--max-images", type=int, default=0)
    sp.add_argument("--bootstrap-iterations", type=int, default=0,
                    help="Phase 2 engine: paired image-level bootstrap CIs (e.g. 10000), per-category results")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--noise", action="store_true", help="also measure noise amplification")

    sp = add("validate-conversion", cmd_validate_conversion, "Validate an exact conversion (oracle + runtime).")
    sp.add_argument("--source", required=True)
    sp.add_argument("--converted", required=True)
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--output", required=True)
    sp.add_argument("--split", default="test")
    sp.add_argument("--max-images", type=int, default=0)
    from .cli2 import register
    register(sub, add)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ValueError, FileNotFoundError, OSError, FloatingPointError, ArithmeticError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
