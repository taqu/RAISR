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
    from .dataset import prepare_dataset
    m = prepare_dataset(args.input, args.output, _cfg(args), lr_dir=args.lr_input, split=args.split)
    counts = {}
    for e in m["entries"]:
        counts[e["split"]] = counts.get(e["split"], 0) + 1
    print(f"prepared {len(m['entries'])} images -> {args.output}  splits={counts}  "
          f"fingerprint={m['fingerprint'][:12]}")
    return 0


def cmd_train(args) -> int:
    from .trainer import train
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")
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
    from .model import load_model
    model = load_model(args.model)
    cfg = model.config
    lr = load_image(args.input)
    bp_it = args.back_projection_iterations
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
    from .model import load_model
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
    from .model import load_model
    from .model_inspect import inspect_text, save_filter_bank
    model = load_model(args.model)
    print(inspect_text(model))
    if args.visualize:
        for p in save_filter_bank(model, args.visualize):
            print("wrote", p)
    return 0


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

    sp = add("train", cmd_train, "Train the filter bank (streaming normal equations).")
    sp.add_argument("--dataset", required=True)
    sp.add_argument("--config", default=DEFAULT_CONFIG)
    sp.add_argument("--output", required=True, help="model .npz")
    sp.add_argument("--split", default="train")
    sp.add_argument("--checkpoint", default=None)
    sp.add_argument("--resume", action="store_true", help="resume from --checkpoint if it exists")
    sp.add_argument("--verbose", action="store_true", help="log structured progress")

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
    sp.add_argument("--visualize", metavar="PREFIX", default=None, help="write filter-bank PNGs")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ConfigError, ValueError, FileNotFoundError, OSError, FloatingPointError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
