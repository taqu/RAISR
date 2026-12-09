"""Phase 2 CPU benchmarks (MEASURED on this machine; NumPy/BLAS CPU code, not an optimised kernel).

 1. training accumulation throughput: 1 / 2 / 4 workers on the first N training images (same result, spec 11.4)
 2. inference time of chosen models at three resolutions (luma pipeline, image I/O excluded)

    uv run python benchmarks/benchmark_phase2.py --models a.npz b.npz --output outputs/phase2/benchmarks
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "benchmarks"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--train-config", default="v3_k5_g3")
    ap.add_argument("--manifest", default=str(ROOT / "outputs/phase2/data/ext.jsonl"))
    ap.add_argument("--train-images", type=int, default=120)
    ap.add_argument("--workers", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--resolutions", nargs="*", default=["640x360", "960x540", "1920x1080"])
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--output", default=str(ROOT / "outputs/phase2/benchmarks"))
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(platform=platform.platform(), python=platform.python_version(), processor=platform.processor(), training=[], inference=[])
    from run_experiment import MODELS, subset_manifest
    from raisr.polyphase.config import load_polyphase_config, load_thresholds_file
    from raisr.training.parallel import run_accumulation
    cfg = load_polyphase_config(MODELS / f"{a.train_config}.toml", need_thresholds=False)
    if cfg.features.threshold_mode == "file":
        cfg = cfg.with_thresholds([2e-4, 2e-3], [0.25, 0.5])      # throughput does not depend on the threshold values
    sub = subset_manifest(Path(a.manifest), a.train_images, out / "subset.jsonl")
    ref = None
    for w in a.workers:
        t0 = time.perf_counter()
        acc, info = run_accumulation(cfg, sub, "train", workers=w, blas_threads=1, chunk_images=8)
        dt = time.perf_counter() - t0
        ref = acc if ref is None else ref
        res["training"].append(dict(workers=w, seconds=round(dt, 2), images=int(acc.images), samples=int(acc.accepted),
                                    images_per_s=round(acc.images / dt, 2),
                                    identical_to_first=bool(np.allclose(acc.Q, ref.Q, rtol=1e-12, atol=1e-12))))
        print(res["training"][-1], flush=True)
    from raisr.polyphase import inference as I
    from raisr.polyphase.model import load_polyphase_model as load_any_model     # polyphase models only (V0 timing: Phase 1 benchmark)
    from benchmarks_helpers import test_luma
    for mp in a.models:
        m = load_any_model(mp)
        for r in a.resolutions:
            w, h = map(int, r.split("x"))
            y = test_luma(w, h)
            ts = []
            for i in range(a.iterations + 1):
                t0 = time.perf_counter()
                I.upscale_luma(y, m, I.PolyphaseOptions(backend="vectorized", tile_rows=64))
                ts.append(time.perf_counter() - t0)
            res["inference"].append(dict(model=Path(mp).name, variant=m.variant, lr_resolution=r,
                                         median_s=float(np.median(ts[1:])), runs=ts[1:]))
            print(res["inference"][-1], flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
