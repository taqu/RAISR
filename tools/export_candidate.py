"""Export a trained polyphase model as a Phase 3 hand-off package (FP32 little-endian tables + runtime metadata).

    uv run python tools/export_candidate.py --model outputs/.../V3_red_c_prior1e-3.npz --dataset outputs/phase2/data/ext.jsonl --output outputs/phase2/export/V3_red_c

Writes weights_fp32.bin ([hash][tap][phase], tap row-major, phase = py*2+px), metadata.json (feature/hash definition, thresholds, halo,
boundary, color conversion), and export_check.json (MEASURED: FP32-rounded weights vs FP64 on validation luma; max |diff| and PSNR
between the two outputs). This checks storage precision only; it is NOT a GPU/shader numerical validation (Phase 3)."""
import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from raisr.color import luma
from raisr.datasets.paired import open_dataset
from raisr.polyphase import inference as I
from raisr.polyphase.model import PolyphaseModel, load_polyphase_model


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--images", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    m = load_polyphase_model(a.model)
    w32 = np.ascontiguousarray(m.weights.astype("<f4"))
    (out / "weights_fp32.bin").write_bytes(w32.tobytes())
    md = m.metadata
    f = md.get("features", md)
    meta = dict(format="raisr-polyphase-export-1", variant=m.variant, scale=2, weights_file="weights_fp32.bin",
                weights_shape=list(w32.shape), weights_layout="[hash][tap][phase], tap row-major (dy-major), phase = py*2+px",
                weights_sha256=hashlib.sha256(w32.tobytes()).hexdigest(), model_fingerprint=md.get("model_fingerprint"),
                filter_size=int(m.config.filter_size), hash_count=int(m.config.hash_count),
                hash_index="((angle * strength_bins) + strength) * coherence_bins + coherence",
                features=dict(m.config.features.__dict__ if hasattr(m.config.features, "__dict__") else {}) or md.get("features"),
                required_lr_halo=md.get("required_lr_halo"), boundary=md.get("boundary", "clamp"),
                coordinate_convention=md.get("coordinate_convention", "half_pixel"), color_conversion=md.get("color_conversion"),
                output_clamp="saturate(YCbCr->RGB) clips reconstructed RGB to [0,1]; raw luma is not clamped before colour conversion; alpha=1",
                hash_mode=md.get("hash_mode"),
                solver=md.get("solver_configuration"), threshold_policy="frozen in this file; training split only",
                note="FP32 table is the storage format; accumulate in FP32 or FP32 FMA on the GPU (to be validated in Phase 3)")
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    m32 = PolyphaseModel(w32.astype(np.float64), dict(md))
    ds = open_dataset(a.dataset)
    worst, psnrs = 0.0, []
    for e in ds.entries(a.split)[:a.images]:
        lr, _ = ds.load_pair(e)
        y = luma(lr)
        r64 = I.upscale_luma(y, m).raw_luma
        r32 = I.upscale_luma(y, m32).raw_luma
        d = np.abs(r64 - r32)
        worst = max(worst, float(d.max()))
        mse = float((d ** 2).mean())
        psnrs.append(100.0 if mse == 0 else float(10 * np.log10(1 / mse)))
    chk = dict(images=len(psnrs), split=a.split, max_abs_diff=worst, min_psnr_between_fp64_and_fp32_tables_db=min(psnrs),
               kind="MEASURED storage-precision effect only")
    (out / "export_check.json").write_text(json.dumps(chk, indent=2), encoding="utf-8")
    print(f"exported {m.variant} -> {out}  max|FP64-FP32 table output diff| = {worst:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
