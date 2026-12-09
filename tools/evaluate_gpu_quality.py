"""GPU quality regression on the Phase 2 synthetic test split (Phase 3 brief section 38).

    uv run python tools/evaluate_gpu_quality.py --dataset outputs/phase2/data/ext.jsonl \
        --gpu-exe build/tests/gpu/Release/raisr_gpu_test.exe --shader-dir build/shaders \
        --export outputs/phase2/export/V3_red_c_prior1e-3 --output outputs/phase3/quality

Identical LR inputs (float32), HR references, metric code (raisr.metrics.evaluate_pair), border crop and [0,1] output policy for every method.
Methods: bilinear, bicubic, CPU V0/V1/V2/V3(FP64)/V3(FP32 coefficients) from Phase 2, and the GPU V3 FP32 shader (production raw build).
SYNTHETIC DATA ONLY: nothing here validates natural-image quality. The paired comparison GPU vs CPU V3 (FP32 coefficients) is the implementation regression.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from raisr.color import luma, rgb_to_ycbcr
from raisr.datasets.paired import open_dataset
from raisr.image_io import save_image
from raisr.interpolation import upscale
from raisr.metrics import evaluate_pair
from raisr.polyphase.analysis import unified_upscale
from raisr.polyphase.features import feature_maps
from raisr.polyphase.model import PolyphaseModel, load_any_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_gpu_reference import classify  # noqa: E402

BUDGET_PSNR, BUDGET_SSIM = 0.01, 0.0001     # max allowed mean luma regression of GPU vs CPU V3 FP32 coefficients (provisional)


def run_gpu(exe, model, shader_dir, inp: Path, out: Path, mode: str, dump: Path | None = None):
    cmd = [str(Path(exe).resolve()), "--model", str(model), "--shader-dir", str(shader_dir), "--input", str(inp), "--output", str(out), "--mode", mode]
    if dump is not None:
        cmd += ["--output-dir", str(dump)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"GPU run failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
    return r.stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gpu-exe", required=True)
    ap.add_argument("--shader-dir", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--border", type=int, default=8)
    ap.add_argument("--models-root", default=str(ROOT / "outputs/phase2/stage_J/models"))
    ap.add_argument("--master", default=str(ROOT / "tests/fixtures/phase2_golden/model.npz"))
    ap.add_argument("--v0", default=str(ROOT / "outputs/phase2/data/v0_ext.npz"))
    a = ap.parse_args(argv)
    out = Path(a.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "error_maps").mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    tmp.mkdir(exist_ok=True)

    ds = open_dataset(a.dataset)
    entries = ds.entries(a.split)
    if a.max_images:
        entries = entries[: a.max_images]
    mr = Path(a.models_root)
    cpu = {}
    missing = []
    for label, path in (("CPU_V0", a.v0), ("CPU_V1", mr / "V1_exact.npz"), ("CPU_V2", mr / "V2_prior1e-3.npz"), ("CPU_V3_fp64", a.master)):
        try:
            cpu[label] = load_any_model(path)
        except Exception as e:                                             # a missing Phase 2 artefact is reported, never faked
            missing.append(f"{label}: {e}")
    master = cpu["CPU_V3_fp64"]
    w32 = np.fromfile(Path(a.export) / "weights_fp32.bin", "<f4").reshape(master.weights.shape)
    cpu["CPU_V3_fp32coef"] = PolyphaseModel(w32.astype(np.float64), dict(master.metadata))
    fcfg = master.config.feature_config()
    spec = json.loads((Path(a.shader_dir) / "shader_config.json").read_text())["spec"]

    rows, mism_rows = [], []
    hash_total = hash_bad = 0
    classes: dict = {}
    for k, e in enumerate(entries):
        lr, hr = ds.load_pair(e, 2)
        lr32 = np.ascontiguousarray(lr, dtype=np.float32)
        gt = hr.astype(np.float64)
        gl = luma(gt)
        eff = max(0, min(a.border, (min(gt.shape[:2]) - 8) // 2))
        inp = tmp / "in.npy"
        np.save(inp, lr32)
        run_gpu(a.gpu_exe, a.export, a.shader_dir, inp, tmp / "raw.npy", "raw")
        gpu_rgb = np.load(tmp / "raw.npy")
        dbg = tmp / "dbg"
        run_gpu(a.gpu_exe, a.export, a.shader_dir, inp, tmp / "dbg.npy", "debug", dbg)
        gpu_hash = np.load(dbg / "hash.npy").astype(np.int64)

        lr64 = lr32.astype(np.float64)
        methods = {"bilinear": np.clip(upscale(lr64, 2, "bilinear"), 0, 1).astype(np.float32),
                   "bicubic": np.clip(upscale(lr64, 2, "bicubic"), 0, 1).astype(np.float32)}
        for label, m in cpu.items():
            methods[label] = unified_upscale(lr64, m, "vectorized", 32)[0]
        methods["GPU_V3_fp32"] = gpu_rgb
        for label, rgb in methods.items():
            if not np.all(np.isfinite(rgb)):
                raise FloatingPointError(f"non-finite output {label} / {e['image_id']}")
            res = evaluate_pair(rgb, gt, eff)
            rows.append(dict(image=e["image_id"], category=e["category"], method=label, border=eff,
                             **{f"{kk}_{mk}": mv for kk, d in res.items() for mk, mv in d.items()}))
        # hash agreement on this image (CPU FP64 features of the same float32 input)
        y = rgb_to_ycbcr(lr64)[..., 0]
        f = feature_maps(y, fcfg)
        bad = np.argwhere(f["hash"] != gpu_hash)
        hash_total += gpu_hash.size
        hash_bad += len(bad)
        gdump = {kk: np.load(dbg / f"{kk}.npy") for kk in ("orientation", "strength", "coherence")}
        gbins = {kk: np.load(dbg / f"{kk}.npy") for kk in ("angle_bin", "strength_bin", "coherence_bin")}
        for (yy, xx) in bad:
            ref = dict(orientation=float(f["angle"][yy, xx]), strength=float(f["strength"][yy, xx]), coherence=float(f["coherence"][yy, xx]),
                       A=float(f["A"][yy, xx]), B=float(f["B"][yy, xx]), C=float(f["C"][yy, xx]), lambda1=float(f["lambda1"][yy, xx]))
            gp = {kk: float(v[yy, xx]) for kk, v in gdump.items()}
            br = (int(f["angle_bin"][yy, xx]), int(f["strength_bin"][yy, xx]), int(f["coherence_bin"][yy, xx]))
            bg = tuple(int(gbins[n][yy, xx]) for n in ("angle_bin", "strength_bin", "coherence_bin"))
            cls, dist = classify((yy, xx), ref, gp, br, bg, dict(spec, flat_epsilon=float(spec["flat_epsilon"])))
            classes[cls] = classes.get(cls, 0) + 1
            mism_rows.append(dict(image=e["image_id"], y=int(yy), x=int(xx), cpu_hash=int(f["hash"][yy, xx]), gpu_hash=int(gpu_hash[yy, xx]), classification=cls,
                                  cpu_orientation=ref["orientation"], gpu_orientation=gp["orientation"], cpu_strength=ref["strength"], gpu_strength=gp["strength"],
                                  cpu_coherence=ref["coherence"], gpu_coherence=gp["coherence"], **dist))
        if k < 3:                                                              # a few images + error maps for visual inspection
            save_image(out / "images" / f"{e['image_id']}_gpu.png", gpu_rgb)
            err = np.abs(gpu_rgb.astype(np.float64) - methods["CPU_V3_fp32coef"].astype(np.float64)).mean(-1)
            save_image(out / "error_maps" / f"{e['image_id']}_gpu_vs_cpu_v3fp32.png", np.clip(err * 50, 0, 1)[..., None].repeat(3, -1).astype(np.float32))
        print(f"[{k + 1}/{len(entries)}] {e['image_id']}", flush=True)

    methods_all = list(dict.fromkeys(r["method"] for r in rows))
    keys = [kk for kk, v in rows[0].items() if isinstance(v, (int, float)) and kk != "border"]
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if mism_rows:
        with open(out / "hash_mismatches_test_split.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(mism_rows[0])); w.writeheader(); w.writerows(mism_rows)
    agg = {m: {kk: float(np.mean([r[kk] for r in rows if r["method"] == m and np.isfinite(r[kk])])) for kk in keys} for m in methods_all}
    by = {(r["image"], r["method"]): r for r in rows}
    ids = [e["image_id"] for e in entries]
    pk, sk = "luma_border_psnr", "luma_border_ssim"
    d_psnr = np.array([by[(i, "GPU_V3_fp32")][pk] - by[(i, "CPU_V3_fp32coef")][pk] for i in ids])
    d_ssim = np.array([by[(i, "GPU_V3_fp32")][sk] - by[(i, "CPU_V3_fp32coef")][sk] for i in ids])
    budget_ok = (-d_psnr.mean() <= BUDGET_PSNR) and (-d_ssim.mean() <= BUDGET_SSIM)
    agreement = 1.0 - hash_bad / max(hash_total, 1)
    ok = budget_ok and agreement >= 0.999 and classes.get("Unexpected mismatch", 0) == 0
    comp = dict(dataset=str(a.dataset), dataset_fingerprint=ds.fingerprint, split=a.split, images=len(ids), border=a.border,
                synthetic_only=True, missing_phase2_artifacts=missing, aggregate=agg,
                gpu_vs_cpu_v3_fp32coef=dict(mean_dpsnr_db=float(d_psnr.mean()), min_dpsnr_db=float(d_psnr.min()), max_abs_dpsnr_db=float(np.abs(d_psnr).max()),
                                            mean_dssim=float(d_ssim.mean()), min_dssim=float(d_ssim.min()),
                                            per_image_dpsnr_worst=sorted(zip(ids, d_psnr.tolist()), key=lambda t: t[1])[:5],
                                            budget=dict(mean_psnr_regression_db=BUDGET_PSNR, mean_ssim_regression=BUDGET_SSIM), within_budget=bool(budget_ok)),
                hash_agreement=dict(pixels=int(hash_total), mismatches=int(hash_bad), agreement=agreement, gate=">= 0.999 and no unexpected mismatch",
                                    classes=classes),
                passed=bool(ok),
                note="Synthetic procedural data only; no natural-image claim. Budget targets are provisional engineering values.")
    (out / "comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(json.dumps({k: comp[k] for k in ("images", "gpu_vs_cpu_v3_fp32coef", "hash_agreement")}, indent=2))
    for p in tmp.rglob("*"):
        if p.is_file():
            p.unlink()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
