"""Phase 7 completion: stable identity, CPU evaluation contract, accumulation-precision comparison, paired bootstrap, constant-image response.

Never retrains, normalises or rewrites a model.  The existing Phase 7 quantisation experiment (``run_phase7.py``) is NOT repeated or altered; this
script re-measures per-image values from the same frozen files so that paired statistics and the two reconstruction models can be reported.

Model sources (each reported separately):
  --frozen-root DIR   J0 J3 J7 J9 J10 as ``<id>/weights.npy`` (sparse (hash, tap, 4) FP32).  Missing models => BLOCKED_MODELS_MISSING.
  --export-dir DIR    dense Phase 2 export used as a STAND-IN to exercise the pipeline when the frozen models are absent.  Its numbers are
                      labelled ``standin`` and must never be mixed with the J rows.

Dataset: ``--dataset-dir`` (prepared by ``raisr prepare``; manifest + LR arrays + HR image paths).  Missing => evaluation BLOCKED_DATASET_MISSING.
Exit codes: 0 everything requested executed, 12 something requested was blocked (what ran is still written), 2 usage.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from raisr.color import rgb_to_ycbcr  # noqa: E402
from raisr.dataset import load_manifest, load_pair, select_entries  # noqa: E402
from raisr.metrics import evaluate_pair  # noqa: E402
from raisr.phase7 import fixtures, fp16, hlsl, identity, response  # noqa: E402
from raisr.polyphase.color import reconstruct_rgb  # noqa: E402
from raisr.polyphase.coordinates import interleave_phases  # noqa: E402
from raisr.polyphase.features import compute_hashes  # noqa: E402
from raisr.polyphase.inference import filter_polyphase  # noqa: E402
from raisr.polyphase.kernel_support import get_kernel  # noqa: E402
from raisr.polyphase.sparse import expand_sparse_weights  # noqa: E402
from raisr.quality.statistics import paired_bootstrap  # noqa: E402

BORDER = 4


def _load_phase7_helpers():
    spec = importlib.util.spec_from_file_location("run_phase7_mod", ROOT / "experiments/phase7/run_phase7.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def evaluation_contract(ds: Path, split: str, entries: list[dict], manifest: dict) -> dict:
    ids = [e["id"] for e in entries]
    return {
        "dataset_manifest_fingerprint": manifest.get("fingerprint"),
        "dataset_manifest_version": manifest.get("version"),
        "dataset_kind": "as recorded by the manifest degradation field: " + ",".join(sorted({e["degradation"].get("mode", "?") for e in entries})),
        "split": split,
        "split_identity_sha256": identity.sha256_hex(identity.canonical_json(sorted((e["id"], e["checksum"]) for e in entries))),
        "n_images": len(entries),
        "image_ids_first_last": [ids[0], ids[-1]] if ids else None,
        "metric": "luma_border PSNR (peak 1.0, BT.601 luma of the clipped RGB reconstruction) and SSIM from raisr.metrics.evaluate_pair",
        "domains": ["luma", "rgb"], "reported_domain": "luma_border",
        "border_px": BORDER,
        "input_preprocessing": "LR float32 arrays from the dataset manifest, gamma-encoded RGB in [0,1]; BT.601 full-range YCbCr; no colour management",
        "accumulation": {"cpu_reference": "FP64 (raisr.polyphase.inference.filter_polyphase; decoded binary16 coefficients widened to FP64)",
                         "shader_like": "FP32 samples and coefficients, sequential tap-order FP32 accumulation, no FMA (raisr.phase7.response)"},
        "coefficient_decode": "binary16 decoded exactly to FP32 before use; no FP16 arithmetic or FP16 accumulation anywhere in the CPU path",
        "output_clipping": "reconstructed RGB is clipped to [0,1] before metrics (raisr.polyphase.color.reconstruct_rgb); raw luma is not clipped",
        "hash": "hash map from the FP64 CPU feature extractor; identical for every coefficient representation",
        "dataset_dir": "<not recorded: machine path>",
        "independence": "validation split of a SYNTHETIC dataset used for model selection earlier; not independent evidence and not production-quality approval",
    }


def _psnr(pred, hr):
    m = evaluate_pair(pred, hr.astype(np.float64), BORDER)
    return m["luma_border"]["psnr"], m["luma_border"]["ssim"], float(np.abs(pred.astype(np.float64) - hr).max())


def evaluate_model(mod, w32: np.ndarray, kernel: str, offsets, fcfg, ds: Path, entries: list[dict], iterations: int) -> dict:
    wq = fp16.decode_half_bits(fp16.to_half_bits(w32))
    dense = {k: (mod.expand_to_dense(v, kernel)) for k, v in (("fp32", w32), ("fp16", wq))}
    per = {k: [] for k in ("fp32_fp64acc", "fp16_fp64acc", "fp32_fp32acc", "fp16_fp32acc")}
    ssim = {k: [] for k in per}
    rgb_diff = {"fp16_fp64_vs_fp16_fp32acc_max_abs_rgb": [], "fp32_fp64_vs_fp16_fp64_max_abs_rgb": []}
    ids = []
    fs = int(round(np.sqrt(dense["fp32"].shape[1])))
    for e in entries:
        lr, hr = load_pair(ds, e, 2)
        ycc = rgb_to_ycbcr(lr)
        luma = ycc[..., 0]
        hmap, _, _ = compute_hashes(luma, fcfg)
        outs = {}
        for rep, wd, ws in (("fp32", dense["fp32"], w32), ("fp16", dense["fp16"], wq)):
            ph64 = filter_polyphase(luma, hmap, wd.astype(np.float64), fs)
            outs[f"{rep}_fp64acc"] = reconstruct_rgb(interleave_phases(ph64), ycc[..., 1], ycc[..., 2])
            ph32 = response.filter_fp32_shader_like(luma.astype(np.float32), hmap, ws, offsets).astype(np.float64)
            outs[f"{rep}_fp32acc"] = reconstruct_rgb(interleave_phases(ph32), ycc[..., 1], ycc[..., 2])
        for k, v in outs.items():
            p, s, _ = _psnr(v, hr)
            per[k].append(p)
            ssim[k].append(s)
        rgb_diff["fp16_fp64_vs_fp16_fp32acc_max_abs_rgb"].append(float(np.abs(outs["fp16_fp64acc"].astype(np.float64) - outs["fp16_fp32acc"]).max()))
        rgb_diff["fp32_fp64_vs_fp16_fp64_max_abs_rgb"].append(float(np.abs(outs["fp32_fp64acc"].astype(np.float64) - outs["fp16_fp64acc"]).max()))
        ids.append(e["id"])
    boot = {}
    for acc in ("fp64acc", "fp32acc"):
        boot[acc] = paired_bootstrap(per[f"fp16_{acc}"], per[f"fp32_{acc}"], iterations=iterations, seed=0, ids=ids, margin=-0.01)
    # precision effect of the reconstruction model itself (same coefficients, different accumulation)
    boot["fp16_coeffs__fp32acc_minus_fp64acc"] = paired_bootstrap(per["fp16_fp32acc"], per["fp16_fp64acc"], iterations=iterations, seed=0, ids=ids)
    return {"n_images": len(ids),
            "mean_psnr_luma_border": {k: float(np.mean(v)) for k, v in per.items()},
            "mean_ssim_luma_border": {k: float(np.mean(v)) for k, v in ssim.items()},
            "mean_psnr_loss_fp16_vs_fp32_db": {a: float(np.mean(per[f"fp32_{a}"]) - np.mean(per[f"fp16_{a}"])) for a in ("fp64acc", "fp32acc")},
            "max_rgb_difference": {k: float(max(v)) for k, v in rgb_diff.items()},
            "per_image_psnr": per, "image_ids": ids, "paired_bootstrap": boot,
            "bootstrap_note": "paired by image, percentile CI, resampling unit = image, seed 0; margin -0.01 dB = Phase 7 'PREFERRED' limit"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen-root", type=Path, default=ROOT / "outputs/phase5/joint_search")
    ap.add_argument("--export-dir", type=Path, help="dense export used as a labelled stand-in")
    ap.add_argument("--dataset-dir", type=Path, default=ROOT / "outputs/phase5/datasets/phase2_synthetic")
    ap.add_argument("--split", default="val")
    ap.add_argument("--bootstrap", type=int, default=10_000)
    ap.add_argument("--max-images", type=int)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/phase7/completion")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    mod = _load_phase7_helpers()
    status: dict = {}
    blocked = False

    ds_ok = (a.dataset_dir / "manifest.json").is_file()
    manifest = load_manifest(a.dataset_dir) if ds_ok else None
    entries = select_entries(manifest, a.split) if ds_ok else []
    if a.max_images:
        entries = entries[: a.max_images]
    contract = evaluation_contract(a.dataset_dir, a.split, entries, manifest) if ds_ok else {"status": "BLOCKED_DATASET_MISSING"}
    (a.out / "evaluation_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    if not ds_ok:
        blocked = True
        print("BLOCKED_DATASET_MISSING: the evaluation dataset is not present; identity and response are still produced for available models")

    jobs = []   # (id, label, weights, kernel, offsets, fcfg-bins)
    for mid, (kernel, ab, sb, cb) in fixtures.RETAINED.items():
        p = a.frozen_root / mid / "weights.npy"
        if not p.is_file():
            status[mid] = "BLOCKED_MODELS_MISSING"
            blocked = True
            print(f"{mid}: BLOCKED_MODELS_MISSING ({p})")
            continue
        jobs.append((mid, "frozen", np.load(p).astype(np.float32), kernel, ab, sb, cb))
    if a.export_dir:
        md = json.loads((a.export_dir / "metadata.json").read_text(encoding="utf-8"))
        w = np.frombuffer((a.export_dir / md["weights_file"]).read_bytes(), "<f4").reshape(md["weights_shape"]).copy()
        f = md["features"]
        jobs.append(("standin_golden_8x3x2", "standin", w, "s25", f["angle_bins"], f["strength_bins"], f["coherence_bins"]))

    base_cfg = None
    if jobs and ds_ok:
        try:
            from raisr.polyphase.config import load_polyphase_config, resolve_thresholds
            base_cfg = resolve_thresholds(load_polyphase_config(mod.CONFIG_FILE, need_thresholds=False), mod.THRESHOLDS_FILE)
        except Exception as e:  # noqa: BLE001
            print(f"frozen Phase 5 threshold/config files unavailable ({type(e).__name__}); frozen-model evaluation BLOCKED")

    for mid, label, w, kernel, ab, sb, cb in jobs:
        offs = [tuple(o) for o in get_kernel(kernel).offsets]
        meta = {"kernel": kernel, "angle_bins": ab, "strength_bins": sb, "coherence_bins": cb, "source": label}
        packed = fp16.pack_uint2(w)
        man = identity.build_identity_manifest(mid, w, meta, packed, None, None, historical_hash_fingerprint=mod.EXPECTED_FINGERPRINTS.get(mid))
        out = {"identity": man, "structural_validation": {"shape": list(w.shape), "dtype": str(w.dtype)}}
        if label == "frozen":
            out["frozen_source_untouched"] = "weights.npy opened read-only"
        # fcfg
        fcfg = None
        if label == "standin":
            import dataclasses
            from raisr.polyphase.config import PolyphaseConfig, PolyFeatureSpec
            mf = md["features"]
            fcfg = PolyphaseConfig(features=dataclasses.replace(
                PolyFeatureSpec(), angle_bins=ab, strength_bins=sb, coherence_bins=cb,
                strength_thresholds=tuple(mf["strength_thresholds"]), coherence_thresholds=tuple(mf["coherence_thresholds"]),
                gradient_window=mf.get("gradient_window", 3), gaussian_sigma=mf.get("gaussian_sigma", 1.0)))
        elif base_cfg is not None:
            fcfg = mod.build_feature_config(base_cfg, ab, sb, cb)
        nat = None
        if fcfg is not None:
            hm, _, _ = compute_hashes(np.full((16, 16), 0.5), fcfg)
            u = np.unique(hm)
            nat = int(u[0]) if u.size == 1 else None
        out["constant_image_response"] = {"fp32_coefficients": response.constant_image_response(w, offs, natural_hash=nat)["summary"],
                                          "decoded_binary16_coefficients": response.constant_image_response(fp16.decode_half_bits(fp16.to_half_bits(w)), offs, natural_hash=nat)["summary"],
                                          "natural_flat_hash": nat}
        out["subnormals"] = {k: v for k, v in fp16.subnormal_catalogue(w).items() if k.endswith("count")}
        if fcfg is not None and ds_ok and entries:
            out["evaluation"] = evaluate_model(mod, w, kernel, offs, fcfg, a.dataset_dir, entries, a.bootstrap)
            status[mid] = "EVALUATED" + ("_STANDIN" if label == "standin" else "")
            e = out["evaluation"]
            print(f"{mid}: n={e['n_images']} loss(fp64acc)={e['mean_psnr_loss_fp16_vs_fp32_db']['fp64acc']:+.5f} dB "
                  f"loss(fp32acc)={e['mean_psnr_loss_fp16_vs_fp32_db']['fp32acc']:+.5f} dB "
                  f"CI(fp64acc)=[{e['paired_bootstrap']['fp64acc']['ci_low']:+.5f}, {e['paired_bootstrap']['fp64acc']['ci_high']:+.5f}]")
        else:
            status[mid] = "IDENTITY_AND_RESPONSE_ONLY(evaluation_blocked)"
            blocked = True
        (a.out / f"{mid}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    (a.out / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return 12 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())
