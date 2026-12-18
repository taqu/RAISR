"""Generate model-specific fixture directories for J7/J9/J10 suite validation.

The phase3_golden fixture hash.npy files have 48-bin hash indices (8×3×2 feature config).
Models with different hash configurations (J7: 8-bin, J9/J10: 1-bin) need matching hash.npy.

This script creates per-model fixture directories under outputs/phase8_5/fixtures/<MODEL>/
that reuse the same input images but contain model-specific hash.npy files.

Models with the same 48-bin config (J0, J3) use the phase3_golden fixtures directly.
"""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raisr.polyphase.features import FeatureConfig, feature_maps
from raisr.color import rgb_to_ycbcr


GOLDEN = ROOT / "tests/fixtures/phase3_golden"
MODELS_ROOT = ROOT / "outputs/phase5/runtime_models"
OUT_ROOT = ROOT / "outputs/phase8_5/fixtures"

# Models that share the golden 48-bin config (use golden fixtures directly)
GOLDEN_COMPATIBLE = {"J0", "J3"}


def make_feature_config(meta: dict) -> FeatureConfig:
    fd = meta["features"]
    return FeatureConfig(
        gradient_window=fd["gradient_window"],
        gaussian_sigma=fd["gaussian_sigma"],
        angle_bins=fd["angle_bins"],
        strength_thresholds=tuple(fd["strength_thresholds"]),
        coherence_thresholds=tuple(fd["coherence_thresholds"]),
        flat_epsilon=fd["flat_epsilon"],
        tensor_snap_rel=fd["tensor_snap_rel"],
    )


def generate_fixtures_for_model(model_id: str, force: bool = False) -> Path:
    if model_id in GOLDEN_COMPATIBLE:
        return GOLDEN

    meta = json.loads((MODELS_ROOT / model_id / "metadata.json").read_text(encoding="utf-8"))
    fc = make_feature_config(meta)
    out = OUT_ROOT / model_id
    if out.exists() and not force:
        return out

    out.mkdir(parents=True, exist_ok=True)
    n_cases = 0

    for group in ("cases", "boundary_cases"):
        src_group = GOLDEN / group
        if not src_group.is_dir():
            continue
        dst_group = out / group
        dst_group.mkdir(exist_ok=True)
        for case_dir in sorted(src_group.iterdir()):
            if not case_dir.is_dir():
                continue
            dst_case = dst_group / case_dir.name
            dst_case.mkdir(exist_ok=True)

            # Copy input image
            src_input = case_dir / "input_lr_rgb.npy"
            dst_input = dst_case / "input_lr_rgb.npy"
            if not dst_input.exists():
                shutil.copy2(src_input, dst_input)

            # Compute model-specific hash
            img = np.load(src_input)
            ycc = rgb_to_ycbcr(img.astype(np.float64))
            f = feature_maps(ycc[..., 0], fc)
            h = f["hash"].astype(np.uint32)
            # Verify bounds
            assert h.max() < meta["hash_count"], f"{model_id}/{case_dir.name}: hash {h.max()} >= {meta['hash_count']}"
            np.save(dst_case / "hash.npy", h)
            n_cases += 1

    # Copy the top-level npz files from golden (for threshold_probes etc.)
    for f in GOLDEN.iterdir():
        if f.is_file():
            dst = out / f.name
            if not dst.exists():
                shutil.copy2(f, dst)

    print(f"  {model_id}: {n_cases} cases written to {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["J7", "J9", "J10"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for mid in a.models:
        generate_fixtures_for_model(mid, a.force)
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
