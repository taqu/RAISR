"""Phase 10.6 — Trial image generator for human preference evaluation.

Reads the internal trial manifest (trial_manifest_internal.json) produced by
phase10_6_human_review_package.py, runs inference for every required method on
every required source image, and writes PNGs to:

    <output-dir>/<method>/<image_id>.png

Usage:
  python tools/phase10_6_generate_trial_images.py \\
      --manifest  artifacts/phase10_6/human_review/trial_manifest_internal.json \\
      --output-dir artifacts/phase10_6/human_review/images
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default model paths (resolved relative to ROOT)
# ---------------------------------------------------------------------------

DEFAULT_MODEL_MAP: dict[str, str] = {
    "j10_r1":   "outputs/phase10/polyphase_npz/j10_r1.npz",
    "j3_d1":    "outputs/phase10/polyphase_npz/j3_d1.npz",
    "j9_d1":    "outputs/phase10/polyphase_npz/j9_d1.npz",
    "g1_j3_d1": "outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz",
    "g1_j9_d1": "outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz",
    "g1_j10_d1":"outputs/phase10_5/models/polyphase_npz/j10_d1_g1.npz",
}

# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def load_image(path: Path) -> np.ndarray | None:
    try:
        from PIL import Image
        return np.asarray(Image.open(str(path)).convert("RGB"), dtype=np.float32) / 255.0
    except Exception as e:
        logger.warning("Cannot load %s: %s", path, e)
        return None


def save_png(arr: np.ndarray, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(arr * 255, 0, 255).astype(np.uint8), "RGB")
    img.save(str(path))


# ---------------------------------------------------------------------------
# Upscaling
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, object] = {}


def _apply_raisr(lr: np.ndarray, model_path: Path) -> np.ndarray | None:
    key = str(model_path)
    if key not in _MODEL_CACHE:
        from raisr.polyphase.model import load_polyphase_model
        _MODEL_CACHE[key] = load_polyphase_model(str(model_path))
    model = _MODEL_CACHE[key]
    from raisr.polyphase.analysis import unified_upscale
    rgb, _, _ = unified_upscale(lr, model)
    return np.asarray(rgb, dtype=np.float32)


def apply_method(method: str, lr: np.ndarray, model_map: dict[str, Path]) -> np.ndarray | None:
    from evaluation.baselines.fsr1 import bilinear, bicubic, lanczos2, fsr1_easu, fsr1_easu_rcas

    if method == "bilinear":
        return bilinear(lr)
    if method == "bicubic":
        return bicubic(lr)
    if method == "lanczos2":
        return lanczos2(lr)
    if method == "fsr1_easu":
        return fsr1_easu(lr)
    if method in ("fsr1_easu_rcas", "fsr1_rcas_moderate"):
        return fsr1_easu_rcas(lr, sharpness=0.3)
    if method in model_map:
        return _apply_raisr(lr, model_map[method])
    logger.warning("Unknown method: %s — skipping", method)
    return None


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path) -> dict:
    with open(manifest_path, encoding="utf-8") as f:
        return json.load(f)


def build_id_to_record(test_manifest_path: Path) -> dict[str, dict]:
    """Index d1_g1_test_manifest.jsonl by image_id."""
    records: dict[str, dict] = {}
    if not test_manifest_path.exists():
        return records
    with open(test_manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if "image_id" in d and "lr_path" in d:
                    records[d["image_id"]] = d
            except Exception:
                pass
    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="Generate trial images for Phase 10.6 human preference evaluation")
    parser.add_argument(
        "--manifest",
        default="artifacts/phase10_6/human_review/trial_manifest_internal.json",
        help="Path to trial_manifest_internal.json",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/phase10_6/human_review/images",
        help="Output root (images/{method}/{image_id}.png will be written here)",
    )
    parser.add_argument(
        "--test-manifest",
        default="outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl",
        help="Path to d1_g1_test_manifest.jsonl for LR path lookup",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=[],
        metavar="ID:PATH",
        help="Override model paths, e.g. j10_r1:outputs/phase10/polyphase_npz/j10_r1.npz",
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        metavar="METHOD",
        help="Restrict to specific methods (default: all required by manifest)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip images that already exist (default: True)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite existing images",
    )
    args = parser.parse_args()

    manifest_path = ROOT / args.manifest
    output_dir = ROOT / args.output_dir
    test_manifest_path = ROOT / args.test_manifest

    # Load trial manifest
    if not manifest_path.exists():
        logger.error("Manifest not found: %s", manifest_path)
        logger.error("Run phase10_6_human_review_package.py first.")
        return 1

    manifest = load_manifest(manifest_path)
    methods_required: list[str] = manifest.get("methods_required", [])
    source_image_ids: list[str] = manifest.get("source_image_ids", [])

    if not methods_required or not source_image_ids:
        # Fall back to scanning trials
        trials = manifest.get("trials", [])
        methods_required = sorted({t["left_method"] for t in trials} | {t["right_method"] for t in trials})
        source_image_ids = sorted({t["image_id"] for t in trials})

    if args.methods:
        methods_required = [m for m in methods_required if m in args.methods]

    logger.info("Methods: %s", methods_required)
    logger.info("Source images: %d", len(source_image_ids))

    # Build model map
    model_map: dict[str, Path] = {}
    for mid, rel in DEFAULT_MODEL_MAP.items():
        p = ROOT / rel
        if p.exists():
            model_map[mid] = p
    for spec in args.models:
        if ":" not in spec:
            continue
        mid, rel = spec.split(":", 1)
        p = Path(rel) if Path(rel).is_absolute() else ROOT / rel
        if p.exists():
            model_map[mid] = p
        else:
            logger.warning("Model file not found: %s (for %s)", p, mid)

    # Index LR paths from test manifest (also check trial entries directly)
    id_to_record = build_id_to_record(test_manifest_path)

    # Also index from trial entries (they store lr_path inline)
    for trial in manifest.get("trials", []):
        iid = trial.get("image_id", "")
        if iid and iid not in id_to_record and trial.get("lr_path"):
            id_to_record[iid] = trial

    skip_existing = args.skip_existing and not args.overwrite

    total = len(methods_required) * len(source_image_ids)
    done = 0
    skipped = 0
    failed = 0

    for image_id in source_image_ids:
        record = id_to_record.get(image_id)
        if record is None:
            logger.warning("No record for image_id=%s — skipping", image_id)
            failed += len(methods_required)
            continue

        lr_path = ROOT / record["lr_path"]
        if not lr_path.exists():
            logger.warning("LR image not found: %s", lr_path)
            failed += len(methods_required)
            continue

        lr = load_image(lr_path)
        if lr is None:
            failed += len(methods_required)
            continue

        for method in methods_required:
            out_path = output_dir / method / f"{image_id}.png"
            if skip_existing and out_path.exists():
                skipped += 1
                continue

            result = apply_method(method, lr, model_map)
            if result is None:
                failed += 1
                continue

            save_png(result, out_path)
            done += 1
            logger.info("[%d/%d] %s / %s", done + skipped, total, method, image_id)

    logger.info("Done: %d generated, %d skipped (existing), %d failed", done, skipped, failed)
    if failed:
        logger.warning("%d images failed — check warnings above", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
