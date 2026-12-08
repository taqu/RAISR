"""Dataset preparation, manifest and image-level splitting."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .config import RaisrConfig
from .degradation import crop_to_multiple, make_lr
from .image_io import ImageError, list_images, load_image

MANIFEST_VERSION = 1


class DatasetError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_splits(ids: list[str], mode: str, val_fraction: float, test_fraction: float, seed: int):
    """Image-level split. mode 'auto' = seeded shuffle with fractions; else all one split."""
    if mode != "auto":
        if mode not in ("train", "val", "test"):
            raise DatasetError(f"unknown split mode {mode!r}")
        return {i: mode for i in ids}
    order = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(order))
    n_test = int(round(len(order) * test_fraction))
    n_val = int(round(len(order) * val_fraction))
    out = {}
    for rank, p in enumerate(perm):
        out[order[p]] = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
    return out


def manifest_fingerprint(entries: list[dict]) -> str:
    keys = [(e["id"], e["checksum"], e["split"], json.dumps(e["degradation"], sort_keys=True))
            for e in entries]
    return hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()


def prepare_dataset(input_dir: str | Path, output_dir: str | Path, cfg: RaisrConfig,
                    lr_dir: str | Path | None = None, split: str = "train") -> dict:
    """Write float32 LR arrays (lr/<id>.npy) and manifest.json.

    Synthetic mode (lr_dir None): LR from the HR image with the configured degradation.
    Paired mode: LR images are read from lr_dir (matched by file stem) and validated.
    """
    inp, out = Path(input_dir), Path(output_dir)
    files = list_images(inp)
    if not files:
        raise DatasetError(f"no images found in {inp}")
    ids = [p.stem for p in files]
    if len(set(ids)) != len(ids):
        raise DatasetError("duplicate image stems in input directory")
    lr_files = {}
    if lr_dir is not None:
        lr_files = {p.stem: p for p in list_images(lr_dir)}
    splits = assign_splits(ids, split, cfg.train.val_fraction, cfg.train.test_fraction, cfg.train.seed)
    (out / "lr").mkdir(parents=True, exist_ok=True)
    s = cfg.scale
    entries = []
    for p in files:
        hr = load_image(p)
        if lr_dir is None:
            hr = crop_to_multiple(hr, s)
            lr = make_lr(hr, s, cfg.degradation)
            lr_path, deg = None, dict(mode="synthetic", **cfg.to_dict()["degradation"], scale=s)
        else:
            if p.stem not in lr_files:
                raise DatasetError(f"no LR image for {p.name} in {lr_dir}")
            lr = load_image(lr_files[p.stem])
            if hr.shape[0] != lr.shape[0] * s or hr.shape[1] != lr.shape[1] * s:
                raise DatasetError(
                    f"inconsistent pair {p.stem}: HR {hr.shape[1]}x{hr.shape[0]} must equal "
                    f"{s} x LR {lr.shape[1]}x{lr.shape[0]}")
            lr_path, deg = str(lr_files[p.stem].resolve()), dict(mode="paired", scale=s)
        np.save(out / "lr" / f"{p.stem}.npy", lr.astype(np.float32))
        entries.append(dict(id=p.stem, hr_path=str(p.resolve()), lr_source_path=lr_path,
                            lr_array=f"lr/{p.stem}.npy", hr_size=[hr.shape[1], hr.shape[0]],
                            lr_size=[lr.shape[1], lr.shape[0]], split=splits[p.stem],
                            degradation=deg, checksum=sha256_file(p)))
    manifest = dict(version=MANIFEST_VERSION, seed=cfg.train.seed, scale=s, entries=entries,
                    fingerprint=manifest_fingerprint(entries))
    with open(out / "manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_manifest(dataset_dir: str | Path) -> dict:
    p = Path(dataset_dir) / "manifest.json"
    if not p.is_file():
        raise DatasetError(f"manifest.json not found in {dataset_dir} (run `raisr prepare`)")
    with open(p) as fh:
        m = json.load(fh)
    if m.get("version") != MANIFEST_VERSION:
        raise DatasetError(f"unsupported manifest version {m.get('version')}")
    return m


def select_entries(manifest: dict, split: str | None) -> list[dict]:
    es = sorted(manifest["entries"], key=lambda e: e["id"])
    return [e for e in es if split in (None, "all") or e["split"] == split]


def load_pair(dataset_dir: str | Path, entry: dict, scale: int):
    """Return (lr float32 (h,w,3), hr float32 (2h,2w,3)) with HR cropped to LR*scale."""
    lr = np.load(Path(dataset_dir) / entry["lr_array"], allow_pickle=False)
    try:
        hr = load_image(entry["hr_path"])
    except ImageError as e:
        raise DatasetError(str(e)) from None
    h, w = lr.shape[:2]
    if hr.shape[0] < h * scale or hr.shape[1] < w * scale:
        raise DatasetError(f"HR image for {entry['id']} smaller than LR*{scale}")
    return lr, hr[:h * scale, :w * scale]
