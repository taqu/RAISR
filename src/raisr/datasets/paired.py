"""Open a dataset (legacy Phase 0/1 directory or Phase 2 JSONL manifest) and load aligned LR/HR pairs."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..degradation import crop_to_multiple, make_lr
from ..image_io import load_image
from . import degradation_profiles as dp
from .augmentation import transform_pair
from .manifest import Manifest


class DatasetHandle:
    """Uniform view used by calibration/training/evaluation: entries(split), fingerprint, load_pair(entry)."""

    def __init__(self, path: str | Path):
        path = Path(path)
        self.path = path
        if path.is_file() and path.suffix == ".jsonl":
            self.kind, self.manifest = "jsonl", Manifest.load(path)
            self._legacy = None
        else:
            from ..dataset import load_manifest
            self.kind, self.manifest, self._legacy = "legacy", None, load_manifest(path)

    @property
    def fingerprint(self) -> str:
        return self.manifest.fingerprint() if self.kind == "jsonl" else self._legacy["fingerprint"]

    def entries(self, split: str | None, for_training: bool = False) -> list[dict]:
        if self.kind == "legacy":
            from ..dataset import select_entries
            es = select_entries(self._legacy, split)
            return [dict(e, image_id=e["id"], category=e.get("category", "synthetic"), dataset=e.get("dataset", "legacy"))
                    for e in es]
        es = self.manifest.select(split)
        if for_training:
            ext = [e["image_id"] for e in es if e["external_benchmark"]]
            if ext:
                raise ValueError("external benchmark images must not be used for training, calibration or tuning: "
                                 + ", ".join(ext[:3]))
        return es

    def load_pair(self, entry: dict, scale: int = 2, transform: int = 0):
        """(lr float32 (h,w,3), hr float32 (h*s, w*s, 3)); invalid LR/HR sizes are an error, never resized."""
        if self.kind == "legacy":
            from ..dataset import load_pair
            lr, hr = load_pair(self.path, entry, scale)
        else:
            hr = load_image(self.manifest.resolve(entry["hr_path"]))
            if entry["lr_path"]:
                lr = load_image(self.manifest.resolve(entry["lr_path"]))
                if lr.shape[0] * scale != hr.shape[0] or lr.shape[1] * scale != hr.shape[1]:
                    raise ValueError(f"{entry['image_id']}: LR {lr.shape[:2]} x{scale} != HR {hr.shape[:2]} (not resized)")
            else:
                hr = crop_to_multiple(hr, scale)
                lr = make_lr(hr, scale, dp.profile_config(entry["degradation"]))
        return transform_pair(lr, hr, transform) if transform else (lr, hr)


def open_dataset(path) -> DatasetHandle:
    return DatasetHandle(path)
