"""Dataset adapters: turn directory layouts into manifest records (no downloads, no redistribution)."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from ..image_io import IMAGE_EXTENSIONS
from .manifest import ADAPTER_VERSION

ADAPTERS = ("folder", "div2k", "flickr2k", "set5", "set14", "bsd100", "urban100", "manga109", "pairs", "rendered")
EXTERNAL = {"set5", "set14", "bsd100", "urban100", "manga109"}     # never used for training/calibration/tuning
CATEGORY = {"urban100": "urban", "manga109": "line_art"}


def _images(d: Path, recursive=True):
    it = d.rglob("*") if recursive else d.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _rel(p: Path, root: Path) -> str:
    return p.relative_to(root).as_posix()


def _rec(dataset, root, hr: Path, split, category, group=None, **kw):
    iid = f"{dataset}_{hr.relative_to(root).with_suffix('').as_posix().replace('/', '_')}"
    return dict(image_id=iid, dataset=dataset, category=category, split=split, hr_path=_rel(hr, root), scale=2,
                source_group=group or iid, external_benchmark=dataset.lower() in EXTERNAL,
                adapter_version=ADAPTER_VERSION, **kw)


def discover(adapter: str, root: str | Path, lr_root: str | Path | None = None, dataset_name: str | None = None,
             category: str | None = None, split: str | None = None) -> tuple[list[dict], Path]:
    """Return (raw records, base_root); paths are relative to base_root (the manifest root). split '' -> assigned
    later by splitting.py unless the layout implies one. For 'pairs' base_root is the common parent of both trees."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset root not found: {root}")
    if adapter not in ADAPTERS:
        raise ValueError(f"unknown dataset adapter {adapter!r}; choose from {ADAPTERS}")
    name = dataset_name or adapter
    recs: list[dict] = []
    if adapter == "div2k":
        for sub, sp in (("train", "train"), ("valid", "val")):
            for d in sorted(p for p in root.iterdir() if p.is_dir() and sub in p.name.lower() and "hr" in p.name.lower()):
                recs += [_rec("DIV2K", root, p, sp, category or "natural") for p in _images(d)]
    elif adapter == "flickr2k":
        for d in sorted(p for p in root.iterdir() if p.is_dir() and "flickr2k" in p.name.lower()
                        and "lr" not in p.name.lower().replace("flickr2k", "")):
            recs += [_rec("Flickr2K", root, p, split or "train", category or "natural") for p in _images(d)]
    elif adapter in ("set5", "set14", "bsd100", "urban100", "manga109"):
        files = _images(root)
        hr = [p for p in files if p.stem.lower().endswith("_hr")] or [p for p in files if "lr" not in p.stem.lower()]
        recs = [_rec(adapter, root, p, "test", category or CATEGORY.get(adapter, "natural")) for p in hr]
    elif adapter == "folder":
        recs = [_rec(name, root, p, split or "", category or "natural") for p in _images(root)]
    elif adapter == "pairs":
        if lr_root is None:
            raise ValueError("adapter 'pairs' requires lr_root (explicit LR/HR image pairs)")
        lr_root = Path(lr_root)
        base = Path(os.path.commonpath([root.resolve(), lr_root.resolve()]))
        root = root.resolve()
        lrs = {_stem_key(p): p.resolve() for p in _images(lr_root)}
        for p in _images(root):
            lr = lrs.get(_stem_key(p))
            recs.append(_rec(name, base, p.resolve(), split or "", category or "natural", degradation="explicit_pair",
                             lr_path=_rel(lr, base) if lr else None))
        root = base
    elif adapter == "rendered":
        import json
        meta = root / "rendered_pairs.json"
        if not meta.is_file():
            raise FileNotFoundError(f"{meta} is required for rendered pairs (see docs/dataset_pipeline.md)")
        for e in json.loads(meta.read_text(encoding="utf-8"))["pairs"]:
            hr = root / e["hr"]
            iid = e.get("id") or hr.stem
            r = dict(image_id=f"{name}_{iid}", dataset=name, category=category or "rendered", split=split or "",
                     hr_path=e["hr"], lr_path=e["lr"], scale=2, degradation="rendered_pair",
                     source_group=e.get("sequence") or e.get("scene") or iid, sequence_id=e.get("sequence"),
                     scene_id=e.get("scene"), camera_id=e.get("camera"), exposure=e.get("exposure"),
                     tone_mapping=e.get("tone_mapping"), render_settings=e.get("render_settings"),
                     provenance=e.get("provenance"), adapter_version=ADAPTER_VERSION)
            recs.append(r)
    if not recs:
        raise ValueError(f"adapter {adapter!r} found no images under {root}")
    return recs, root


def _stem_key(p: Path) -> str:
    s = p.stem.lower()
    for suf in ("x2", "_x2", "_lr", "_srf_2_lr", "_srf_2_hr", "_hr"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return s


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)
