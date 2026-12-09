"""Versioned JSONL dataset manifest (v2). Paths are RELATIVE to the manifest's root; no absolute workstation paths.

Line 1 is a header object {"manifest_version": 2, "root": ".", "scale": 2, ...}; every other line is one record.
Legacy Phase 0/1 `manifest.json` directories remain supported by `paired.open_dataset`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath

MANIFEST_VERSION = 2
ADAPTER_VERSION = "1"
CATEGORIES = ("natural", "urban", "synthetic", "rendered", "line_art")
SPLITS = ("train", "val", "test")
REQUIRED = ("image_id", "dataset", "category", "split", "hr_path", "scale", "source_group")
OPTIONAL_DEFAULTS = dict(lr_path=None, hr_width=None, hr_height=None, degradation="bicubic_aa", hr_sha256=None,
                         lr_sha256=None, pixel_sha256=None, external_benchmark=False, sequence_id=None,
                         scene_id=None, camera_id=None, provenance=None, color_space="srgb_gamma",
                         bit_depth=8, exposure=None, tone_mapping=None, render_settings=None,
                         adapter_version=ADAPTER_VERSION, downsampling=None)


class ManifestError(ValueError):
    pass


def normalize_record(rec: dict) -> dict:
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        raise ManifestError(f"record {rec.get('image_id', '?')!r} lacks fields: {', '.join(missing)}")
    out = {**OPTIONAL_DEFAULTS, **rec}
    if out["split"] not in SPLITS:
        raise ManifestError(f"{out['image_id']}: split must be one of {SPLITS}, got {out['split']!r}")
    if out["category"] not in CATEGORIES:
        raise ManifestError(f"{out['image_id']}: unknown category {out['category']!r}")
    for k in ("hr_path", "lr_path"):
        p = out[k]
        if p is not None and (PurePosixPath(p).is_absolute() or PureWindowsPath(p).is_absolute()
                              or PureWindowsPath(p).drive or ".." in PurePosixPath(p).parts or "\\" in p):
            raise ManifestError(f"{out['image_id']}: {k} must be a relative POSIX path inside the root, got {p!r}")
    if int(out["scale"]) < 1:
        raise ManifestError(f"{out['image_id']}: invalid scale")
    return out


class Manifest:
    def __init__(self, records: list[dict], root: str | Path = ".", header: dict | None = None):
        self.root = Path(root)
        self.header = dict(header or {})
        self.records = [normalize_record(r) for r in records]
        ids = [r["image_id"] for r in self.records]
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise ManifestError(f"duplicate image_id: {dup[:5]}")

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "Manifest":
        path = Path(path)
        try:
            lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        except (OSError, json.JSONDecodeError) as e:
            raise ManifestError(f"cannot read manifest {path}: {e}") from None
        if not lines or lines[0].get("manifest_version") != MANIFEST_VERSION:
            raise ManifestError(f"unsupported manifest version in {path} (expected {MANIFEST_VERSION})")
        header = lines[0]
        return cls(lines[1:], (path.parent / header.get("root", ".")).resolve(), header)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            root_rel = Path(os.path.relpath(Path(self.root).resolve(), path.parent.resolve())).as_posix()
        except ValueError:
            raise ManifestError("manifest and dataset root are on different drives: no relative root exists") from None
        header = dict(self.header, manifest_version=MANIFEST_VERSION, root=root_rel)
        text = "\n".join([json.dumps(header, sort_keys=True)] + [json.dumps(r, sort_keys=True) for r in self.records])
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text + "\n", encoding="utf-8", newline="\n")
        tmp.replace(path)

    # ------------------------------------------------------------------ queries
    def select(self, split: str | None = None, category: str | None = None, dataset: str | None = None) -> list[dict]:
        return sorted((r for r in self.records
                       if (split in (None, "all") or r["split"] == split)
                       and (category is None or r["category"] == category)
                       and (dataset is None or r["dataset"] == dataset)), key=lambda r: r["image_id"])

    def fingerprint(self) -> str:
        """Content fingerprint independent of the workstation: records only (relative paths, hashes, splits)."""
        canon = sorted(json.dumps(r, sort_keys=True) for r in self.records)
        return hashlib.sha256(json.dumps([MANIFEST_VERSION, canon]).encode()).hexdigest()

    def resolve(self, rel: str) -> Path:
        return self.root / rel
