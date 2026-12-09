"""Exact / decoded-pixel / optional perceptual duplicate detection and split-leakage detection (spec 8.2)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from PIL import Image

from .manifest import Manifest
from .validation import pixel_hash, sha256_file


def average_hash(path, size: int = 8) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.float64)
    bits = (a > a.mean()).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def find_duplicates(m: Manifest, perceptual: bool = False, max_hamming: int = 4) -> list[dict]:
    """Groups of records that are the same source image. kind: file_sha256 | pixel_sha256 | perceptual."""
    out = []
    for kind, fn in (("file_sha256", sha256_file), ("pixel_sha256", pixel_hash)):
        groups = defaultdict(list)
        for r in m.records:
            groups[fn(m.resolve(r["hr_path"]))].append(r["image_id"])
        out += [dict(kind=kind, ids=sorted(v)) for v in groups.values() if len(v) > 1]
    if perceptual:
        hs = {r["image_id"]: average_hash(m.resolve(r["hr_path"])) for r in m.records}
        ids = sorted(hs)
        for i, a in enumerate(ids):
            near = [b for b in ids[i + 1:] if hamming(hs[a], hs[b]) <= max_hamming]
            if near:
                out.append(dict(kind="perceptual", ids=[a] + near, max_hamming=max_hamming))
    return out


def find_leakage(m: Manifest, perceptual: bool = False) -> list[dict]:
    """Anything that must not cross a split boundary: duplicates (any kind), the same source_group, the same
    sequence/scene id. Returns one issue per offending group with the splits involved."""
    split = {r["image_id"]: r["split"] for r in m.records}
    issues = []
    for d in find_duplicates(m, perceptual):
        sp = sorted({split[i] for i in d["ids"]})
        if len(sp) > 1:
            issues.append(dict(reason=f"duplicate ({d['kind']})", ids=d["ids"], splits=sp))
    for key in ("source_group", "sequence_id", "scene_id"):
        groups = defaultdict(list)
        for r in m.records:
            if r.get(key):
                groups[r[key]].append(r)
        for g, rs in groups.items():
            sp = sorted({r["split"] for r in rs})
            if len(sp) > 1:
                issues.append(dict(reason=f"same {key} {g!r}", ids=sorted(r["image_id"] for r in rs), splits=sp))
    return issues
