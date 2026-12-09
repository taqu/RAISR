"""Build a versioned JSONL manifest from a dataset directory (no network, no copying of image data)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from .discovery import discover
from .manifest import Manifest
from .splitting import assign_splits
from .validation import pixel_hash, sha256_file


def build_manifest(adapter: str, input_dir, output, *, lr_input=None, name=None, category=None, split=None,
                   val_fraction=0.1, test_fraction=0.1, seed=42, scale=2, degradation="bicubic_aa",
                   compute_hashes=True) -> Manifest:
    recs, base = discover(adapter, input_dir, lr_input, name, category, split)
    output = Path(output)
    out = []
    for r in recs:
        r = dict(r, scale=scale)
        if r.get("degradation") not in ("explicit_pair", "rendered_pair"):
            r["degradation"] = degradation
        p = base / r["hr_path"]
        with Image.open(p) as im:
            r["hr_width"], r["hr_height"], r["bit_depth"] = im.width, im.height, 16 if im.mode.startswith("I;16") else 8
        if compute_hashes:
            r["hr_sha256"] = sha256_file(p)
            r["pixel_sha256"] = pixel_hash(p)
            if r.get("lr_path"):
                r["lr_sha256"] = sha256_file(base / r["lr_path"])
        out.append(r)
    unassigned = {r["image_id"] for r in out if not r["split"]}
    for r in out:
        r["split"] = r["split"] or "train"                    # placeholder, reassigned group-aware below
    m = Manifest(out, base, dict(adapter=adapter, scale=scale, seed=seed))
    if unassigned:
        sub = assign_splits(Manifest([r for r in m.records if r["image_id"] in unassigned], base, m.header),
                            val_fraction, test_fraction, seed, respect_existing=False)
        new = {r["image_id"]: r["split"] for r in sub.records}
        m = Manifest([dict(r, split=new.get(r["image_id"], r["split"])) for r in m.records], base, m.header)
    m.save(output)
    return m
