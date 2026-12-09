"""Dataset validation (spec 8.1): files, readability, sizes, LR/HR relation, ids, splits, colour, corruption."""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

from ..image_io import IMAGE_EXTENSIONS
from .manifest import Manifest, SPLITS


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_hash(path) -> str:
    """Hash of DECODED pixels (RGB uint8-equivalent) so re-encoded copies of the same image collide."""
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"))
    return hashlib.sha256(a.tobytes() + str(a.shape).encode()).hexdigest()


def _probe(path):
    """(width, height, mode) and a full decode to catch truncated/corrupted data."""
    with Image.open(path) as im:
        w, h, mode = im.width, im.height, im.mode
        im.load()
    return w, h, mode


def validate_manifest(m: Manifest, scale: int = 2, compute_hashes: bool = True) -> dict:
    """Returns {'ok', 'counts', 'issues'}; invalid pairs are REJECTED (reported), never resized."""
    issues: list[dict] = []

    def bad(rec, code, msg, severity="error"):
        issues.append(dict(image_id=rec["image_id"], code=code, severity=severity, message=msg))

    for r in m.records:
        if r["split"] not in SPLITS:
            bad(r, "split", f"invalid split {r['split']!r}")
        if r["scale"] != scale:
            bad(r, "scale", f"record scale {r['scale']} != expected {scale}")
        paths = {"hr": r["hr_path"]} | ({"lr": r["lr_path"]} if r["lr_path"] else {})
        dims = {}
        for kind, rel in paths.items():
            p = m.resolve(rel)
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                bad(r, "format", f"{kind}: unsupported extension {p.suffix!r}")
                continue
            if not p.is_file():
                bad(r, "missing", f"{kind}: file not found: {rel}")
                continue
            try:
                w, h, mode = _probe(p)
            except Exception as e:           # truncated / corrupt
                bad(r, "corrupt", f"{kind}: unreadable image ({type(e).__name__}: {e})")
                continue
            dims[kind] = (w, h)
            if mode in ("CMYK", "P", "LA", "RGBA", "PA"):
                bad(r, "colour", f"{kind}: mode {mode} is converted by the image policy (alpha dropped / ICC ignored)",
                    "warning")
            if compute_hashes:
                digest = sha256_file(p)
                key = f"{kind}_sha256"
                if r.get(key) and r[key] != digest:
                    bad(r, "checksum", f"{kind}: sha256 differs from the manifest (file changed)")
        if "hr" in dims:
            w, h = dims["hr"]
            if r.get("hr_width") and (r["hr_width"], r["hr_height"]) != (w, h):
                bad(r, "size", f"manifest HR size {r['hr_width']}x{r['hr_height']} != file {w}x{h}")
            if w < scale or h < scale:
                bad(r, "size", f"HR image {w}x{h} smaller than scale {scale}")
            if "lr" in dims:
                lw, lh = dims["lr"]
                if (lw * scale, lh * scale) != (w, h):
                    bad(r, "pair_size", f"LR {lw}x{lh} x{scale} != HR {w}x{h}: rejected, not resized")
            elif r["lr_path"] is None and r["degradation"] in ("explicit_pair", "rendered_pair"):
                bad(r, "pair_missing", "explicit/rendered pair record without an LR image")
            if r["lr_path"] is None and (w % scale or h % scale):
                bad(r, "crop", f"HR {w}x{h} not divisible by {scale}: will be cropped to a multiple", "warning")
    counts = dict(records=len(m.records), errors=sum(i["severity"] == "error" for i in issues),
                  warnings=sum(i["severity"] == "warning" for i in issues),
                  by_split={s: sum(r["split"] == s for r in m.records) for s in SPLITS},
                  by_category={c: sum(r["category"] == c for r in m.records) for c in sorted({r["category"] for r in m.records})})
    return dict(ok=counts["errors"] == 0, counts=counts, issues=issues, manifest_fingerprint=m.fingerprint())
