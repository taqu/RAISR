"""Image validation helpers for the dataset pipeline (Phase 9.5).

Distinct from src/raisr/datasets/validation.py which validates Phase 2 JSONL
manifests.  This module validates individual image files during ingestion.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as e:
    raise ImportError("Pillow is required: pip install pillow") from e


class ValidationResult(NamedTuple):
    valid: bool
    reason: str
    width: int
    height: int
    image_format: str


def validate_image(
    path: str | Path,
    min_short_edge: int = 720,
    allow_animated: bool = False,
) -> ValidationResult:
    """Validate an image file for dataset inclusion.

    Checks:
    - Readable by Pillow (not corrupt/truncated).
    - Minimum short-edge dimension.
    - Animated detection (GIF/APNG/WebP).
    - Not a decompression bomb.

    Returns:
        ValidationResult(valid, reason, width, height, image_format)
    """
    path = Path(path)
    if not path.is_file():
        return ValidationResult(False, "file not found", 0, 0, "")

    if is_decompression_bomb(path):
        return ValidationResult(False, "decompression bomb risk", 0, 0, "")

    try:
        with Image.open(path) as im:
            fmt = im.format or path.suffix.lstrip(".").upper()
            w, h = im.size
            # Force full decode to catch truncated images
            im.load()
            animated = _is_animated(im)
    except (UnidentifiedImageError, OSError, SyntaxError, struct.error) as e:
        return ValidationResult(False, f"unreadable: {e}", 0, 0, "")
    except Exception as e:
        return ValidationResult(False, f"error opening image: {e}", 0, 0, "")

    if animated and not allow_animated:
        return ValidationResult(False, "animated image not allowed", w, h, fmt)

    short_edge = min(w, h)
    if short_edge < min_short_edge:
        return ValidationResult(
            False,
            f"short edge {short_edge} < minimum {min_short_edge}",
            w, h, fmt,
        )

    return ValidationResult(True, "ok", w, h, fmt)


def compute_sha256(path: str | Path) -> str:
    """Return hex SHA-256 of the raw file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pixel_hash(path: str | Path) -> str:
    """Return hex SHA-256 of the decoded RGB pixel data.

    Re-encoded copies of the same image (e.g. different JPEG quality) will
    produce a different pixel hash.  This is intentional: we use this for
    detecting EXACT duplicates at the pixel level.
    """
    with Image.open(path) as im:
        import numpy as np
        arr = np.asarray(im.convert("RGB"))
    h = hashlib.sha256()
    h.update(arr.tobytes())
    h.update(str(arr.shape).encode())
    return h.hexdigest()


def is_decompression_bomb(path: str | Path) -> bool:
    """Return True if the image exceeds Pillow's MAX_IMAGE_PIXELS threshold."""
    # Temporarily disable the warning/exception and check manually.
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        # Read just the header to get dimensions without decoding pixels.
        Image.MAX_IMAGE_PIXELS = None  # disable bomb check for the probe
        with Image.open(path) as im:
            w, h = im.size
        pixels = w * h
        # Use Pillow's default threshold (1/4 of MAX_IMAGE_PIXELS default)
        threshold = old_limit if old_limit is not None else 178956970
        return pixels > threshold
    except Exception:
        return False
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


# ------------------------------------------------------------------ helpers

def _is_animated(im: Image.Image) -> bool:
    """Detect animated images (GIF, APNG, WebP animation)."""
    try:
        return getattr(im, "is_animated", False) or im.n_frames > 1  # type: ignore[attr-defined]
    except (AttributeError, EOFError):
        return False
