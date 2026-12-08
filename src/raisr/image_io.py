"""Image file I/O. Images are float32 RGB in [0, 1], shape (H, W, 3).

Policy (documented in docs/algorithm.md):
  * grayscale -> replicated to 3 channels; palette/1-bit -> RGB;
  * alpha channels are DROPPED (not composited); CMYK is converted by Pillow;
  * embedded ICC profiles are IGNORED (values are treated as gamma-encoded sRGB);
  * 16-bit grayscale is scaled by 1/65535, 8-bit by 1/255.
Quantization to 8 bit happens only in save_image().
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


class ImageError(ValueError):
    pass


def list_images(directory: str | Path) -> list[Path]:
    d = Path(directory)
    if not d.is_dir():
        raise ImageError(f"not a directory: {d}")
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("I;16", "I;16L", "I;16B", "I"):
                a = np.asarray(im, dtype=np.float64) / 65535.0
                return np.repeat(np.clip(a, 0, 1)[..., None], 3, axis=2).astype(np.float32)
            if im.mode == "F":
                a = np.clip(np.asarray(im, dtype=np.float64), 0, 1)
                return np.repeat(a[..., None], 3, axis=2).astype(np.float32)
            if im.mode in ("LA", "PA"):
                im = im.convert("RGBA")
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            a = np.asarray(im)
    except FileNotFoundError:
        raise ImageError(f"image not found: {path}") from None
    except OSError as e:
        raise ImageError(f"cannot read image {path}: {e}") from None
    a = a.astype(np.float32) / 255.0
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return np.ascontiguousarray(a)


def to_uint8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(a, dtype=np.float64) * 255.0), 0, 255).astype(np.uint8)


def save_image(path: str | Path, a: np.ndarray) -> None:
    """Save a float [0,1] array (H,W) or (H,W,3) as an 8-bit image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(a)).save(path)


def normalize_for_display(a: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """Return a NEW array scaled to [0,1] for visualization; the input is untouched."""
    a = np.asarray(a, dtype=np.float64)
    lo = float(np.min(a)) if lo is None else lo
    hi = float(np.max(a)) if hi is None else hi
    if hi <= lo:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)
