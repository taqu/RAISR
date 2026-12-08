"""HR -> LR degradation used for synthetic training/evaluation pairs."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .config import DegradationConfig
from .interpolation import resize

_PIL = {"bicubic": Image.BICUBIC, "bilinear": Image.BILINEAR}


def crop_to_multiple(img: np.ndarray, scale: int) -> np.ndarray:
    h, w = img.shape[:2]
    hh, ww = h - h % scale, w - w % scale
    if hh == 0 or ww == 0:
        raise ValueError(f"image {w}x{h} is smaller than the scale factor {scale}")
    return img[:hh, :ww]


def _pil_resize_channel(ch: np.ndarray, out_h: int, out_w: int, method: str) -> np.ndarray:
    im = Image.fromarray(np.ascontiguousarray(ch, dtype=np.float32), mode="F")
    return np.asarray(im.resize((out_w, out_h), _PIL[method]), dtype=np.float64)


def downsample(img: np.ndarray, scale: int, cfg: DegradationConfig) -> np.ndarray:
    """Downsample (H,W) or (H,W,C) float image by an integer factor.

    H and W are first cropped to multiples of `scale`. 'bicubic'/'bilinear' with
    antialias use Pillow's support-scaled convolution (float mode, no 8-bit
    quantization); without antialias the explicit point-sampling kernels of
    interpolation.py are used. 'area' is the exact box average.
    """
    a = crop_to_multiple(np.asarray(img, dtype=np.float64), scale)
    if cfg.prefilter_sigma > 0:
        sig = (cfg.prefilter_sigma, cfg.prefilter_sigma) + ((0,) if a.ndim == 3 else ())
        a = gaussian_filter(a, sig, mode="nearest")
    h, w = a.shape[:2]
    oh, ow = h // scale, w // scale
    if cfg.method == "area":
        shp = (oh, scale, ow, scale) + a.shape[2:]
        return a.reshape(shp).mean(axis=(1, 3))
    if not cfg.antialias:
        return resize(a, oh, ow, cfg.method)
    if a.ndim == 2:
        return _pil_resize_channel(a, oh, ow, cfg.method)
    return np.stack([_pil_resize_channel(a[..., c], oh, ow, cfg.method)
                     for c in range(a.shape[2])], axis=-1)


def make_lr(hr_rgb: np.ndarray, scale: int, cfg: DegradationConfig) -> np.ndarray:
    """Float32 LR image in [0,1] (kept in float: no 8-bit quantization)."""
    return np.clip(downsample(hr_rgb, scale, cfg), 0.0, 1.0).astype(np.float32)
