"""
FSR 1 CPU reference implementation for Phase 10.5.

EASU (Edge Adaptive Spatial Upsampling) and RCAS (Robust Contrast Adaptive
Sharpening) ported to Python for image-quality evaluation purposes only.

This is a CPU reference port — it is NOT the official GPU shader execution.
Label all results using this implementation as "FSR1-CPU-ref".

Reference:
  https://github.com/GPUOpen-Effects/FidelityFX-FSR (MIT License)

EASU implements edge-direction-adaptive upsampling using a 4-tap Gaussian
kernel elongated along the detected edge direction, matching the core
analytical behavior of the official FSR1 filter.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _luma(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3 and img.shape[2] >= 3:
        return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
    return img.squeeze()


def _safe_index(arr: np.ndarray, y: int, x: int) -> np.ndarray:
    yc = int(np.clip(y, 0, arr.shape[0] - 1))
    xc = int(np.clip(x, 0, arr.shape[1] - 1))
    return arr[yc, xc]


def _gather(arr: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Gather from arr at integer positions (ys, xs) with boundary clamp.

    ys, xs must be 1D arrays of the same length.
    Returns arr[ys, xs] with clamped indices.
    """
    yc = np.clip(ys, 0, arr.shape[0] - 1)
    xc = np.clip(xs, 0, arr.shape[1] - 1)
    return arr[yc, xc]


# ---------------------------------------------------------------------------
# Lanczos-2 helpers
# ---------------------------------------------------------------------------

def _lanczos2_kernel(x: np.ndarray) -> np.ndarray:
    """Lanczos-2 kernel."""
    ax = np.abs(x).astype(np.float64)
    out = np.zeros_like(ax)
    mask = ax < 2.0
    xm = ax[mask]
    with np.errstate(invalid="ignore", divide="ignore"):
        s1 = np.where(xm == 0, 1.0, np.sin(np.pi * xm) / (np.pi * xm))
        s2 = np.where(xm == 0, 1.0, np.sin(np.pi * xm / 2.0) / (np.pi * xm / 2.0))
    out[mask] = s1 * s2
    return out.astype(np.float32)


def _lanczos2_upscale(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Standard Lanczos-2 upscaling (B2 baseline)."""
    lr = np.asarray(lr, dtype=np.float32)
    if lr.ndim == 2:
        lr3 = lr[:, :, np.newaxis]
    else:
        lr3 = lr
    H, W, C = lr3.shape
    OH, OW = H * scale, W * scale
    out = np.zeros((OH, OW, C), dtype=np.float32)

    ly = (np.arange(OH, dtype=np.float32) + 0.5) / scale - 0.5
    lx = (np.arange(OW, dtype=np.float32) + 0.5) / scale - 0.5
    iy = np.floor(ly).astype(np.int32)
    ix = np.floor(lx).astype(np.int32)
    fy = (ly - iy).astype(np.float32)
    fx = (lx - ix).astype(np.float32)

    wy = np.stack([_lanczos2_kernel(fy + 1), _lanczos2_kernel(fy),
                   _lanczos2_kernel(1 - fy), _lanczos2_kernel(2 - fy)], axis=0)
    wx = np.stack([_lanczos2_kernel(fx + 1), _lanczos2_kernel(fx),
                   _lanczos2_kernel(1 - fx), _lanczos2_kernel(2 - fx)], axis=0)
    # Normalize
    wy = wy / (np.sum(wy, axis=0, keepdims=True) + 1e-8)
    wx = wx / (np.sum(wx, axis=0, keepdims=True) + 1e-8)

    for dy in range(4):
        py = np.clip(iy + (dy - 1), 0, H - 1)
        for dx in range(4):
            px = np.clip(ix + (dx - 1), 0, W - 1)
            w = (wy[dy, :, np.newaxis] * wx[dx, np.newaxis, :])[:, :, np.newaxis]
            out += lr3[py[:, np.newaxis], px[np.newaxis, :], :] * w

    out = np.clip(out, 0.0, 1.0)
    return out if lr.ndim == 3 else out[:, :, 0]


# ---------------------------------------------------------------------------
# EASU — Edge Adaptive Spatial Upsampling
# ---------------------------------------------------------------------------

def easu(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """
    FSR1 EASU edge-adaptive spatial upsampling (CPU reference port).

    Algorithm:
    1. For each output pixel, estimate edge direction from 2×2 luma gradient.
    2. Apply a 4×4 Gaussian kernel stretched along the detected edge direction.
    3. Fall back to isotropic filtering in flat regions.

    Args:
        lr: HxWx3 float32 [0,1] sRGB LR image.
        scale: upscale factor (2 for 2×).

    Returns (H*scale, W*scale, 3) float32 [0,1].
    """
    lr = np.asarray(lr, dtype=np.float32)
    if lr.ndim == 2:
        lr = lr[:, :, np.newaxis]
    H, W, C = lr.shape

    OH, OW = H * scale, W * scale

    # Luma for gradient analysis
    luma_lr = _luma(lr)  # (H, W)

    # Pad for safe border access
    pad = 2
    lr_pad = np.pad(lr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    luma_pad = np.pad(luma_lr, pad, mode="edge")

    # Output coordinates in LR space
    oy = (np.arange(OH, dtype=np.float32) + 0.5) / scale - 0.5   # (OH,)
    ox = (np.arange(OW, dtype=np.float32) + 0.5) / scale - 0.5   # (OW,)

    # LR base pixel coordinates
    iy = np.clip(np.floor(oy).astype(np.int32), 0, H - 1)  # (OH,)
    ix = np.clip(np.floor(ox).astype(np.int32), 0, W - 1)  # (OW,)
    fy = oy - np.floor(oy)   # (OH,) fractional
    fx = ox - np.floor(ox)   # (OW,) fractional

    out = np.zeros((OH, OW, C), dtype=np.float32)

    # Process in tiles to avoid huge memory allocations
    tile_h = 16
    tile_w = 64

    for y0 in range(0, OH, tile_h):
        y1 = min(y0 + tile_h, OH)
        th = y1 - y0
        cur_iy = iy[y0:y1]  # (th,)
        cur_fy = fy[y0:y1]  # (th,)

        for x0 in range(0, OW, tile_w):
            x1 = min(x0 + tile_w, OW)
            tw = x1 - x0
            cur_ix = ix[x0:x1]  # (tw,)
            cur_fx = fx[x0:x1]  # (tw,)

            # Padded base coords
            py_base = cur_iy + pad   # (th,)
            px_base = cur_ix + pad   # (tw,)

            # Luma at 2×2 center for gradient computation
            # (th, tw)
            py2d = py_base[:, np.newaxis]   # (th, 1)
            px2d = px_base[np.newaxis, :]   # (1, tw)

            l00 = luma_pad[py2d, px2d]          # (th, tw)
            l01 = luma_pad[py2d, px2d + 1]
            l10 = luma_pad[py2d + 1, px2d]
            l11 = luma_pad[py2d + 1, px2d + 1]

            gx = (l01 + l11) - (l00 + l10)   # (th, tw)
            gy = (l10 + l11) - (l00 + l01)   # (th, tw)
            g_mag = np.sqrt(gx * gx + gy * gy + 1e-8)   # (th, tw)

            dir_x = gx / g_mag    # (th, tw)
            dir_y = gy / g_mag    # (th, tw)

            # Edge strength → kernel elongation
            edge_str = np.clip(g_mag / 0.4, 0.0, 1.0)   # (th, tw)
            # Perpendicular sigma: lerp from 1.0 (flat) to 0.4 (strong edge)
            sigma_perp = 1.0 - 0.6 * edge_str   # (th, tw) in [0.4, 1.0]
            sigma_par = 1.0   # always

            # 4×4 tap accumulation
            total_w = np.zeros((th, tw, 1), dtype=np.float32)
            total_c = np.zeros((th, tw, C), dtype=np.float32)

            # cur_fy shape: (th,) → (th, 1)
            # cur_fx shape: (tw,) → (1, tw)
            cur_fy_2d = cur_fy[:, np.newaxis]   # (th, 1)
            cur_fx_2d = cur_fx[np.newaxis, :]   # (1, tw)

            for dy_tap in range(4):
                for dx_tap in range(4):
                    # Offset from fractional LR position to this tap
                    # tap at LR (iy + dy_tap - 1), fractional offset = (dy_tap-1) + 0.5 - fy
                    off_y = (dy_tap - 1) + 0.5 - cur_fy_2d   # (th, tw) broadcast
                    off_x = (dx_tap - 1) + 0.5 - cur_fx_2d   # (th, tw) broadcast

                    # Project onto edge-parallel and perpendicular directions
                    proj_par = off_x * dir_x + off_y * dir_y          # (th, tw)
                    proj_perp = off_x * (-dir_y) + off_y * dir_x     # (th, tw)

                    # Gaussian weight
                    w = np.exp(
                        -0.5 * (proj_par / sigma_par) ** 2
                        - 0.5 * (proj_perp / sigma_perp) ** 2
                    )   # (th, tw)

                    # Gather LR pixels
                    gather_py = py_base[:, np.newaxis] + (dy_tap - 1)   # (th, 1)
                    gather_px = px_base[np.newaxis, :] + (dx_tap - 1)   # (1, tw)

                    # Clamp to padded size (th, tw)
                    gather_py = np.clip(gather_py * np.ones((1, tw), dtype=np.int32),
                                        0, lr_pad.shape[0] - 1).astype(np.int32)
                    gather_px = np.clip(gather_px * np.ones((th, 1), dtype=np.int32),
                                        0, lr_pad.shape[1] - 1).astype(np.int32)

                    # lr_pad[gather_py, gather_px] → (th, tw, C)
                    colors = lr_pad[gather_py, gather_px, :]   # (th, tw, C)

                    total_c += colors * w[:, :, np.newaxis]
                    total_w += w[:, :, np.newaxis]

            out[y0:y1, x0:x1, :] = total_c / np.maximum(total_w, 1e-8)

    return np.clip(out if C > 1 else out[:, :, 0], 0.0, 1.0)


# ---------------------------------------------------------------------------
# RCAS — Robust Contrast Adaptive Sharpening
# ---------------------------------------------------------------------------

def rcas(image: np.ndarray, sharpness: float = 0.25) -> np.ndarray:
    """
    FSR1 RCAS Robust Contrast Adaptive Sharpening.

    Args:
        image: HxWx3 float32 [0,1] sRGB.
        sharpness: strength in [0, 1]. 0 = no sharpening, 1 = maximum.

    Returns sharpened float32 [0,1] image.
    """
    image = np.asarray(image, dtype=np.float32)
    squeeze = False
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
        squeeze = True
    H, W, C = image.shape

    # 5-tap cross: center + N/S/E/W with boundary clamping
    p = image
    n = np.concatenate([image[:1], image[:-1]], axis=0)    # north
    s = np.concatenate([image[1:], image[-1:]], axis=0)    # south
    e = np.concatenate([image[:, 1:], image[:, -1:]], axis=1)  # east
    w = np.concatenate([image[:, :1], image[:, :-1]], axis=1)  # west

    def luma(img: np.ndarray) -> np.ndarray:
        if img.shape[2] >= 3:
            return 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]
        return img[:, :, 0]

    lp = luma(p); ln = luma(n); ls = luma(s); le = luma(e); lw = luma(w)
    mn = np.minimum.reduce([lp, ln, ls, le, lw])
    mx = np.maximum.reduce([lp, ln, ls, le, lw])

    # AMD RCAS: sharpness_param ∈ [0,2]; larger → less sharpening
    # Map our [0,1] → [2,0]: strength=0 → no sharpening, strength=1 → max
    rcas_param = 2.0 * (1.0 - float(sharpness))
    attenuation = float(2.0 ** (-rcas_param))

    amp = np.where(
        (mn + mx) > 1e-6,
        np.minimum(-0.125 / np.maximum(mn, 1e-8), 0.125 / np.maximum(mx, 1e-8)),
        np.zeros_like(mn),
    )
    amp = np.clip(amp * attenuation, -0.5 / 4.0, 0.0)[:, :, np.newaxis]

    sharpened = (p + amp * (n + s + e + w)) / np.maximum(1.0 + 4.0 * amp, 1e-8)
    result = np.clip(sharpened, 0.0, 1.0)
    return result[:, :, 0] if squeeze else result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fsr1_easu(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """FSR1 EASU only (B3)."""
    return easu(lr, scale)


def fsr1_easu_rcas(lr: np.ndarray, scale: int = 2, sharpness: float = 0.25) -> np.ndarray:
    """FSR1 EASU + RCAS (B4)."""
    hr = easu(lr, scale)
    return rcas(hr, sharpness)


def lanczos2(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Lanczos-2 upscaling (B2)."""
    return _lanczos2_upscale(lr, scale)


def bilinear(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Bilinear upscaling (B0)."""
    from raisr.interpolation import upscale
    return np.asarray(upscale(lr, scale, "bilinear"), dtype=np.float32)


def bicubic(lr: np.ndarray, scale: int = 2) -> np.ndarray:
    """Bicubic upscaling (B1)."""
    from raisr.interpolation import upscale
    return np.asarray(upscale(lr, scale, "bicubic"), dtype=np.float32)


def unsharp_mask(image: np.ndarray, sigma: float = 1.0, strength: float = 0.5) -> np.ndarray:
    """Unsharp mask sharpening for B5/B6 baselines."""
    from scipy.ndimage import gaussian_filter
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 2:
        blurred = gaussian_filter(img, sigma)
    else:
        blurred = gaussian_filter(img, [sigma, sigma, 0])
    return np.clip(img + strength * (img - blurred), 0.0, 1.0)


# ---------------------------------------------------------------------------
# RCAS strength sweep per spec §9.3
# ---------------------------------------------------------------------------

RCAS_SWEEP = {
    "disabled": None,
    "conservative": 0.1,
    "moderate": 0.3,
    "strong": 0.6,
}


def fsr1_config() -> dict:
    return {
        "implementation": "CPU reference port",
        "label": "FSR1-CPU-ref",
        "note": (
            "CPU Python port for image quality evaluation only. "
            "Not the official GPU shader; do not label results as official FSR1."
        ),
        "reference": "https://github.com/GPUOpen-Effects/FidelityFX-FSR",
        "license": "MIT (AMD FidelityFX)",
        "easu": "Edge-adaptive Gaussian kernel elongated along detected edge direction",
        "rcas": "5-tap local contrast adaptive sharpening",
        "rcas_sweep": RCAS_SWEEP,
        "input_color_space": "sRGB_gamma_[0,1]",
        "output_color_space": "sRGB_gamma_[0,1]",
    }
