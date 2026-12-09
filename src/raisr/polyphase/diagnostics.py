"""Timers, counters and Phase 1 analysis helpers (theory counts, extended metrics, phase artifacts)."""
from __future__ import annotations

import contextlib
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, binary_dilation

from .coordinates import deinterleave_phases


class NullTimer:
    @contextlib.contextmanager
    def stage(self, name):
        yield


@dataclass
class StageTimer(NullTimer):
    times: dict = field(default_factory=dict)

    @contextlib.contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t0


@dataclass
class FeatureCounter:
    """Counts pixel positions at which the structure tensor / hash were evaluated."""
    evaluations: int = 0
    calls: int = 0
    eigen_evaluations: int = 0      # eigen-analysis + hash quantizations (V5 does 4 per LR pixel on 1 tensor)

    def add(self, n: int, eigen: int | None = None) -> None:
        self.evaluations += int(n)
        self.eigen_evaluations += int(n if eigen is None else eigen)
        self.calls += 1


def peak_process_memory_bytes() -> int | None:
    """Peak resident/working-set size of this process (cumulative since start)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
            return None
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(r * (1 if sys.platform == "darwin" else 1024))
    except Exception:
        return None


# ---- theoretical cost -----------------------------------------------------
def macs_per_frame(filter_size: int, lr_w: int, lr_h: int, domain: str) -> dict:
    taps = filter_size ** 2
    hr_px = 4 * lr_w * lr_h
    return dict(filter_size=filter_size, domain=domain, macs_per_hr_pixel=taps,
                macs_per_lr_pixel=4 * taps, macs_per_frame=taps * hr_px)


def data_reuse(filter_size: int) -> dict:
    taps = filter_size ** 2
    return dict(unique_lr_samples_per_block=taps, naive_sample_loads_per_block=4 * taps,
                polyphase_sample_loads_per_block=taps, input_reuse_factor=4.0,
                coefficients_per_hash=4 * taps, coefficient_loads_per_block=4 * taps,
                output_pixels_per_block=4)


# ---- extended quality metrics ---------------------------------------------
def region_masks(gt_luma: np.ndarray, edge_thr: float = 0.05):
    """edge: |grad| > thr dilated by 2 px; flat: |grad| tiny and >2 px away from edges."""
    gy, gx = np.gradient(gt_luma)
    mag = np.hypot(gx, gy)
    edge = binary_dilation(mag > edge_thr, iterations=2)
    flat = ~binary_dilation(mag > edge_thr * 0.1, iterations=2)
    return edge, flat


def extended_metrics(pred_luma_unclipped: np.ndarray, gt_luma: np.ndarray, border: int = 0) -> dict:
    p, g = np.asarray(pred_luma_unclipped, np.float64), np.asarray(gt_luma, np.float64)
    sl = (slice(border, -border), slice(border, -border)) if border else (slice(None), slice(None))
    pc = np.clip(p, 0, 1)
    edge, flat = region_masks(g)
    err = (pc - g)[sl]

    def rm(mask):
        m = mask[sl]
        return float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else None
    gmax, gmin = maximum_filter(g, size=5), minimum_filter(g, size=5)
    over = np.maximum(pc - gmax, 0)[sl]
    under = np.maximum(gmin - pc, 0)[sl]
    oor = float(np.mean(((p < 0) | (p > 1))[sl]))
    return dict(edge_rmse=rm(edge), flat_rmse=rm(flat), edge_fraction=float(edge[sl].mean()),
                flat_fraction=float(flat[sl].mean()), overshoot_max=float(over.max()),
                overshoot_mean=float(over.mean()), undershoot_max=float(under.max()),
                undershoot_mean=float(under.mean()), out_of_range_ratio=oor)


def phase_metrics(pred_luma: np.ndarray, gt_luma: np.ndarray, border: int = 0) -> dict:
    """Phase-specific error statistics: do the four output phases show a periodic 2x2 artifact?"""
    h, w = (pred_luma.shape[0] // 2) * 2, (pred_luma.shape[1] // 2) * 2
    e = (np.asarray(pred_luma, np.float64)[:h, :w] - np.asarray(gt_luma, np.float64)[:h, :w])
    if border:
        b = (border + 1) // 2
        ph = deinterleave_phases(e)[b:-b, b:-b]
    else:
        ph = deinterleave_phases(e)
    bias = ph.reshape(-1, 4).mean(axis=0)
    rmse = np.sqrt((ph.reshape(-1, 4) ** 2).mean(axis=0))
    mse = float((ph ** 2).mean())
    out = {f"phase_rmse_p{i}": float(rmse[i]) for i in range(4)}
    out.update({f"phase_bias_p{i}": float(bias[i]) for i in range(4)})
    out["phase_rmse_spread"] = float(rmse.max() - rmse.min())
    out["phase_periodic_ratio"] = float(np.var(bias) / mse) if mse > 0 else 0.0  # share of MSE in the 2x2 mean pattern
    return out


def block_boundary_ratio(luma: np.ndarray) -> float:
    """mean|d| across 2x2-block boundaries / mean|d| inside blocks (horizontal+vertical); ~1 for smooth data."""
    a = np.asarray(luma, np.float64)
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    a = a[:h, :w]
    dx, dy = np.abs(np.diff(a, axis=1)), np.abs(np.diff(a, axis=0))
    inside = np.concatenate([dx[:, 0::2].ravel(), dy[0::2, :].ravel()])
    across = np.concatenate([dx[:, 1::2].ravel(), dy[1::2, :].ravel()])
    return float(across.mean() / inside.mean()) if inside.mean() > 0 else 1.0
