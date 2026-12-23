"""Shared identifiers, paths and file helpers for Phase 10.6.1."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_VERSION = "raisr-timing/2"
MODELS = {"j10_r1": "J10-R1", "j3_r1": "J3-R1", "j3_d1": "J3-D1", "j9_d1": "J9-D1"}
EXPECTED_SUPPORT = {"j10_r1": (3, 9, 1), "j3_r1": (5, 13, 48), "j3_d1": (5, 13, 48), "j9_d1": (5, 13, 1)}  # size, taps, bins
BASELINES = ("bilinear", "bicubic", "lanczos2")
FSR1 = ("fsr1_easu", "fsr1_easu_rcas")
METHODS = BASELINES + FSR1 + tuple(MODELS)
SIZES = {"FHD": (960, 540), "QHD": (1280, 720), "4K": (1920, 1080)}   # label -> LR (w, h)


def model_dir(method: str) -> Path:
    return ROOT / "outputs" / "phase10" / "runtime_models" / MODELS[method]


def shader_dir(method: str) -> Path:
    """RAISR: the method's own specialization. Baselines / FSR1: one explicit, fixed build (j10_r1's)."""
    return ROOT / f"build-p1061-{method if method in MODELS else 'j10_r1'}" / "shaders"


def exe(name: str) -> Path:
    sub = "benchmark" if name == "RaisrBenchmark" else "fsr1_reference"
    return ROOT / "build-p1061-j10_r1" / "tools" / sub / "Release" / f"{name}.exe"


def method_line(method: str) -> str:
    if method in MODELS:
        return "\t".join(["method", method, "raisr", str(shader_dir(method)), str(model_dir(method))])
    kind = "baseline" if method in BASELINES else method
    return "\t".join(["method", method, kind, str(shader_dir(method))])


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_atomic(path: Path, text: str) -> None:
    """A failed or interrupted write leaves the previous file intact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def ramp_rgb(w: int, h: int) -> np.ndarray:
    """The Phase 10.6 timing input (MakeSyntheticRgb in tools/benchmark/main.cpp), FP32."""
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    v = np.float32(0.25) + np.float32(0.5) * (x + y) / np.float32(w + h)
    return np.stack([v, v * np.float32(0.9), v * np.float32(0.8)], axis=2).astype(np.float32)
