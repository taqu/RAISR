"""Filter solving from a stored accumulator (spec 17.5): no gradients/hashes/patches are recomputed."""
from __future__ import annotations

import dataclasses
import hashlib
import json

from ..polyphase.accumulator import PolyAccumulator
from ..polyphase.config import PolyphaseConfig, PolySolverSpec
from ..polyphase.model import PolyphaseModel, fingerprint_arrays
from ..polyphase.trainer import model_from_accumulator

# Regularisation presets used by experiments (initial candidates, NOT validated optima -- spec 17.2)
TIKHONOV_CANDIDATES = (0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def solver_spec(name: str, strength: float = 0.0, *, prior: float = 0.0, dc: bool = False, first_moment: bool = False,
                min_samples: int = 1000, max_cond: float = 0.0, min_rank_fraction: float = 0.0) -> PolySolverSpec:
    """name: reference | tikhonov | dc | prior (dc/first_moment flags combine with any)."""
    mode = name
    if name == "tikhonov" and strength <= 0:
        mode = "reference"
    return PolySolverSpec(mode=mode, regularization=strength if mode == "tikhonov" else 0.0, min_samples=min_samples,
                          dc=dc and mode != "dc", first_moment=first_moment,
                          prior_strength=prior if mode == "prior" else 0.0, max_cond=max_cond,
                          min_rank_fraction=min_rank_fraction)


def solve_model(acc: PolyAccumulator, cfg: PolyphaseConfig, spec: PolySolverSpec, fingerprint: str,
                extra: dict | None = None) -> PolyphaseModel:
    c = dataclasses.replace(cfg, solver=spec).validate()
    m = model_from_accumulator(acc, c, fingerprint)
    sc = m.metadata["solver_configuration"]
    sc.update(dc=spec.dc, first_moment=spec.first_moment, prior_strength=spec.prior_strength,
              max_cond=spec.max_cond, min_rank_fraction=spec.min_rank_fraction)
    m.metadata["accumulator_summary"] = dict(images=acc.images, accepted=acc.accepted, rejected=acc.rejected,
                                             subsampled_out=acc.subsampled_out)
    if extra:
        m.metadata.update(extra)
    m.metadata["model_fingerprint"] = fingerprint_arrays(m.weights, m.metadata)
    return m


def config_fingerprint(cfg: PolyphaseConfig) -> str:
    return hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()
