"""Build the timing job lists (original order, audited balanced order, 4K investigation), run them, log GPU telemetry.

    uv run python -m tools.phase10_6_1.bench --run <dir> --protocol legacy|audited|investigation [--seed 1061]

Each protocol writes its own directory <run>/<protocol>/ (never appended to) with plan.json, jobs.tsv,
raw_samples.jsonl, blocks.jsonl, adapter.json, telemetry.csv and the exact command lines.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import common as C

WARMUP, ITERATIONS, REPETITIONS, BATCH = 30, 200, 3, 200
INVESTIGATION_METHODS = ("j9_d1", "j3_d1", "bilinear", "fsr1_easu")
INVESTIGATION_ROUNDS = 12
# The Phase 10.6 v4 runner: one process for the conventional methods, then one per model; inside a process the
# executable iterated resolutions, then baselines in std::map order, then FSR1.
LEGACY_PROCESSES = [("baselines", ("bicubic", "bilinear", "lanczos2", "fsr1_easu", "fsr1_easu_rcas")),
                    *((m, (m,)) for m in C.MODELS)]


def block(method, label, rep, batch, empty=False):
    return {"method": method, "resolution": label, "repetition": rep, "batch_size": batch, "empty_bracket": empty,
            "warmup": WARMUP, "iterations": ITERATIONS}


def legacy_plan() -> list[list[dict]]:
    """One list of blocks per original process. RAISR/baselines: one big list; FSR1: submit and wait."""
    return [[block(m, res, r, 1 if m.startswith("fsr1") else BATCH)
             for res in C.SIZES for m in methods for r in range(REPETITIONS)] for _, methods in LEGACY_PROCESSES]


def audited_plan(seed: int) -> list[dict]:
    """Seeded base order; each repetition rotates it by a third, so every method runs early, middle and late."""
    rng = random.Random(seed)
    methods = list(C.METHODS)
    rng.shuffle(methods)
    labels = list(C.SIZES)
    rng.shuffle(labels)
    plan = []
    for rep in range(REPETITIONS):
        k = rep * len(methods) // REPETITIONS
        for res in labels[rep % len(labels):] + labels[:rep % len(labels)]:
            plan += [block(m, res, rep, BATCH) for m in methods[k:] + methods[:k]]
    return plan


def investigation_plan(seed: int) -> list[dict]:
    """>= 10 blocks each at 4K for both submission strategies, J9-D1 rotating through every position, plus controls."""
    rng = random.Random(seed)
    others = [m for m in INVESTIGATION_METHODS if m != "j9_d1"]
    plan = []
    for rnd in range(INVESTIGATION_ROUNDS):
        rng.shuffle(others)
        order = list(others)
        order.insert(rnd % len(INVESTIGATION_METHODS), "j9_d1")
        for batch in ((BATCH, 1) if rnd % 2 == 0 else (1, BATCH)):
            plan += [block(m, "4K", rnd, batch) for m in order]
    for rep in range(REPETITIONS):   # controls: empty bracket, and two further batch sizes
        for batch in (1, 16, BATCH):
            plan.append(block("j9_d1", "4K", rep, batch, empty=True))
        plan += [block(m, "4K", rep, 16) for m in INVESTIGATION_METHODS]
    return plan


def probe_plan(models) -> list[dict]:
    return [dict(block(m, "FHD", 0, 3), warmup=1, iterations=3) for m in models]


def write_jobs(path: Path, plan: list[dict], inputs: dict[str, Path], first_block: int) -> None:
    lines = [C.method_line(m) for m in sorted({b["method"] for b in plan})]
    for i, b in enumerate(plan):
        w, h = C.SIZES[b["resolution"]]
        lines.append("\t".join(map(str, ["time", first_block + i, b["method"], w, h, inputs[b["resolution"]], b["repetition"],
                                         b["batch_size"], b["warmup"], b["iterations"], int(b["empty_bracket"])])))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class Telemetry:
    """Polls nvidia-smi once a second. Unavailable telemetry is recorded as such, never invented."""
    FIELDS = "timestamp,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate"

    def __init__(self, path: Path):
        self.path, self.stop = path, threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    @classmethod
    def sample(cls) -> str | None:
        try:
            p = subprocess.run(["nvidia-smi", f"--query-gpu={cls.FIELDS}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    def _loop(self):
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            f.write("unix_ms," + self.FIELDS + "\n")
            while not self.stop.is_set():
                s = self.sample()
                f.write(f"{int(time.time() * 1000)},{s if s else 'UNAVAILABLE'}\n")
                f.flush()
                self.stop.wait(1.0)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def idle_load(samples: int = 5) -> dict:
    """GPU load while none of our work is running: the competing workload."""
    util, mem = [], []
    for _ in range(samples):
        s = Telemetry.sample()
        if s:
            v = [x.strip() for x in s.split(",")]
            util.append(float(v[1]))
            mem.append(float(v[3]))
        time.sleep(1)
    if not util:
        return {"status": "UNAVAILABLE"}
    return {"status": "OK", "gpu_util_percent": float(np.median(util)), "memory_used_mib": float(np.median(mem)),
            "contended": bool(np.median(util) > 10)}


def run_protocol(run_dir: Path, protocol: str, seed: int, adapter_index: int | None = None, models=tuple(C.METHODS)) -> Path:
    out = run_dir / protocol
    if out.exists():
        raise SystemExit(f"{out} already exists; use a fresh run directory")
    (out / "inputs").mkdir(parents=True)
    inputs = {}
    for label, (w, h) in C.SIZES.items():
        inputs[label] = out / "inputs" / f"{label}.npy"
        np.save(inputs[label], C.ramp_rgb(w, h))
    if protocol == "legacy":
        processes = list(zip([n for n, _ in LEGACY_PROCESSES], legacy_plan()))
        extra = ["--debug-layer"]     # the Phase 10.6 executable enabled the debug layer unconditionally
    else:
        plan = {"audited": lambda: audited_plan(seed), "investigation": lambda: investigation_plan(seed),
                "probe": lambda: probe_plan(models)}[protocol]()
        processes = [("all", plan)]
        extra = []
    if adapter_index is not None:
        extra += ["--adapter-index", str(adapter_index)]

    before = idle_load()
    commands, block_id = [], 0
    with Telemetry(out / "telemetry.csv"):
        for name, plan in processes:
            sub = out / name if len(processes) > 1 else out
            sub.mkdir(exist_ok=True)
            write_jobs(sub / "jobs.tsv", plan, inputs, block_id)
            block_id += len(plan)
            cmd = [str(C.exe("RaisrBenchmark")), "--jobs", str(sub / "jobs.tsv"), "--out", str(sub), *extra]
            p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
            (sub / "stdout.log").write_text(p.stdout, encoding="utf-8")
            (sub / "stderr.log").write_text(p.stderr, encoding="utf-8")
            commands.append({"argv": cmd, "exit": p.returncode})
            if p.returncode:
                C.write_json(out / "FAILED.json", {"commands": commands, "stderr": p.stderr})
                raise SystemExit(f"benchmark failed ({p.returncode}): {p.stderr}")
    after = idle_load()
    C.write_json(out / "plan.json", {
        "protocol": protocol, "seed": seed if protocol != "legacy" else None, "warmup": WARMUP, "iterations": ITERATIONS,
        "debug_layer": protocol == "legacy", "competing_load": {"before": before, "after": after}, "commands": commands,
        "input_sha256": {k: C.sha256(v) for k, v in inputs.items()},
        "blocks": [b for _, plan in processes for b in plan]})
    print(f"{protocol}: {block_id} blocks; idle GPU load before/after: {before} / {after}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--protocol", required=True, choices=["probe", "legacy", "audited", "investigation"])
    ap.add_argument("--models", nargs="*", help="probe only: subset of methods")
    ap.add_argument("--seed", type=int, default=1061)
    ap.add_argument("--adapter-index", type=int)
    a = ap.parse_args(argv)
    run_protocol(a.run.resolve(), a.protocol, a.seed, a.adapter_index, tuple(a.models or C.METHODS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
