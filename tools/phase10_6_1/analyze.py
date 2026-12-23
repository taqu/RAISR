"""Regenerate every timing table from raw evidence (no GPU needed).

    uv run python -m tools.phase10_6_1.analyze --run <dir>
    uv run python -m tools.phase10_6_1.analyze --import-legacy raw_timings.json --output imported.json

Percentiles use linear interpolation between closest ranks (numpy default, the same rule as the C++ code).
ms = 1000 * (end_tick - start_tick) / frequency_hz, computed here from the integer ticks.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import common as C

SPREAD_LIMIT, TAIL_LIMIT = 0.10, 1.5     # diagnostic triggers, not acceptance limits
STATS = ("min", "median", "mean", "p95", "p99", "max")


class TimingError(ValueError):
    pass


def stats(ms) -> dict:
    a = np.asarray(ms, np.float64)
    if a.size == 0 or not np.isfinite(a).all():
        raise TimingError("empty or non-finite sample set")
    return {"min": float(a.min()), "median": float(np.percentile(a, 50)), "mean": float(a.mean()),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(TimingError(f"non-finite {c}"))))
            except json.JSONDecodeError as exc:
                raise TimingError(f"{path}:{i}: malformed JSON: {exc}") from exc
    return rows


def sample_ms(s: dict) -> float:
    try:
        start, end, freq = s["start_tick"], s["end_tick"], s["frequency_hz"]
        empty = s["empty_bracket"]
    except KeyError as exc:
        raise TimingError(f"missing field {exc}") from exc
    if not all(type(v) is int for v in (start, end, freq)):
        raise TimingError("ticks and frequency must be integers")
    if freq <= 0 or start < 0:
        raise TimingError("invalid timestamp frequency or tick")
    if end < start:
        raise TimingError("reversed timestamps")
    if not empty and (start == 0 or end == start):
        raise TimingError("zero duration or zero timestamp for a real operation")
    return 1000.0 * (end - start) / freq


def group_blocks(samples: list[dict], plan: list[dict]) -> list[dict]:
    """Check the samples against the plan block by block; returns plan blocks with their millisecond arrays."""
    by_block: dict[int, list[dict]] = defaultdict(list)
    for s in samples:
        by_block[s.get("block", -1)].append(s)
    if set(by_block) != set(range(len(plan))):
        raise TimingError(f"block ids differ from the plan: missing {sorted(set(range(len(plan))) - set(by_block))[:5]}, "
                          f"unexpected {sorted(set(by_block) - set(range(len(plan))))[:5]}")
    out = []
    for i, b in enumerate(plan):
        rows = by_block[i]
        w, h = C.SIZES[b["resolution"]]
        if sorted(r.get("iteration") for r in rows) != list(range(b["iterations"])):
            raise TimingError(f"block {i}: missing or duplicate iterations (appended rerun?)")
        for r in rows:
            want = (b["method"], w, h, b["repetition"], b["batch_size"], b["warmup"], b["empty_bracket"])
            got = tuple(r.get(k) for k in ("method", "lr_w", "lr_h", "repetition", "batch_size", "warmup", "empty_bracket"))
            if got != want:
                raise TimingError(f"block {i}: sample does not match the plan {got} != {want}")
        rows.sort(key=lambda r: r["iteration"])
        out.append(dict(b, block=i, ms=[sample_ms(r) for r in rows], frequency_hz=rows[0]["frequency_hz"]))
    return out


def load_protocol(directory: Path) -> tuple[dict, list[dict]]:
    plan = json.loads((directory / "plan.json").read_text(encoding="utf-8"))
    files = sorted(directory.glob("raw_samples.jsonl")) + sorted(directory.glob("*/raw_samples.jsonl"))
    samples = [s for f in files for s in read_jsonl(f)]
    if not samples:
        raise TimingError(f"no raw samples under {directory}")
    return plan, group_blocks(samples, plan["blocks"])


def cells(blocks: list[dict]) -> dict:
    groups = defaultdict(list)
    for b in blocks:
        groups[b["method"], b["resolution"], b["batch_size"], b["empty_bracket"]].append(b)
    out = {}
    for key, bs in groups.items():
        bs.sort(key=lambda b: b["repetition"])
        reps = [stats(b["ms"]) for b in bs]
        med = statistics.median(r["median"] for r in reps)
        pooled = stats([v for b in bs for v in b["ms"]])
        meds = [r["median"] for r in reps]
        spread = (max(meds) - min(meds)) / med if med > 0 else 0.0
        tail = max(r["p95"] / r["median"] for r in reps if r["median"] > 0) if med > 0 else 0.0
        flags = []
        if med > 0 and any(abs(v - med) > SPREAD_LIMIT * med for v in meds):
            flags.append("REPETITION_MEDIAN_BEYOND_10_PERCENT")
        if tail > TAIL_LIMIT:
            flags.append("P95_OVER_MEDIAN_ABOVE_1.5")
        out[key] = {"repetitions": reps, "median_of_repetition_medians": med,
                    "median_of_repetition_p95": statistics.median(r["p95"] for r in reps), "pooled": pooled,
                    "repetition_median_spread_relative": spread, "max_repetition_p95_over_median": tail, "flags": flags,
                    "frequency_hz": bs[0]["frequency_hz"]}
    return out


def numerical_status(run_dir: Path) -> dict[str, dict]:
    """Per method: PASS / FAIL / NOT_RUN. A missing or skipped validation is never a pass."""
    out = {m: {"status": "NOT_RUN"} for m in C.METHODS}
    path = run_dir / "numerical_validation.json"
    if not path.is_file():
        return out
    doc = json.loads(path.read_text(encoding="utf-8"))
    for m in C.METHODS:
        group = "raisr" if m in C.MODELS else "baseline" if m in C.BASELINES else "fsr1_wrapper"
        rows = [r for r in doc["results"] if r["group"] == group and r["method"] == m]
        if not rows:
            continue
        bad = [r for r in rows if r["rgb"]["status"] != "PASS" or r.get("alpha", "PASS") != "PASS"]
        out[m] = {"status": "FAIL" if bad else "PASS", "cases": len(rows), "failed_cases": len(bad)}
        if bad and group == "raisr" and all(r["convolution_replay_with_gpu_hashes"]["status"] == "PASS"
                                            and r["classification"]["mismatch_causes"]["unexplained"] == 0 for r in bad):
            out[m]["detail"] = "all failures are explained classification differences; convolution passes on identical hashes"
    return out


def build_rows(run_dir: Path, plan: dict, table: dict, adapter: dict) -> list[dict]:
    status = numerical_status(run_dir)
    contended = any(plan.get("competing_load", {}).get(k, {}).get("contended", False) for k in ("before", "after"))
    rows = []
    for res, (w, h) in C.SIZES.items():
        for m in C.METHODS:
            found = [v for k, v in table.items() if k[0] == m and k[1] == res and not k[3]]
            if len(found) != 1:
                raise TimingError(f"expected exactly one primary cell for {m} {res}, got {len(found)}")
            c = found[0]
            if len(c["repetitions"]) != 3:
                raise TimingError(f"{m} {res}: expected 3 repetitions, got {len(c['repetitions'])}")
            timing = ["VALID_TICKS"] + (["COMPETING_GPU_LOAD"] if contended else []) + c["flags"]
            rows.append({
                "schema_version": C.SCHEMA_VERSION, "method": m, "native_method": "raisr" if m in C.MODELS else m,
                "label": m if m in C.MODELS else "", "resolution_label": res, "resolution": res,
                "lr_w": w, "lr_h": h, "hr_w": 2 * w, "hr_h": 2 * h,
                "gpu_time_ms_median": c["median_of_repetition_medians"], "aggregation": "median_of_repetition_medians",
                "median_of_repetition_p95_ms": c["median_of_repetition_p95"], "pooled_ms": c["pooled"],
                "protocol": {"name": plan["protocol"], "warmup": plan["warmup"], "iterations": plan["iterations"],
                             "seed": plan["seed"], "debug_layer": plan["debug_layer"]},
                "repetitions": [{"gpu_ms": r} for r in c["repetitions"]],
                "adapter": adapter, "validated": status[m]["status"] == "PASS",
                "numerical_validation": status[m], "smoke_check": "see numerical_validation",
                "timing_validity": timing})
    return rows


def import_legacy(rows: list) -> list[dict]:
    """Phase 10.6 summary-only rows -> schema rows. Samples do not exist and are not invented."""
    from tools.convert_phase10_6_timings import convert
    out = []
    for row in convert(rows).values():
        out.append(dict(row, schema_version=C.SCHEMA_VERSION, legacy=True, raw_samples="UNAVAILABLE",
                        validated=False, smoke_check="PASS", numerical_validation={"status": "NOT_RUN"},
                        timing_validity=["SUMMARY_ONLY"]))
    return out


def import_legacy_file(source: Path, output: Path) -> int:
    if output.resolve() == source.resolve():
        raise TimingError("output must differ from the source")
    rows = import_legacy(json.loads(source.read_text(encoding="utf-8-sig")))   # raises before anything is written
    C.write_json(output, rows)
    return len(rows)


# ---------------------------------------------------------------------------- reporting

SLOW_OFFSET_MS = 0.3     # descriptive split between the two observed modes; no sample is removed


def modes(blocks: list[dict]) -> str:
    """Share and size of the slow mode per resolution/batch, and every method's 10th percentile (the fast mode)."""
    groups = defaultdict(list)
    for b in blocks:
        if not b["empty_bracket"]:
            groups[b["method"], b["resolution"], b["batch_size"]] += b["ms"]
    summary = defaultdict(lambda: [0, 0, []])
    for (_, res, batch), v in groups.items():
        a = np.asarray(v)
        p10 = np.percentile(a, 10)
        slow = a[a > p10 + SLOW_OFFSET_MS]
        cell = summary[res, batch]
        cell[0] += a.size
        cell[1] += slow.size
        cell[2] += list(slow - p10)
    out = md_table(["res", "batch", "samples", "slow share", "median slow offset ms"],
                   [[r, b, n, k / n, float(np.median(o)) if o else 0.0] for (r, b), (n, k, o) in sorted(summary.items())])
    fast = [[m, res, batch, float(np.percentile(v, 10))] for (m, res, batch), v in sorted(groups.items()) if res == "4K"]
    return out + "\n4K fast mode (10th percentile, ms):\n\n" + md_table(["method", "res", "batch", "p10 ms"], fast)


def paired_rounds(blocks: list[dict]) -> str:
    med = {(b["batch_size"], b["repetition"], b["method"]): float(np.median(b["ms"]))
           for b in blocks if b["batch_size"] in (1, 200) and not b["empty_bracket"]}
    rows = []
    for batch in (1, 200):
        for m in ("j9_d1", "j3_d1", "fsr1_easu"):
            d = [v - med[batch, r, "bilinear"] for (bt, r, mm), v in med.items() if bt == batch and mm == m]
            rows.append([m, batch, len(d), statistics.median(d), min(d), max(d)])
    return md_table(["method (4K)", "batch", "rounds", "median diff vs bilinear ms", "min", "max"], rows)


def telemetry(path: Path) -> str:
    if not path.is_file():
        return "Telemetry: UNAVAILABLE.\n"
    head, *lines = path.read_text(encoding="utf-8").splitlines()
    names = head.split(",")
    rows = [l.split(",") for l in lines]
    good = [r for r in rows if len(r) == len(names)]
    out = []
    for field in ("utilization.gpu", "memory.used", "clocks.sm", "temperature.gpu", "power.draw"):
        v = [float(r[names.index(field)]) for r in good]
        if v:
            out.append([field, min(v), statistics.median(v), max(v)])
    return (f"Telemetry: {len(good)} one-second samples, {len(rows) - len(good)} unavailable; see `{path.parent.name}/telemetry.csv`.\n\n"
            + md_table(["nvidia-smi field", "min", "median", "max"], out))


def md_table(header: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
                     + ["| " + " | ".join(map(fmt, r)) + " |" for r in rows]) + "\n"


def plots(out: Path, name: str, blocks: list[dict], resolution: str = "4K") -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in C.METHODS if any(b["method"] == m and b["resolution"] == resolution and not b["empty_bracket"] for b in blocks)]
    fig, axes = plt.subplots(len(methods), 1, figsize=(10, 1.8 * len(methods)), sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], methods):
        series = defaultdict(list)
        for b in sorted(blocks, key=lambda b: b["block"]):
            if b["method"] == m and b["resolution"] == resolution and not b["empty_bracket"] and b["batch_size"] in (1, 200):
                series[b["batch_size"]] += b["ms"]
        for batch, v in sorted(series.items()):
            ax.plot(v, lw=0.6, label=f"batch {batch}")
        ax.set_ylabel("ms")
        ax.set_title(m, fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
    axes[-1, 0].set_xlabel("sample (execution order, blocks concatenated)")
    fig.suptitle(f"{name}: {resolution}, every sample")
    fig.tight_layout()
    file = out / f"{name}_{resolution}.png"
    fig.savefig(file, dpi=110)
    plt.close(fig)
    return file.name


def analyze(run_dir: Path) -> dict:
    (run_dir / "plots").mkdir(exist_ok=True)
    legacy_old = C.ROOT / "artifacts" / "phase10_6" / "gpu" / "raw_timings.json"
    old = {}
    if legacy_old.is_file():
        old = {(r["method"], r["resolution_label"]): r for r in import_legacy(json.loads(legacy_old.read_text(encoding="utf-8-sig")))}
        C.write_json(run_dir / "phase10_6_imported.json", list(old.values()))
    result, raw_lines, sections = {}, [], []
    for protocol in ("legacy", "audited", "investigation"):
        d = run_dir / protocol
        if not (d / "plan.json").is_file():
            continue
        plan, blocks = load_protocol(d)
        table = cells(blocks)
        adapter_file = next(iter(sorted(d.glob("**/adapter.json"))))
        adapter = json.loads(adapter_file.read_text(encoding="utf-8"))["adapter"]
        for f in sorted(d.glob("raw_samples.jsonl")) + sorted(d.glob("*/raw_samples.jsonl")):
            raw_lines += [json.dumps({"protocol": protocol, **s}) for s in read_jsonl(f)]
        plot = plots(run_dir / "plots", protocol, blocks)
        C.write_json(d / "cells.json", [dict(method=k[0], resolution=k[1], batch_size=k[2], empty_bracket=k[3], **v)
                                        for k, v in sorted(table.items())])
        text = [f"\n## Protocol `{protocol}`\n",
                f"Seed {plan['seed']}, debug layer {'ON' if plan['debug_layer'] else 'off'}, "
                f"competing load before `{plan['competing_load']['before']}`, after `{plan['competing_load']['after']}`.\n",
                f"![time series](plots/{plot})\n",
                telemetry(d / "telemetry.csv"), "\nSlow mode (all samples kept):\n\n" + modes(blocks)]
        if protocol != "investigation":
            rows = build_rows(run_dir, plan, table, adapter)
            C.write_json(d / "validated_timings.json", rows)
            if protocol == "audited":
                C.write_json(run_dir / "validated_timings.json", rows)
            trows = []
            for r in rows:
                o = old.get((r["method"], r["resolution_label"]))
                c = table[next(k for k in table if k[0] == r["method"] and k[1] == r["resolution_label"])]
                before = o["gpu_time_ms_median"] if o else float("nan")
                trows.append([r["method"], r["resolution_label"], before, r["gpu_time_ms_median"],
                              r["gpu_time_ms_median"] - before, r["median_of_repetition_p95_ms"], r["pooled_ms"]["p95"],
                              r["pooled_ms"]["p99"], r["pooled_ms"]["max"], c["max_repetition_p95_over_median"],
                              c["repetition_median_spread_relative"], ", ".join(c["flags"]) or "-"])
            text.append(md_table(["method", "res", "10.6 median", "median of rep medians", "diff ms", "median of rep P95",
                                  "pooled P95", "pooled P99", "pooled max", "max rep P95/median", "rep median spread",
                                  "flags"], trows))
            text.append("\nPer repetition (ms):\n\n" + md_table(
                ["method", "res", "rep", *STATS],
                [[r["method"], r["resolution_label"], i, *(rep["gpu_ms"][s] for s in STATS)]
                 for r in rows for i, rep in enumerate(r["repetitions"])]))
            paired = []
            by = {(r["method"], r["resolution_label"]): r for r in rows}
            for res in C.SIZES:
                for m in C.METHODS:
                    if m != "bilinear":
                        d_reps = [a["gpu_ms"]["median"] - b["gpu_ms"]["median"]
                                  for a, b in zip(by[m, res]["repetitions"], by["bilinear", res]["repetitions"])]
                        paired.append([m, res, statistics.median(d_reps), min(d_reps), max(d_reps)])
            text.append("\nPaired by repetition, method minus bilinear (ms):\n\n"
                        + md_table(["method", "res", "median diff", "min diff", "max diff"], paired))
            result[protocol] = rows
        else:
            irows = [[k[0], k[2], "yes" if k[3] else "", len(v["repetitions"]), v["median_of_repetition_medians"],
                      min(r["median"] for r in v["repetitions"]), max(r["median"] for r in v["repetitions"]),
                      v["pooled"]["p95"], v["pooled"]["p99"], v["pooled"]["max"], ", ".join(v["flags"]) or "-"]
                     for k, v in sorted(table.items())]
            text.append(md_table(["method (4K)", "batch", "empty", "blocks", "median", "lowest block median",
                                  "highest block median", "pooled P95", "pooled P99", "pooled max", "flags"], irows))
            pos = []
            rounds = defaultdict(list)
            for b in blocks:
                if b["batch_size"] in (1, 200) and not b["empty_bracket"]:
                    rounds[b["batch_size"], b["repetition"]].append(b)
            for (batch, rnd), bs in sorted(rounds.items()):
                for p, b in enumerate(sorted(bs, key=lambda b: b["block"])):
                    if b["method"] == "j9_d1":
                        pos.append([batch, rnd, p, float(np.median(b["ms"])), float(np.percentile(b["ms"], 95))])
            text.append("\nJ9-D1 by position within its round (0 = first of four):\n\n"
                        + md_table(["batch", "round", "position", "median ms", "P95 ms"], pos))
            text.append("\nPaired by round (block medians):\n\n" + paired_rounds(blocks))
            result[protocol] = {f"{k[0]}|{k[2]}|{'empty' if k[3] else 'op'}": v for k, v in table.items()}
        sections.append("\n".join(text))
    if raw_lines:
        C.write_atomic(run_dir / "raw_samples.jsonl", "\n".join(raw_lines) + "\n")
    notes = run_dir / "timing_notes.md"
    head = ("# Timing audit\n\n"
            + (notes.read_text(encoding="utf-8") if notes.is_file() else "")
            + "\nGenerated by `tools/phase10_6_1/analyze.py` from `raw_samples.jsonl` (integer ticks).\n")
    C.write_atomic(run_dir / "timing_audit.md", head + "".join(sections))
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--import-legacy", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.import_legacy:
            if not a.output:
                ap.error("--output is required with --import-legacy")
            print(f"{import_legacy_file(a.import_legacy, a.output)} rows -> {a.output}")
        elif a.run:
            analyze(a.run.resolve())
            print(f"tables regenerated under {a.run}")
        else:
            ap.error("--run or --import-legacy is required")
    except (TimingError, OSError, ValueError, KeyError) as exc:
        print(f"analyze: ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
