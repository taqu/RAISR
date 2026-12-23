"""Importer / aggregation regression tests on a small synthetic dataset (no GPU)."""
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.phase10_6_1 import analyze as A
from tools.phase10_6_1 import bench, common as C
from tools.phase10_6_1.compare import compare


def synthetic(plan=None, freq=31_250_000):
    """A full audited plan with tiny blocks: deterministic integer ticks."""
    plan = plan or [dict(b, iterations=4) for b in bench.audited_plan(1061)]
    samples = []
    for i, b in enumerate(plan):
        w, h = C.SIZES[b["resolution"]]
        for it in range(b["iterations"]):
            start = 10_000 + 1000 * (i * 10 + it)
            samples.append({"block": i, "method": b["method"], "lr_w": w, "lr_h": h, "repetition": b["repetition"],
                            "iteration": it, "batch_size": b["batch_size"], "warmup": b["warmup"],
                            "empty_bracket": b["empty_bracket"], "start_tick": start,
                            "end_tick": start + 3125 * (1 + it), "frequency_hz": freq})
    return plan, samples


def rows_for(tmp_path, plan, samples):
    table = A.cells(A.group_blocks(samples, plan))
    meta = {"protocol": "audited", "warmup": 30, "iterations": 4, "seed": 1061, "debug_layer": False}
    return A.build_rows(tmp_path, meta, table, {"name": "synthetic"})


def test_27_unique_keys_and_median_of_medians(tmp_path):
    rows = rows_for(tmp_path, *synthetic())
    assert len(rows) == 27
    assert {(r["method"], r["resolution_label"]) for r in rows} == {(m, s) for m in C.METHODS for s in C.SIZES}
    # 3125 ticks at 31.25 MHz = 0.1 ms; iterations are 0.1..0.4 ms -> median 0.25
    assert all(math.isclose(r["gpu_time_ms_median"], 0.25) for r in rows)
    assert all(r["resolution"] == r["resolution_label"] for r in rows)
    j3 = next(r for r in rows if r["method"] == "j3_d1")
    assert (j3["native_method"], j3["label"]) == ("raisr", "j3_d1")


def test_percentile_rule_is_linear():
    assert A.stats([1, 2, 3, 4])["p95"] == pytest.approx(3.85)


def test_skipped_validation_is_not_evidence(tmp_path):
    rows = rows_for(tmp_path, *synthetic())
    assert all(r["validated"] is False and r["numerical_validation"]["status"] == "NOT_RUN" for r in rows)


@pytest.mark.parametrize("mutate, message", [
    (lambda s: s.pop(), "iterations"),                                            # missing row
    (lambda s: s.append(dict(s[0])), "iterations"),                               # duplicate / appended rerun
    (lambda s: s[0].update(start_tick=0, end_tick=0), "zero"),
    (lambda s: s[0].update(end_tick=s[0]["start_tick"]), "zero"),
    (lambda s: s[0].update(end_tick=s[0]["start_tick"] - 1), "reversed"),
    (lambda s: s[0].update(frequency_hz=0), "frequency"),
    (lambda s: s[0].update(end_tick=1.5e6), "integers"),
    (lambda s: s[0].pop("end_tick"), "missing field"),
    (lambda s: s[0].update(warmup=0), "does not match the plan"),                  # incorrect warmup
    (lambda s: s[0].update(method="j3_dx"), "does not match the plan"),            # invalid label
])
def test_bad_samples_are_rejected(mutate, message):
    plan, samples = synthetic()
    mutate(samples)
    with pytest.raises(A.TimingError, match=message):
        A.group_blocks(samples, plan)


def test_missing_and_empty_input(tmp_path):
    plan, _ = synthetic()
    with pytest.raises(A.TimingError):
        A.group_blocks([], plan)
    (tmp_path / "plan.json").write_text(json.dumps({"blocks": plan}))
    with pytest.raises(A.TimingError, match="no raw samples"):
        A.load_protocol(tmp_path)


@pytest.mark.parametrize("text", ['{"block": 0', '{"block": NaN}', '{"block": Infinity}'])
def test_malformed_or_nonfinite_json(tmp_path, text):
    p = tmp_path / "raw_samples.jsonl"
    p.write_text(text + "\n")
    with pytest.raises(A.TimingError):
        A.read_jsonl(p)


def test_incomplete_matrix_is_not_published(tmp_path):
    plan, samples = synthetic()
    keep = [i for i, b in enumerate(plan) if b["method"] != "j9_d1"]
    sub_plan = [plan[i] for i in keep]
    sub = [dict(s, block=keep.index(s["block"])) for s in samples if s["block"] in keep]
    with pytest.raises(A.TimingError, match="j9_d1"):
        rows_for(tmp_path, sub_plan, sub)


def test_failed_import_keeps_previous_output(tmp_path):
    source, output = tmp_path / "bad.json", tmp_path / "out.json"
    output.write_text("previous")
    for bad in ("[]", "{}", "not json"):
        source.write_text(bad)
        assert A.main(["--import-legacy", str(source), "--output", str(output)]) == 1
        assert output.read_text() == "previous"


def test_legacy_import_of_phase10_6(tmp_path):
    source = C.ROOT / "artifacts" / "phase10_6" / "gpu" / "raw_timings.json"
    if not source.is_file():
        pytest.skip("Phase 10.6 data not available")
    assert A.import_legacy_file(source, tmp_path / "imported.json") == 27
    rows = json.loads((tmp_path / "imported.json").read_text())
    assert all(r["raw_samples"] == "UNAVAILABLE" and r["validated"] is False for r in rows)
    bil = next(r for r in rows if r["method"] == "bilinear" and r["resolution_label"] == "4K")
    assert bil["gpu_time_ms_median"] == pytest.approx(0.288768)


def test_plan_balance_and_seed():
    a = bench.audited_plan(7)
    assert a == bench.audited_plan(7) and a != bench.audited_plan(8)
    assert len(a) == 81
    for res in C.SIZES:
        thirds = {m: set() for m in C.METHODS}
        for rep in range(3):
            order = [b["method"] for b in a if b["resolution"] == res and b["repetition"] == rep]
            for i, m in enumerate(order):
                thirds[m].add(i // 3)
        assert all(v == {0, 1, 2} for v in thirds.values())     # early, middle and late
    inv = [b for b in bench.investigation_plan(7) if not b["empty_bracket"] and b["batch_size"] in (1, 200)]
    for m in bench.INVESTIGATION_METHODS:
        for batch in (1, 200):
            assert sum(b["method"] == m and b["batch_size"] == batch for b in inv) >= 10


def test_compare_flags_nan_and_tolerance():
    ref = np.zeros((10, 10, 3))
    assert compare(ref, ref, 1e-5, 1e-4)["status"] == "PASS"
    bad = ref.copy()
    bad[5, 6, 1] = np.nan
    assert compare(bad, ref, 1e-5, 1e-4)["status"] == "FAIL"
    bad[5, 6, 1] = 2e-5
    r = compare(bad, ref, 1e-5, 1e-4)
    assert r["status"] == "FAIL" and r["full"]["failing_pixels"] == 1 and (r["worst"]["x"], r["worst"]["y"]) == (6, 5)


@pytest.mark.parametrize("model, shader", [("j3_r1", "j3_d1"), ("j9_d1", "j3_d1")])
def test_exe_rejects_mismatched_shader_model_pair(tmp_path, model, shader):
    if not C.exe("RaisrBenchmark").is_file():
        pytest.skip("RaisrBenchmark is not built")
    jobs = tmp_path / "jobs.tsv"
    jobs.write_text("\t".join(["method", model, "raisr", str(C.shader_dir(shader)), str(C.model_dir(model))]) + "\n")
    p = subprocess.run([str(C.exe("RaisrBenchmark")), "--jobs", str(jobs), "--out", str(tmp_path / "o")], capture_output=True)
    if p.returncode == 10:
        pytest.skip("no GPU")
    assert p.returncode == 1


def test_exe_refuses_to_append(tmp_path):
    if not C.exe("RaisrBenchmark").is_file():
        pytest.skip("RaisrBenchmark is not built")
    out = tmp_path / "legacy.json"
    out.write_text("[]")
    p = subprocess.run([str(C.exe("RaisrBenchmark")), "--shader-dir", str(C.shader_dir("bilinear")), "--methods", "bilinear",
                        "--output", str(out)], capture_output=True)
    if p.returncode == 10:
        pytest.skip("no GPU")
    assert p.returncode == 1 and out.read_text() == "[]"


@pytest.mark.parametrize("args", [["--methods", "nope"], ["--methods", "raisr", "--model-dir", "does-not-exist"]])
def test_exe_load_failures_are_nonzero(tmp_path, args):
    if not C.exe("RaisrBenchmark").is_file():
        pytest.skip("RaisrBenchmark is not built")
    p = subprocess.run([str(C.exe("RaisrBenchmark")), "--shader-dir", str(C.shader_dir("bilinear")),
                        "--output", str(tmp_path / "x.json"), *args], capture_output=True)
    if p.returncode == 10:
        pytest.skip("no GPU")
    assert p.returncode == 1 and not (tmp_path / "x.json").exists()
