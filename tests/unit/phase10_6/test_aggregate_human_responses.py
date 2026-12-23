"""Regression tests for phase10_6_aggregate_human_responses.py.

Uses the actual viewer output schema: method_a/method_b/winner/pair_id.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "phase10_6_aggregate_human_responses",
    ROOT / "tools" / "phase10_6_aggregate_human_responses.py",
)
agg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(agg)


# ---------------------------------------------------------------------------
# Minimal manifest that covers the pairings used by the fixture data
# ---------------------------------------------------------------------------
MANIFEST = {
    "phase": "10.6.5",
    "pairings": [
        {"a": "j10_r1",   "b": "g1_j9_d1",       "fsr1_provisional": False},
        {"a": "j10_r1",   "b": "bicubic",          "fsr1_provisional": False},
        {"a": "g1_j9_d1", "b": "bicubic",          "fsr1_provisional": False},
        {"a": "g1_j9_d1", "b": "g1_j3_d1",        "fsr1_provisional": False},
        {"a": "j10_r1",   "b": "fsr1_easu_rcas",  "fsr1_provisional": True},
        {"a": "g1_j9_d1", "b": "fsr1_easu_rcas",  "fsr1_provisional": True},
    ],
    "trials": [
        {
            "task_id": "T0001",
            "image_id": "img_aaa",
            "pairing": "j10_r1_vs_g1_j9_d1",
            "left_method": "j10_r1",
            "right_method": "g1_j9_d1",
            "type": "primary",
        },
        {
            "task_id": "T0002",
            "image_id": "img_bbb",
            "pairing": "j10_r1_vs_g1_j9_d1",
            "left_method": "g1_j9_d1",
            "right_method": "j10_r1",
            "type": "consistency_control",
        },
        {
            "task_id": "T0003",
            "image_id": "img_ccc",
            "pairing": "j10_r1_vs_bicubic",
            "left_method": "j10_r1",
            "right_method": "j10_r1",
            "type": "identical_control",
        },
    ],
}

# A JSONL record as the actual viewer emits it
def _record(pair_id, image_id, method_a, method_b, winner, session="session_20261220_000000"):
    return {
        "pair_id": pair_id,
        "image_id": image_id,
        "method_a": method_a,
        "method_b": method_b,
        "protocol": "H1",
        "winner": winner,
        "confidence": "prefer",
        "artifact_notes": "",
        "elapsed_seconds": 10.0,
        "observer_id": "owner",
        "session_id": session,
        "timestamp": "2026-12-19T16:10:00Z",
    }


def _write_manifest(tmp_path: Path) -> Path:
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(MANIFEST), encoding="utf-8")
    return p


def _write_jsonl(tmp_path: Path, records: list, name="session_001.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return p


def _run(tmp_path, records, manifest=None, resp_subdir=None):
    resp_dir = tmp_path / (resp_subdir or "responses")
    resp_dir.mkdir(exist_ok=True)
    mf = _write_manifest(tmp_path) if manifest is None else manifest
    if records is not None:
        _write_jsonl(resp_dir, records)
    out_dir = tmp_path / "out"
    rc = agg.main.__wrapped__ if hasattr(agg.main, "__wrapped__") else agg.main
    # Invoke via sys.argv patching
    import sys as _sys
    old = _sys.argv[:]
    _sys.argv = [
        "agg",
        "--responses", str(resp_dir),
        "--manifest",  str(mf),
        "--output",    str(out_dir),
    ]
    try:
        code = agg.main()
    finally:
        _sys.argv = old
    return code, out_dir


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFileDiscovery:
    def test_discovers_jsonl_files(self, tmp_path):
        records = [_record("aaa", "img_aaa", "j10_r1", "g1_j9_d1", "A")]
        code, out = _run(tmp_path, records)
        assert code == 0
        assert (out / "preference_summary.json").exists()

    def test_missing_directory_returns_error(self, tmp_path):
        mf = _write_manifest(tmp_path)
        import sys as _sys
        old = _sys.argv[:]
        _sys.argv = [
            "agg",
            "--responses", str(tmp_path / "nonexistent"),
            "--manifest",  str(mf),
            "--output",    str(tmp_path / "out"),
        ]
        try:
            code = agg.main()
        finally:
            _sys.argv = old
        assert code == 1

    def test_empty_directory_returns_error(self, tmp_path):
        resp_dir = tmp_path / "responses"
        resp_dir.mkdir()
        code, _ = _run(tmp_path, None)
        assert code == 1

    def test_non_session_jsonl_files_ignored(self, tmp_path):
        """Files not matching session_*.jsonl should not be picked up."""
        resp_dir = tmp_path / "responses"
        resp_dir.mkdir()
        # Write a file with wrong prefix
        (resp_dir / "other_data.jsonl").write_text(
            json.dumps(_record("x", "img_aaa", "j10_r1", "g1_j9_d1", "A")),
            encoding="utf-8",
        )
        mf = _write_manifest(tmp_path)
        import sys as _sys
        old = _sys.argv[:]
        _sys.argv = ["agg", "--responses", str(resp_dir),
                     "--manifest", str(mf), "--output", str(tmp_path / "out")]
        try:
            code = agg.main()
        finally:
            _sys.argv = old
        assert code == 1  # no matching session_* files


class TestJsonlParsing:
    def test_parses_line_by_line(self, tmp_path):
        records = [
            _record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "A"),
            _record("r2", "img_aaa", "j10_r1", "bicubic",   "A"),
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        assert summary["n_responses"] == 2

    def test_malformed_line_reported_not_fatal(self, tmp_path, capsys):
        resp_dir = tmp_path / "responses"
        resp_dir.mkdir()
        mf = _write_manifest(tmp_path)
        p = resp_dir / "session_001.jsonl"
        p.write_text(
            json.dumps(_record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "A")) + "\n"
            "NOT_JSON\n"
            + json.dumps(_record("r2", "img_aaa", "j10_r1", "bicubic", "A")) + "\n",
            encoding="utf-8",
        )
        import sys as _sys
        old = _sys.argv[:]
        _sys.argv = ["agg", "--responses", str(resp_dir),
                     "--manifest", str(mf), "--output", str(tmp_path / "out")]
        try:
            code = agg.main()
        finally:
            _sys.argv = old
        assert code == 0
        captured = capsys.readouterr()
        assert "malformed" in captured.err.lower()


class TestSchemaMapping:
    def test_winner_A_maps_to_method_a(self, tmp_path):
        # method_a=j10_r1 wins → wins_a for j10_r1_vs_g1_j9_d1
        records = [_record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "A")]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        assert s["wins_a"] == 1
        assert s["wins_b"] == 0

    def test_winner_B_maps_to_method_b(self, tmp_path):
        records = [_record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "B")]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        assert s["wins_b"] == 1
        assert s["wins_a"] == 0

    def test_winner_equal_is_tie(self, tmp_path):
        records = [_record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "equal")]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        assert s["ties"] == 1

    def test_reversed_presentation_maps_to_canonical_pairing(self, tmp_path):
        # Viewer shows method_a=g1_j9_d1, method_b=j10_r1 → canonical pairing j10_r1_vs_g1_j9_d1
        # winner=A means g1_j9_d1 wins → wins_b in canonical pairing
        records = [_record("r1", "img_aaa", "g1_j9_d1", "j10_r1", "A")]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        assert s["wins_b"] == 1
        assert s["wins_a"] == 0

    def test_unable_excluded_from_counts(self, tmp_path):
        records = [
            _record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "A"),
            _record("r2", "img_aaa", "j10_r1", "g1_j9_d1", "unable"),
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        assert summary["n_unable"] == 1
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        assert s["total"] == 1


class TestControlFiltering:
    def test_identical_method_skipped(self, tmp_path):
        records = [
            _record("r1", "img_ccc", "j10_r1", "j10_r1", "equal"),   # identical
            _record("r2", "img_aaa", "j10_r1", "g1_j9_d1", "A"),     # primary
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        assert summary["n_skipped_control"] == 1
        assert summary["pairings"]["j10_r1_vs_g1_j9_d1"]["total"] == 1

    def test_consistency_control_skipped_via_manifest(self, tmp_path):
        # T0002 is consistency_control: image_id=img_bbb, left=g1_j9_d1, right=j10_r1
        records = [
            _record("r1", "img_bbb", "g1_j9_d1", "j10_r1", "A"),  # consistency_control
            _record("r2", "img_aaa", "j10_r1",   "g1_j9_d1", "B"),
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        assert summary["n_skipped_control"] == 1

    def test_identical_control_via_manifest_type(self, tmp_path):
        # T0003 has type=identical_control but different methods in left_method/right_method
        # (They're the same: j10_r1 vs j10_r1 — will be caught by method_a==method_b)
        records = [
            _record("r1", "img_ccc", "j10_r1", "j10_r1", "equal"),
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        assert summary["n_skipped_control"] == 1


class TestWinRates:
    def test_win_rates_sum_to_one(self, tmp_path):
        records = [
            _record("r1", "img_aaa", "j10_r1", "g1_j9_d1", "A"),
            _record("r2", "img_aaa", "j10_r1", "g1_j9_d1", "B"),
            _record("r3", "img_aaa", "g1_j9_d1", "j10_r1", "equal"),
        ]
        code, out = _run(tmp_path, records)
        assert code == 0
        summary = json.loads((out / "preference_summary.json").read_text())
        s = summary["pairings"]["j10_r1_vs_g1_j9_d1"]
        total = s["win_rate_a"] + s["win_rate_b"] + s["tie_rate"]
        assert abs(total - 1.0) < 1e-3  # rounded to 4 decimal places


class TestActualViewerOutput:
    """Smoke-test against the actual session_001.jsonl from the evaluation run."""

    SESSION = (
        Path(__file__).resolve().parents[3]
        / "artifacts/phase10_6/human_review/responses/session_001.jsonl"
    )
    MANIFEST = (
        Path(__file__).resolve().parents[3]
        / "artifacts/phase10_6/human_review/trial_manifest_internal.json"
    )

    @pytest.mark.skipif(
        not SESSION.exists() or not MANIFEST.exists(),
        reason="Actual session file or manifest not present",
    )
    def test_actual_session_aggregates_without_error(self, tmp_path):
        import sys as _sys
        out_dir = tmp_path / "out"
        old = _sys.argv[:]
        _sys.argv = [
            "agg",
            "--responses", str(self.SESSION.parent),
            "--manifest",  str(self.MANIFEST),
            "--output",    str(out_dir),
        ]
        try:
            code = agg.main()
        finally:
            _sys.argv = old
        assert code == 0
        summary = json.loads((out_dir / "preference_summary.json").read_text())
        assert summary["n_responses"] > 0
        assert summary["pairings"], "Expected at least one pairing in summary"

    @pytest.mark.skipif(
        not SESSION.exists() or not MANIFEST.exists(),
        reason="Actual session file or manifest not present",
    )
    def test_actual_session_record_count(self, tmp_path):
        lines = [l for l in self.SESSION.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 69, f"Expected 69 records, got {len(lines)}"

    @pytest.mark.skipif(
        not SESSION.exists() or not MANIFEST.exists(),
        reason="Actual session file or manifest not present",
    )
    def test_actual_session_no_unmatched_pairings(self, tmp_path):
        import sys as _sys
        out_dir = tmp_path / "out"
        old = _sys.argv[:]
        _sys.argv = [
            "agg",
            "--responses", str(self.SESSION.parent),
            "--manifest",  str(self.MANIFEST),
            "--output",    str(out_dir),
        ]
        import io
        from contextlib import redirect_stderr
        buf = io.StringIO()
        try:
            with redirect_stderr(buf):
                code = agg.main()
        finally:
            _sys.argv = old
        assert code == 0
        summary = json.loads((out_dir / "preference_summary.json").read_text())
        assert summary.get("n_unmatched", 0) == 0, \
            f"Unexpected unmatched pairings: {buf.getvalue()}"
