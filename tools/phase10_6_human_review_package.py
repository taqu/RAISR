"""Phase 10.6 Stage 10.6.5 — Human preference evaluation package builder.

Extends the Phase 10.5 viewer with:
  - Anonymized method labels (A/B, no model names)
  - Randomized left/right assignment and task order
  - Reference-assisted inspection mode (separate from blind preference)
  - Reason tags and consistency controls
  - Session pause/resume and export

This script builds the trial manifest and packages the viewer for user execution.
The agent MUST NOT answer trials or synthesize ratings.

Usage:
  python tools/phase10_6_human_review_package.py --output artifacts/phase10_6/human_review/
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PRIMARY_PAIRINGS = [
    ("j10_r1", "bicubic"),
    ("j10_r1", "lanczos2"),
    ("j10_r1", "j3_r1"),
    ("j10_r1", "j3_d1"),
    ("j10_r1", "fsr1_easu_rcas"),
]
SECONDARY_PAIRINGS = [
    ("j10_r1", "g1_j3_d1"),
    ("j10_r1", "g1_j9_d1"),
]

TOTAL_PRIMARY_TRIALS = 60
SEED = 42


def build_trial_manifest(output_dir: Path, model_map: dict[str, str]) -> dict:
    rng = random.Random(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load test manifest for image selection
    manifest_path = ROOT / "outputs/phase10_5/dataset/d1_g1_test_manifest.jsonl"
    test_entries: list[dict] = []
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line.strip())
                    if "hr_path" in d and d.get("track_b_split") == "test":
                        test_entries.append(d)
                except Exception:
                    pass

    if not test_entries:
        print("WARNING: No test entries found — using placeholder trial manifest")
        test_entries = [{"image_id": f"placeholder_{i:03d}", "hr_path": f"placeholder/{i:03d}_hr.png",
                         "lr_path": f"placeholder/{i:03d}_lr.png", "source_group": f"seq_{i:02d}"}
                        for i in range(60)]

    # Stratified selection: ~12 trials per primary pairing, balanced
    trials_per_pairing = TOTAL_PRIMARY_TRIALS // len(PRIMARY_PAIRINGS)
    remainder = TOTAL_PRIMARY_TRIALS % len(PRIMARY_PAIRINGS)

    # Sample deterministically before any scores are seen
    rng.shuffle(test_entries)
    trials = []
    task_id = 0
    for i, (method_a, method_b) in enumerate(PRIMARY_PAIRINGS):
        n = trials_per_pairing + (1 if i < remainder else 0)
        for j in range(n):
            entry = test_entries[(i * trials_per_pairing + j) % len(test_entries)]
            # Randomize left/right assignment
            left, right = (method_a, method_b) if rng.random() < 0.5 else (method_b, method_a)
            trials.append({
                "task_id": f"T{task_id:04d}",
                "image_id": entry["image_id"],
                "source_group": entry.get("source_group", ""),
                "hr_path": entry.get("hr_path", ""),
                "lr_path": entry.get("lr_path", ""),
                "pairing": f"{method_a}_vs_{method_b}",
                "left_method": left,
                "right_method": right,
                "type": "primary",
                "revealed": False,
            })
            task_id += 1

    # Add repeat controls (~10% of trials — identical image shown twice with order swapped)
    control_pool = [t for t in trials[:10]]
    for ctrl in control_pool[:6]:
        control_trial = {**ctrl,
                         "task_id": f"T{task_id:04d}",
                         "type": "consistency_control",
                         "left_method": ctrl["right_method"],
                         "right_method": ctrl["left_method"],
                         "original_task_id": ctrl["task_id"]}
        trials.append(control_trial)
        task_id += 1

    # Add identical-image controls (should select "no meaningful difference")
    for k in range(3):
        entry = test_entries[k % len(test_entries)]
        ctrl_method = PRIMARY_PAIRINGS[k % len(PRIMARY_PAIRINGS)][0]
        trials.append({
            "task_id": f"T{task_id:04d}",
            "image_id": entry["image_id"],
            "source_group": entry.get("source_group", ""),
            "hr_path": entry.get("hr_path", ""),
            "lr_path": entry.get("lr_path", ""),
            "pairing": f"{ctrl_method}_vs_self",
            "left_method": ctrl_method,
            "right_method": ctrl_method,
            "type": "identical_control",
            "revealed": False,
        })
        task_id += 1

    rng.shuffle(trials)
    for i, t in enumerate(trials):
        t["order"] = i

    manifest = {
        "phase": "10.6.5",
        "tool": "phase10_6_human_review_package",
        "seed": SEED,
        "total_trials": len(trials),
        "primary_trials": TOTAL_PRIMARY_TRIALS,
        "pairings": [{"a": a, "b": b} for a, b in PRIMARY_PAIRINGS],
        "model_map": model_map,
        "trials": trials,
        "instructions": {
            "blinding": "Method names are hidden during preference trials. Only 'Left' and 'Right' are shown.",
            "reference_mode": "Reference-assisted inspection shows the HR ground truth — keep these results separate.",
            "options": ["A preferred", "B preferred", "No meaningful difference", "Unable to judge"],
            "reason_tags": ["detail", "edge_clarity", "blur", "ringing_halo", "aliasing", "texture", "unnatural_sharpening", "other"],
        },
    }

    # Save trial manifest (without model mapping for participants)
    participant_manifest = {k: v for k, v in manifest.items() if k != "model_map"}
    participant_trials = [{k: v for k, v in t.items() if k not in ("left_method", "right_method")} for t in trials]
    participant_manifest["trials"] = participant_trials

    with open(output_dir / "trial_manifest_internal.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(output_dir / "trial_manifest_participant.json", "w", encoding="utf-8") as f:
        json.dump(participant_manifest, f, indent=2)

    print(f"Trial manifest: {len(trials)} trials ({TOTAL_PRIMARY_TRIALS} primary + controls)")
    return manifest


def _write_viewer_instructions(output_dir: Path) -> None:
    md = """\
# Phase 10.6 Human Preference Evaluation

## Status
PENDING: No trials collected yet. Requires human evaluation.

## Setup

1. Install required packages:
   ```powershell
   .venv\\Scripts\\pip install pillow
   ```

2. Launch the viewer:
   ```powershell
   .venv\\Scripts\\python tools/evaluation/human_preference/viewer.py \\
       --manifest artifacts/phase10_6/human_review/trial_manifest_participant.json \\
       --output   artifacts/phase10_6/human_review/responses/
   ```

3. The viewer will show randomized A/B pairs without model names.
   - Use keyboard shortcuts: A = prefer left, B = prefer right, N = no difference, U = unable
   - Reason tags (optional): D = detail, E = edge, L = blur, R = ringing, etc.
   - Press Space to advance, Ctrl+S to save and pause.

## What NOT to do
- Do not look at model names during evaluation (they are hidden)
- Do not answer trials based on metric scores you've seen
- Do not share the internal manifest (trial_manifest_internal.json) with participants

## After collecting responses

Import and aggregate:
```powershell
python tools/phase10_6_aggregate_human_responses.py \\
    --responses artifacts/phase10_6/human_review/responses/ \\
    --manifest  artifacts/phase10_6/human_review/trial_manifest_internal.json \\
    --output    artifacts/phase10_6/human_review/
```

## Important limitations

If only the project owner participates:
- Label findings as "individual engineering preference" not "population evidence"
- Report win/tie/loss counts and consistency scores
- Do NOT claim population-level preference significance

## Consistency scoring

Trials of type `consistency_control` show the same image with methods swapped.
Expected: same response (or "no difference"). Inconsistent responses reduce confidence.
Identical-control trials should produce "no meaningful difference" or "unable to judge".
"""
    (output_dir / "viewer_instructions.md").write_text(md, encoding="utf-8", newline="\n")


def _write_aggregation_stub(output_dir: Path) -> None:
    code = '''\
"""Aggregate human preference responses from Phase 10.6.5."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--responses", required=True)
    p.add_argument("--manifest",  required=True)
    p.add_argument("--output",    required=True)
    args = p.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)

    resp_dir = Path(args.responses)
    response_files = sorted(resp_dir.glob("*.json"))
    if not response_files:
        print("No response files found. Run the viewer first.")
        return 1

    all_responses = []
    for rf in response_files:
        with open(rf, encoding="utf-8") as f:
            d = json.load(f)
        responses = d.get("responses", [d]) if "responses" in d else [d]
        all_responses.extend(responses)

    print(f"Loaded {len(all_responses)} responses from {len(response_files)} session files.")

    # Build task->response map
    task_map = {t["task_id"]: t for t in manifest["trials"]}
    summary: dict = {"pairings": {}, "consistency": {}, "n_responses": len(all_responses)}

    for resp in all_responses:
        task_id = resp.get("task_id")
        task = task_map.get(task_id)
        if not task:
            continue
        if task.get("type") in ("consistency_control", "identical_control"):
            continue
        pairing = task.get("pairing", "unknown")
        choice = resp.get("choice")  # "A", "B", "N", "U"
        left_m = task.get("left_method", "?")
        right_m = task.get("right_method", "?")
        # Map to canonical A/B
        if choice == "A":
            winner = left_m
        elif choice == "B":
            winner = right_m
        elif choice == "N":
            winner = "tie"
        else:
            continue  # unable to judge — exclude
        p_key = task.get("pairing", "unknown")
        if p_key not in summary["pairings"]:
            summary["pairings"][p_key] = {"wins_a": 0, "wins_b": 0, "ties": 0, "total": 0, "a": "", "b": ""}
        s = summary["pairings"][p_key]
        s["total"] += 1
        a_method = p_key.split("_vs_")[0] if "_vs_" in p_key else "a"
        b_method = p_key.split("_vs_")[1] if "_vs_" in p_key else "b"
        s["a"] = a_method
        s["b"] = b_method
        if winner == a_method:
            s["wins_a"] += 1
        elif winner == b_method:
            s["wins_b"] += 1
        elif winner == "tie":
            s["ties"] += 1

    # Compute win rates
    for pk, s in summary["pairings"].items():
        t = s["total"]
        if t > 0:
            s["win_rate_a"] = s["wins_a"] / t
            s["win_rate_b"] = s["wins_b"] / t
            s["tie_rate"]   = s["ties"]   / t

    out_path = out / "preference_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Preference summary -> {out_path}")

    # Print table
    print(f"\\n{'Pairing':<35} {'N':>4} {'A%':>6} {'B%':>6} {'Tie%':>6}")
    for pk, s in summary["pairings"].items():
        t = s["total"]
        print(f"{pk:<35} {t:>4} {s.get('win_rate_a',0)*100:>5.1f}% {s.get('win_rate_b',0)*100:>5.1f}% {s.get('tie_rate',0)*100:>5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''
    (ROOT / "tools" / "phase10_6_aggregate_human_responses.py").write_text(code, encoding="utf-8", newline="\n")


def main() -> int:
    p = argparse.ArgumentParser(description="Build Phase 10.6 human review package")
    p.add_argument("--output", default="artifacts/phase10_6/human_review/")
    p.add_argument("--model-dir", default="outputs/phase10/polyphase_npz/")
    args = p.parse_args()

    out = ROOT / args.output
    model_dir = ROOT / args.model_dir

    # Build model path map (for internal use — hidden from participants)
    model_map = {
        "j10_r1":         str(model_dir / "j10_r1.npz"),
        "j3_r1":          str(model_dir / "j3_r1.npz"),
        "j3_d1":          str(model_dir / "j3_d1.npz"),
        "g1_j3_d1":       str(ROOT / "outputs/phase10_5/models/polyphase_npz/j3_d1_g1.npz"),
        "g1_j9_d1":       str(ROOT / "outputs/phase10_5/models/polyphase_npz/j9_d1_g1.npz"),
        "bilinear":       "baseline:bilinear",
        "bicubic":        "baseline:bicubic",
        "lanczos2":       "baseline:lanczos2",
        "fsr1_easu_rcas": "baseline:fsr1_easu_rcas",
    }

    build_trial_manifest(out, model_map)
    _write_viewer_instructions(out)
    _write_aggregation_stub(out)
    (out / "responses").mkdir(exist_ok=True)

    # Write blocker status
    status = {
        "stage": "10.6.5",
        "status": "BLOCKED_PENDING_HUMAN_EVALUATION",
        "trial_manifest_built": True,
        "trials_collected": 0,
        "note": "No trials collected. Launch viewer per viewer_instructions.md.",
        "required_action": "Run viewer, complete 60+ trials, then aggregate with phase10_6_aggregate_human_responses.py",
    }
    with open(out / "status.json", "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)

    print(f"Human review package: {out.relative_to(ROOT)}")
    print("Status: BLOCKED/PENDING — requires human evaluation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
