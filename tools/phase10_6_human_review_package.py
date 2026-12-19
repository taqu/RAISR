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

# Updated Phase 10.6 pairing plan (prospective amendment over original 5-pairing plan).
# Pairs 1-4 use verified outputs. Pairs 5-6 use provisional CPU-port FSR1 and are
# explicitly marked fsr1_provisional=True; they remain valid comparisons but FSR1
# quality claims are not final until GPU reference validation is complete.
PRIMARY_PAIRINGS = [
    ("j10_r1",   "g1_j9_d1",      False),   # 1: lightweight fixed candidates
    ("j10_r1",   "bicubic",        False),   # 2: sharpening vs classical
    ("g1_j9_d1", "bicubic",        False),   # 3: low-pass reconstruction vs classical
    ("g1_j9_d1", "g1_j3_d1",      False),   # 4: 1-bucket vs 48-bucket adaptive
    ("j10_r1",   "fsr1_easu_rcas", True),    # 5: vs game upscaling (PROVISIONAL)
    ("g1_j9_d1", "fsr1_easu_rcas", True),    # 6: vs game upscaling (PROVISIONAL)
]
SECONDARY_PAIRINGS: list = []

TRIALS_PER_PAIRING = 10          # 6 × 10 = 60 primary
TOTAL_PRIMARY_TRIALS = TRIALS_PER_PAIRING * len(PRIMARY_PAIRINGS)
SEED = 42


def _select_diverse_images(test_entries: list[dict], n: int, rng: random.Random) -> list[dict]:
    """Select n images stratified across source_groups (sequences) for content diversity."""
    from collections import defaultdict
    by_group: dict[str, list[dict]] = defaultdict(list)
    for e in test_entries:
        by_group[e.get("source_group", "unknown")].append(e)
    groups = sorted(by_group.keys())
    # Round-robin across groups to ensure coverage, then shuffle within
    pool: list[dict] = []
    for g in groups:
        entries = list(by_group[g])
        rng.shuffle(entries)
        pool.append(entries[0])  # one representative per sequence
    rng.shuffle(pool)
    # If pool is smaller than n, re-sample within groups
    if len(pool) < n:
        extra = []
        for g in groups:
            entries = list(by_group[g])
            if len(entries) > 1:
                extra.extend(entries[1:])
        rng.shuffle(extra)
        pool.extend(extra)
    return pool[:n]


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
                        for i in range(TOTAL_PRIMARY_TRIALS)]

    # Stratified selection: TRIALS_PER_PAIRING images per pairing, maximally diverse
    # Use a shared pool of 10 representative images where possible (common set across pairings)
    shared_pool = _select_diverse_images(test_entries, TRIALS_PER_PAIRING, rng)

    trials = []
    task_id = 0
    # Track which images are used in which pairings (for overlap analysis later)
    used_ids: set[str] = set()

    for i, (method_a, method_b, fsr1_provisional) in enumerate(PRIMARY_PAIRINGS):
        # Try to use the shared pool first; for pairings 5-6 (FSR1) use the same set
        # so the reviewer sees the same content across all comparisons
        pairing_pool = shared_pool  # all pairings share the common content set
        for j in range(TRIALS_PER_PAIRING):
            entry = pairing_pool[j % len(pairing_pool)]
            left, right = (method_a, method_b) if rng.random() < 0.5 else (method_b, method_a)
            used_ids.add(entry["image_id"])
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
                "fsr1_provisional": fsr1_provisional,
                "revealed": False,
            })
            task_id += 1

    # Add swap consistency controls: same image, methods swapped (expect same response)
    control_pool = [t for t in trials if not t.get("fsr1_provisional")][:6]
    for ctrl in control_pool[:6]:
        trials.append({**ctrl,
                       "task_id": f"T{task_id:04d}",
                       "type": "consistency_control",
                       "left_method": ctrl["right_method"],
                       "right_method": ctrl["left_method"],
                       "original_task_id": ctrl["task_id"]})
        task_id += 1

    # Add identical-image controls (should produce "no meaningful difference")
    for k in range(3):
        entry = shared_pool[k % len(shared_pool)]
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
            "fsr1_provisional": False,
            "revealed": False,
        })
        task_id += 1

    rng.shuffle(trials)
    for i, t in enumerate(trials):
        t["order"] = i

    # Collect unique methods for image generation
    all_methods = sorted({m for a, b, _ in PRIMARY_PAIRINGS for m in (a, b)})
    all_source_ids = sorted(used_ids)

    manifest = {
        "phase": "10.6.5",
        "version": 2,
        "tool": "phase10_6_human_review_package",
        "seed": SEED,
        "total_trials": len(trials),
        "primary_trials": TOTAL_PRIMARY_TRIALS,
        "pairings": [{"a": a, "b": b, "fsr1_provisional": p} for a, b, p in PRIMARY_PAIRINGS],
        "methods_required": all_methods,
        "source_image_ids": all_source_ids,
        "model_map": model_map,
        "trials": trials,
        "instructions": {
            "blinding": "Method names are hidden during preference trials. Only 'Left' and 'Right' are shown.",
            "reference_mode": "Reference-assisted inspection shows the HR ground truth — keep these results separate.",
            "options": ["A preferred", "B preferred", "No meaningful difference", "Unable to judge"],
            "reason_tags": ["detail", "edge_clarity", "blur", "ringing_halo", "aliasing", "texture", "unnatural_sharpening", "other"],
            "fsr1_note": "Pairings 5-6 include FSR1 EASU+RCAS which uses a CPU port (PROVISIONAL — GPU validation pending).",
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
# Phase 10.6 Human Preference Evaluation — Viewer Instructions

## Status
PENDING: No trials collected yet. Requires human evaluation.

## Prerequisites — Step 1: Generate trial images

Before launching the viewer, generate upscaled images for all trial source frames:

```powershell
uv run --locked --group evaluation python tools/phase10_6_generate_trial_images.py `
    --manifest  artifacts/phase10_6/human_review/trial_manifest_internal.json `
    --output-dir artifacts/phase10_6/human_review/images
```

This creates `images/{method}/{image_id}.png` for all 5 methods × 10 source images.
Expected time: ~5–15 minutes (CPU inference, no GPU required).

## Step 2: Launch the viewer

```powershell
uv run --locked --group evaluation python tools/evaluation/human_preference/viewer.py `
    --manifest   artifacts/phase10_6/human_review/trial_manifest_internal.json `
    --images-dir artifacts/phase10_6/human_review/images `
    --output     artifacts/phase10_6/human_review/responses/session_001.jsonl `
    --observer-id owner
```

The viewer shows 69 randomized A/B pairs. Method names are hidden (only "Left" / "Right" shown).

### Controls
- **A** = prefer Left image
- **B** = prefer Right image
- **N** = No meaningful difference (Tie)
- **U** = Unable to judge (bad presentation, not a hidden Tie)
- **Space** = advance
- **Ctrl+S** = save and pause (safe to close and resume later)

### Resume a paused session
Run the same command. Prior responses are appended to the JSONL file; already-answered trials are skipped.

---

## 日本語ガイド（プロジェクトオーナー向け）

### 目的
このツールは、AIアップスケーラーの主観画質を評価するためのブラインド A/B テストです。
モデル名は非表示になっています。**あなたがどのモデルを見ているかは、セッション終了まで分かりません。**

### 表示の準備
- 通常の作業環境と同じモニター・輝度設定で行ってください。
- ゲームレンダリング時の表示サイズ（1:1 ピクセル）で評価します。
- セッション中は輝度・表示設定を変えないでください。

### 評価の手順
1. 上記「Step 1」でトライアル画像を生成します（初回のみ）。
2. 上記「Step 2」でビューアを起動します。
3. 左右に表示された 2 枚の画像を見て、以下を答えます。

**質問：「ゲームの通常表示サイズで見たとき、どちらの出力を好みますか？」**

| キー | 意味 |
|---|---|
| A | 左の画像を好む |
| B | 右の画像を好む |
| N | 意味のある差がない（引き分け） |
| U | 判断できない（表示の問題など） |

- **自然なシャープさ、細い線の保持、不快なアーティファクトのなさ**を重視してください。
- 単純に鮮明に見えるほうを選ぶのではなく、ゲームとして実際に見たいと感じるほうを選んでください。
- 明確な差がない場合は迷わず **N（引き分け）** を選んでください。
- **U（判断不能）**は、画像の読み込みに失敗した場合など「本当に判断できない」ときだけ使用してください。引き分けを隠す目的では使わないでください。

### セッションの進め方
- 69 トライアルあります。**15〜30 分**を目安にしてください（時間制限はありません）。
- 疲れたら **Ctrl+S** で保存・中断し、後で再開できます。
- 1 つのトライアルに時間をかけすぎないようにしてください。最初の印象を大切にしてください。
- 回答は自動保存されます（`responses/session_001.jsonl`）。

### 注意事項
- **モデル名は見ないでください**（内部マニフェストファイルは開かないでください）。
- 以前見たスコアや数値に基づいて回答しないでください。
- すべてのトライアルを終えたら次のステップに進みます。

---

## Step 3: Aggregate results after completing all trials

```powershell
uv run --locked --group evaluation python tools/phase10_6_aggregate_human_responses.py `
    --responses artifacts/phase10_6/human_review/responses/ `
    --manifest  artifacts/phase10_6/human_review/trial_manifest_internal.json `
    --output    artifacts/phase10_6/human_review/
```

This writes `preference_summary.json` and updates `status.json`.

## Important limitations

This is a **single-reviewer engineering pilot**:
- Results are labeled "individual preference" — not population-level evidence.
- Report win/tie/loss counts and consistency scores.
- Do NOT claim universal visual superiority from these results.
- FSR1 pairings (trials 5–6) remain PROVISIONAL until GPU reference validation is complete.
- The 6 swap-consistency controls and 3 identical-output controls are diagnostic only.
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
