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
