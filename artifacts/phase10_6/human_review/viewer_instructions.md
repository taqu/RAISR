# Phase 10.6 Human Preference Evaluation

## Status
PENDING: No trials collected yet. Requires human evaluation.

## Setup

1. Install required packages:
   ```powershell
   .venv\Scripts\pip install pillow
   ```

2. Launch the viewer:
   ```powershell
   .venv\Scripts\python tools/evaluation/human_preference/viewer.py \
       --manifest artifacts/phase10_6/human_review/trial_manifest_participant.json \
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
python tools/phase10_6_aggregate_human_responses.py \
    --responses artifacts/phase10_6/human_review/responses/ \
    --manifest  artifacts/phase10_6/human_review/trial_manifest_internal.json \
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
