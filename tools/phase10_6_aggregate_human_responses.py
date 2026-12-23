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
    if not resp_dir.exists():
        print(f"ERROR: Response directory not found: {resp_dir}", file=sys.stderr)
        return 1

    # Viewer writes *.jsonl; also accept legacy *.json
    response_files = sorted(resp_dir.glob("session_*.jsonl")) + sorted(resp_dir.glob("session_*.json"))
    if not response_files:
        all_files = list(resp_dir.iterdir()) if resp_dir.exists() else []
        if all_files:
            print(f"No session_*.jsonl / session_*.json files found in {resp_dir} "
                  f"({len(all_files)} other file(s) present). Run the viewer first.")
        else:
            print(f"No response files found in {resp_dir} (directory is empty). Run the viewer first.")
        return 1

    # Build lookup: (image_id, left_method, right_method) -> trial for control detection
    trial_by_position: dict = {}
    for t in manifest.get("trials", []):
        key = (t.get("image_id"), t.get("left_method"), t.get("right_method"))
        trial_by_position[key] = t

    # Build canonical pairing map: (method_a, method_b) → canonical key (either direction)
    canonical_pairings: dict = {}
    for pairing in manifest.get("pairings", []):
        a, b = pairing["a"], pairing["b"]
        key = f"{a}_vs_{b}"
        canonical_pairings[(a, b)] = key
        canonical_pairings[(b, a)] = key  # reversed presentation maps to same pairing

    # --- Parse responses ---
    all_responses: list = []
    malformed = 0
    for rf in response_files:
        with open(rf, encoding="utf-8") as fh:
            if rf.suffix == ".jsonl":
                for lineno, raw in enumerate(fh, 1):
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        all_responses.append(json.loads(raw))
                    except json.JSONDecodeError as exc:
                        print(f"WARNING: {rf.name}:{lineno}: malformed JSON — {exc}", file=sys.stderr)
                        malformed += 1
            else:
                try:
                    d = json.load(fh)
                    recs = d.get("responses", [d]) if isinstance(d, dict) else d
                    all_responses.extend(recs)
                except json.JSONDecodeError as exc:
                    print(f"WARNING: {rf.name}: malformed JSON — {exc}", file=sys.stderr)
                    malformed += 1

    if malformed:
        print(f"WARNING: {malformed} malformed record(s) were skipped.")

    if not all_responses:
        print("No valid response records found after parsing all session files.")
        return 1

    print(f"Loaded {len(all_responses)} response(s) from {len(response_files)} session file(s).")

    summary: dict = {
        "pairings": {},
        "n_responses": len(all_responses),
        "n_malformed": malformed,
    }
    n_skipped_control = 0
    n_unable = 0
    n_unmatched = 0

    for resp in all_responses:
        method_a = resp.get("method_a")
        method_b = resp.get("method_b")
        image_id = resp.get("image_id")
        winner   = resp.get("winner")  # "A", "B", "equal", "unable"

        if not method_a or not method_b or winner is None:
            print(f"WARNING: incomplete record (missing method_a/method_b/winner): {resp}", file=sys.stderr)
            malformed += 1
            continue

        # Identical-control detection: same method on both sides
        if method_a == method_b:
            n_skipped_control += 1
            continue

        # Consistency-control detection via manifest type
        trial = trial_by_position.get((image_id, method_a, method_b)) or \
                trial_by_position.get((image_id, method_b, method_a))
        if trial and trial.get("type") in ("consistency_control", "identical_control"):
            n_skipped_control += 1
            continue

        if winner == "unable":
            n_unable += 1
            continue

        # Resolve canonical pairing key
        p_key = canonical_pairings.get((method_a, method_b))
        if p_key is None:
            print(f"WARNING: unrecognized pairing ({method_a!r}, {method_b!r}) "
                  f"image={image_id}", file=sys.stderr)
            n_unmatched += 1
            continue

        a_method, b_method = p_key.split("_vs_")
        if p_key not in summary["pairings"]:
            summary["pairings"][p_key] = {
                "wins_a": 0, "wins_b": 0, "ties": 0, "total": 0,
                "a": a_method, "b": b_method,
            }
        s = summary["pairings"][p_key]
        s["total"] += 1

        # Map "A"/"B" relative to this record's method_a/method_b onto canonical a/b
        if winner == "A":
            winning_method = method_a
        elif winner == "B":
            winning_method = method_b
        elif winner == "equal":
            winning_method = "tie"
        else:
            print(f"WARNING: unknown winner value {winner!r}", file=sys.stderr)
            malformed += 1
            continue

        if winning_method == a_method:
            s["wins_a"] += 1
        elif winning_method == b_method:
            s["wins_b"] += 1
        elif winning_method == "tie":
            s["ties"] += 1

    # Win-rate computation
    for s in summary["pairings"].values():
        t = s["total"]
        if t > 0:
            s["win_rate_a"] = round(s["wins_a"] / t, 4)
            s["win_rate_b"] = round(s["wins_b"] / t, 4)
            s["tie_rate"]   = round(s["ties"]   / t, 4)

    summary["n_skipped_control"] = n_skipped_control
    summary["n_unable"]          = n_unable
    summary["n_unmatched"]       = n_unmatched

    out_path = out / "preference_summary.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"Preference summary -> {out_path}")

    # Table
    print(f"\n{'Pairing':<35} {'N':>4} {'A%':>6} {'B%':>6} {'Tie%':>6}")
    for pk, s in summary["pairings"].items():
        t = s["total"]
        print(f"{pk:<35} {t:>4} {s.get('win_rate_a', 0)*100:>5.1f}%"
              f" {s.get('win_rate_b', 0)*100:>5.1f}% {s.get('tie_rate', 0)*100:>5.1f}%")

    if n_skipped_control:
        print(f"\nSkipped {n_skipped_control} control trial(s).")
    if n_unable:
        print(f"Excluded {n_unable} unable-to-judge response(s).")
    if n_unmatched:
        print(f"WARNING: {n_unmatched} unmatched pairing(s) — verify canonical pairing list.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
