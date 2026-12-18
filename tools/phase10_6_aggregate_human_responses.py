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
    print(f"\n{'Pairing':<35} {'N':>4} {'A%':>6} {'B%':>6} {'Tie%':>6}")
    for pk, s in summary["pairings"].items():
        t = s["total"]
        print(f"{pk:<35} {t:>4} {s.get('win_rate_a',0)*100:>5.1f}% {s.get('win_rate_b',0)*100:>5.1f}% {s.get('tie_rate',0)*100:>5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
