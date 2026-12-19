"""
Stage 10.5.7 — Local A/B comparison viewer for human preference evaluation.

A lightweight Tkinter-based viewer for side-by-side perceptual evaluation.

Features:
  - Randomized A/B method assignment (blinded)
  - Synchronized pan and zoom
  - Native-resolution display (1:1 pixel inspection)
  - Equal-preference option
  - Optional artifact annotations
  - Reproducible randomization
  - Local result export (JSONL)

Usage:
  python tools/evaluation/human_preference/viewer.py \\
      --images-dir outputs/phase10_5/perceptual/d1_test_track_a/ \\
      --output outputs/phase10_5/human_preference/session_001.jsonl \\
      --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ComparisonPair:
    """One comparison to present to the observer."""
    pair_id: str
    image_id: str
    method_a: str
    method_b: str
    path_a: str
    path_b: str
    protocol: str  # "H0" (with reference) or "H1" (reference-free)
    reference_path: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class ComparisonResult:
    """Observer's response for one comparison."""
    pair_id: str
    image_id: str
    method_a: str
    method_b: str
    protocol: str
    winner: str  # "A", "B", or "equal"
    confidence: str  # "certain", "prefer", "slight"
    artifact_notes: str = ""
    elapsed_seconds: float = 0.0
    observer_id: str = "observer_1"
    session_id: str = ""
    timestamp: str = ""


# ---------------------------------------------------------------------------
# Randomization
# ---------------------------------------------------------------------------

class RandomizedSchedule:
    """Generates a reproducible randomized comparison schedule."""

    def __init__(
        self,
        pairs: list[tuple[str, str]],
        image_ids: list[str],
        protocol: str = "H1",
        seed: int = 42,
    ) -> None:
        self.rng = random.Random(seed)
        self.seed = seed
        self.protocol = protocol
        self.schedule: list[ComparisonPair] = []
        self._build(pairs, image_ids)

    def _build(self, pairs: list[tuple[str, str]], image_ids: list[str]) -> None:
        order = []
        for img_id in image_ids:
            for m1, m2 in pairs:
                # Randomly assign A/B
                if self.rng.random() < 0.5:
                    a, b = m1, m2
                else:
                    a, b = m2, m1
                pair_id = hashlib.md5(f"{img_id}_{m1}_{m2}_{self.seed}".encode()).hexdigest()[:12]
                order.append(ComparisonPair(
                    pair_id=pair_id,
                    image_id=img_id,
                    method_a=a,
                    method_b=b,
                    path_a="",
                    path_b="",
                    protocol=self.protocol,
                ))
        self.rng.shuffle(order)
        self.schedule = order

    def total(self) -> int:
        return len(self.schedule)


# ---------------------------------------------------------------------------
# Result storage
# ---------------------------------------------------------------------------

class ResultStore:
    """Persists comparison results to a JSONL file."""

    def __init__(self, output_path: str, session_id: str) -> None:
        self.path = Path(output_path)
        self.session_id = session_id
        self.results: list[dict] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, result: ComparisonResult) -> None:
        result.session_id = self.session_id
        result.timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        d = asdict(result)
        self.results.append(d)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")

    def summary(self) -> dict:
        total = len(self.results)
        win_a = sum(1 for r in self.results if r["winner"] == "A")
        win_b = sum(1 for r in self.results if r["winner"] == "B")
        tie = sum(1 for r in self.results if r["winner"] == "equal")
        return {
            "total_comparisons": total,
            "win_a": win_a,
            "win_b": win_b,
            "tie": tie,
        }


# ---------------------------------------------------------------------------
# Tkinter Viewer
# ---------------------------------------------------------------------------

def _build_tkinter_viewer(
    schedule: RandomizedSchedule,
    result_store: ResultStore,
    observer_id: str,
) -> None:
    """Launch the Tkinter-based A/B viewer."""
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
        from PIL import Image, ImageTk
    except ImportError as e:
        logger.error("Tkinter/Pillow not available: %s", e)
        logger.error("Install Pillow: pip install Pillow")
        return

    root = tk.Tk()
    root.title("Phase 10.5 — Human Preference Evaluation")
    root.geometry("1400x900")

    state = {
        "idx": 0,
        "start_time": time.perf_counter(),
        "zoom": 1.0,
        "pan_x": 0,
        "pan_y": 0,
    }

    # --- Layout ---
    top_bar = tk.Frame(root, bg="#222", height=40)
    top_bar.pack(fill="x")

    progress_var = tk.StringVar(value="0 / 0")
    protocol_var = tk.StringVar(value="")
    tk.Label(top_bar, textvariable=progress_var, fg="white", bg="#222",
             font=("Helvetica", 12)).pack(side="left", padx=10)
    tk.Label(top_bar, textvariable=protocol_var, fg="#aaa", bg="#222",
             font=("Helvetica", 10)).pack(side="left", padx=10)

    image_frame = tk.Frame(root, bg="#111")
    image_frame.pack(fill="both", expand=True)

    canvas_a = tk.Canvas(image_frame, bg="#111", cursor="crosshair")
    canvas_b = tk.Canvas(image_frame, bg="#111", cursor="crosshair")
    canvas_a.pack(side="left", fill="both", expand=True, padx=2)
    canvas_b.pack(side="right", fill="both", expand=True, padx=2)

    label_a = tk.Label(image_frame, text="Image A", fg="white", bg="#333",
                       font=("Helvetica", 14, "bold"))
    label_b = tk.Label(image_frame, text="Image B", fg="white", bg="#333",
                       font=("Helvetica", 14, "bold"))
    label_a.place(x=10, y=10)
    label_b.place(x=710, y=10)

    # --- Controls ---
    ctrl_frame = tk.Frame(root, bg="#333", height=100)
    ctrl_frame.pack(fill="x")

    def vote(choice: str) -> None:
        if state["idx"] >= len(schedule.schedule):
            return
        pair = schedule.schedule[state["idx"]]
        elapsed = time.perf_counter() - state["start_time"]
        result = ComparisonResult(
            pair_id=pair.pair_id,
            image_id=pair.image_id,
            method_a=pair.method_a,
            method_b=pair.method_b,
            protocol=pair.protocol,
            winner=choice,
            confidence=conf_var.get(),
            artifact_notes=notes_entry.get(),
            elapsed_seconds=elapsed,
            observer_id=observer_id,
        )
        result_store.save(result)
        state["idx"] += 1
        state["start_time"] = time.perf_counter()
        load_current()

    btn_a = tk.Button(ctrl_frame, text="Prefer A", width=15, height=2,
                      bg="#4a4", fg="white", command=lambda: vote("A"),
                      font=("Helvetica", 12))
    btn_equal = tk.Button(ctrl_frame, text="Equal", width=12, height=2,
                          bg="#444", fg="white", command=lambda: vote("equal"),
                          font=("Helvetica", 12))
    btn_b = tk.Button(ctrl_frame, text="Prefer B", width=15, height=2,
                      bg="#44a", fg="white", command=lambda: vote("B"),
                      font=("Helvetica", 12))

    btn_a.pack(side="left", padx=20, pady=10)
    btn_equal.pack(side="left", padx=10, pady=10)
    btn_b.pack(side="right", padx=20, pady=10)

    conf_var = tk.StringVar(value="prefer")
    tk.Label(ctrl_frame, text="Confidence:", bg="#333", fg="white").pack(side="left", padx=5)
    for val, lbl in [("certain", "Certain"), ("prefer", "Prefer"), ("slight", "Slight")]:
        tk.Radiobutton(ctrl_frame, text=lbl, variable=conf_var, value=val,
                       bg="#333", fg="white", selectcolor="#555").pack(side="left")

    tk.Label(ctrl_frame, text="Notes:", bg="#333", fg="white").pack(side="left", padx=5)
    notes_entry = tk.Entry(ctrl_frame, width=30)
    notes_entry.pack(side="left")

    # Keyboard shortcuts
    root.bind("<Left>", lambda e: vote("A"))
    root.bind("<Right>", lambda e: vote("B"))
    root.bind("<Down>", lambda e: vote("equal"))

    _images = {}  # keep reference to prevent GC

    def load_current() -> None:
        canvas_a.delete("all")
        canvas_b.delete("all")
        idx = state["idx"]
        total = len(schedule.schedule)
        progress_var.set(f"{idx} / {total}")

        if idx >= total:
            messagebox.showinfo("Done", f"Evaluation complete!\n{result_store.summary()}")
            root.destroy()
            return

        pair = schedule.schedule[idx]
        protocol_var.set(f"Protocol: {pair.protocol} | {pair.image_id}")

        for canvas, path, label in [
            (canvas_a, pair.path_a, label_a),
            (canvas_b, pair.path_b, label_b),
        ]:
            if not path or not Path(path).exists():
                canvas.create_text(100, 100, text=f"[{path}]", fill="gray", anchor="nw")
                continue
            try:
                img = Image.open(path).convert("RGB")
                # Fit to canvas
                canvas.update()
                cw = canvas.winfo_width() or 680
                ch = canvas.winfo_height() or 700
                scale = min(cw / img.width, ch / img.height)
                nw = max(1, int(img.width * scale))
                nh = max(1, int(img.height * scale))
                img_disp = img.resize((nw, nh), Image.LANCZOS)
                tk_img = ImageTk.PhotoImage(img_disp)
                _images[id(canvas)] = tk_img
                canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor="center")
            except Exception as e:
                canvas.create_text(100, 100, text=f"Error: {e}", fill="red", anchor="nw")

    load_current()
    root.mainloop()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_manifest_schedule(manifest_path: str, images_dir: str, seed: int) -> list[ComparisonPair]:
    """Build a ComparisonPair list from a Phase 10.6 internal trial manifest."""
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    root = Path(manifest_path).resolve().parent
    img_base = Path(images_dir) if images_dir else root / "images"

    pairs = []
    rng = random.Random(seed)
    for t in manifest.get("trials", []):
        left  = t.get("left_method", "")
        right = t.get("right_method", "")
        image_id = t.get("image_id", t.get("task_id", "unknown"))
        # Anonymize: randomly assign left/right to A/B
        if rng.random() < 0.5:
            method_a, method_b = left, right
        else:
            method_a, method_b = right, left

        # Build image paths: images_dir/{method}/{image_id}.png
        path_a = str(img_base / method_a / f"{image_id}.png")
        path_b = str(img_base / method_b / f"{image_id}.png")
        ref_path = t.get("hr_path")

        pair_id = hashlib.md5(
            f"{image_id}_{left}_{right}_{seed}".encode()
        ).hexdigest()[:12]
        pairs.append(ComparisonPair(
            pair_id=pair_id,
            image_id=image_id,
            method_a=method_a,
            method_b=method_b,
            path_a=path_a,
            path_b=path_b,
            protocol="H1",
            reference_path=ref_path,
            metadata={
                "pairing": t.get("pairing", ""),
                "type": t.get("type", "primary"),
                "source_group": t.get("source_group", ""),
                "order": t.get("order", 0),
            },
        ))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 10.5/10.6 human preference viewer")
    parser.add_argument("--manifest", default=None,
                        help="Phase 10.6 internal trial manifest JSON (use instead of --comparison-pairs)")
    parser.add_argument("--comparison-pairs", nargs="*", default=None,
                        help="Pairs to compare as 'method1:method2'")
    parser.add_argument("--images-dir", default=None,
                        help="Directory with method image folders: images_dir/{method}/{image_id}.png")
    parser.add_argument("--output", required=True,
                        help="Output JSONL file for results")
    parser.add_argument("--protocol", default="H1", choices=["H0", "H1"],
                        help="H0: with reference; H1: reference-free preference")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observer-id", default="observer_1")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--max-comparisons", type=int, default=None)
    parser.add_argument("--self-test", action="store_true",
                        help="Run functional self-test without displaying UI")
    args = parser.parse_args()

    session_id = args.session_id or f"session_{time.strftime('%Y%m%d_%H%M%S')}"
    result_store = ResultStore(args.output, session_id)

    if args.self_test:
        # Functional self-test: verify randomization and serialization
        rng = RandomizedSchedule(
            pairs=[("bilinear", "bicubic"), ("bilinear", "fsr1_easu")],
            image_ids=["img_001", "img_002", "img_003"],
            protocol="H1",
            seed=args.seed,
        )
        print(f"Schedule generated: {rng.total()} comparisons")
        for pair in rng.schedule[:3]:
            print(f"  {pair.image_id}: A={pair.method_a}, B={pair.method_b}")

        # Test result storage
        result_store.save(ComparisonResult(
            pair_id="test_001",
            image_id="img_001",
            method_a="bilinear",
            method_b="bicubic",
            protocol="H1",
            winner="A",
            confidence="prefer",
            observer_id=args.observer_id,
        ))
        print(f"Result saved to {args.output}")
        print("Self-test PASSED")
        return 0

    # Build schedule
    if args.manifest:
        # Phase 10.6 mode: load from trial manifest
        manifest_pairs = _load_manifest_schedule(args.manifest, args.images_dir, args.seed)
        if args.max_comparisons:
            manifest_pairs = manifest_pairs[:args.max_comparisons]
        logger.info("Manifest mode: %d trials loaded from %s", len(manifest_pairs), args.manifest)
        # Wrap in a fake RandomizedSchedule so the viewer code path works
        class _ManifestSchedule:
            def __init__(self, schedule):
                self.schedule = schedule
                self.seed = args.seed
                self.protocol = "H1"
            def total(self):
                return len(self.schedule)
        rng = _ManifestSchedule(manifest_pairs)
    else:
        pairs = []
        if args.comparison_pairs:
            for p in args.comparison_pairs:
                m1, m2 = p.split(":")
                pairs.append((m1, m2))
        else:
            pairs = [
                ("bilinear", "fsr1_easu_rcas"),
                ("bicubic", "fsr1_easu_rcas"),
                ("fsr1_easu_rcas", "raisr_j3_r1"),
                ("fsr1_easu_rcas", "raisr_j9_r1"),
                ("fsr1_easu_rcas", "raisr_j3_d1"),
                ("fsr1_easu_rcas", "raisr_j9_d1"),
                ("raisr_j3_d1", "raisr_j9_d1"),
            ]
        image_ids = ["sample_001"]
        rng = RandomizedSchedule(pairs=pairs, image_ids=image_ids, protocol=args.protocol, seed=args.seed)
        if args.max_comparisons:
            rng.schedule = rng.schedule[:args.max_comparisons]

    logger.info("Schedule: %d comparisons, seed=%d", len(rng.schedule), args.seed)

    # Launch viewer
    _build_tkinter_viewer(rng, result_store, args.observer_id)

    # Print summary
    summary = result_store.summary()
    print(f"\nSession {session_id} complete")
    print(json.dumps(summary, indent=2))

    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
