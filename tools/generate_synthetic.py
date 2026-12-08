"""Generate deterministic synthetic HR images (PNG, 8-bit) into a directory."""
import argparse
import sys
from pathlib import Path

from raisr.image_io import save_image
from raisr.synthetic import generate_suite


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), default=[64, 64],
                    help="HR height and width (even numbers)")
    ap.add_argument("--extra-sizes", action="store_true",
                    help="also write small and odd-LR-sized variants (e.g. 74x62 -> 37x31 LR)")
    ap.add_argument("--scenes", type=int, default=6, help="random piecewise-smooth scenes per size")
    a = ap.parse_args(argv)
    h, w = a.size
    if h % 2 or w % 2 or h < 8 or w < 8:
        ap.error("--size must be even numbers >= 8")
    sizes = [(h, w)] + ([(16, 16), (74, 62)] if a.extra_sizes else [])
    a.output.mkdir(parents=True, exist_ok=True)
    n = 0
    for (hh, ww) in sizes:
        for name, img in generate_suite(hh, ww, a.seed + hh * 1000 + ww, a.scenes).items():
            tag = "" if (hh, ww) == (h, w) else f"_{hh}x{ww}"
            save_image(a.output / f"{name}{tag}.png", img)
            n += 1
    print(f"wrote {n} images to {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
