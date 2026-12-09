"""Inspect and validate a named kernel support (Phase 5 §53.1).

Prints:
  - ASCII art visualisation
  - Tap count, bounding radius, halo requirements
  - D4 symmetry status
  - Bilinear prior feasibility
  - DC and first-moment constraint rank
  - Theoretical cost (MACs / LR pixel, FP32 storage)

Usage:
    uv run python tools/inspect_kernel_support.py --kernel d13
    uv run python tools/inspect_kernel_support.py --kernel k17 --hash-count 48
    uv run python tools/inspect_kernel_support.py --all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from raisr.polyphase.kernel_support import (
    KernelSupport, get_kernel, all_standard_kernels,
)
from raisr.evaluation.kernel_analysis import (
    required_halo, macs_per_lr_pixel, coefficient_bytes_fp32,
    symmetry_errors, bilinear_prior_for_support, check_prior_feasibility,
    constraint_rank,
)


def inspect(ks: KernelSupport, hash_count: int) -> None:
    print(f"{'=' * 56}")
    print(f"Kernel: {ks.name}   taps={ks.tap_count}   radius={ks.radius}")
    print(f"Bounding box: {ks.width}×{ks.height}")
    print()
    print(ks.ascii_art())
    print()

    # Symmetry
    errs = symmetry_errors(ks)
    if errs:
        print(f"D4 symmetry: FAIL ({len(errs)} violations)")
        for e in errs[:5]:
            print(f"  {e}")
    else:
        print("D4 symmetry: PASS")

    # Halo
    h = required_halo(ks)
    print(f"Required LR halo:  filter={ks.radius}  feature=2  combined={h}")

    # Bilinear prior
    if check_prior_feasibility(ks):
        print("Bilinear prior:    feasible (prior sums ≈ 1 for all phases)")
    else:
        print("Bilinear prior:    INFEASIBLE (support cannot represent bilinear prior)")

    # Constraint rank
    for fm in (False, True):
        cr = constraint_rank(ks, with_first_moment=fm)
        status = "OK" if cr["feasible"] else "RANK DEFICIENT"
        print(f"Constraint ({cr['constraint']}):  "
              f"rank={cr['constraint_rank']}/{cr['n_constraints']}  {status}")

    # Cost
    macs = macs_per_lr_pixel(ks)
    fp32_b = coefficient_bytes_fp32(ks, hash_count)
    print()
    print(f"Cost (hash_count={hash_count}):")
    print(f"  MACs/LR pixel   : {macs}")
    print(f"  FP32 storage    : {fp32_b} bytes  ({fp32_b / 1024:.4f} KiB)")
    print(f"  FP16 projected  : {fp32_b // 2} bytes  ({fp32_b / 2048:.4f} KiB)  [Phase 7 only]")
    print()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--kernel", "-k", default=None,
                    help="kernel name (e.g. d13, k17, s25, dense_3x3, dense_7x7)")
    ap.add_argument("--all", "-a", action="store_true",
                    help="inspect all standard kernels")
    ap.add_argument("--hash-count", type=int, default=48,
                    help="hash count for cost calculation (default: 48)")
    args = ap.parse_args(argv)

    if not args.all and not args.kernel:
        ap.print_help()
        print("\nAvailable kernels: dense_1x1, dense_3x3 (s9), d13, k17, n21, s25 (dense_5x5), dense_7x7")
        return 0

    if args.all:
        kernels = all_standard_kernels()
    else:
        try:
            kernels = [get_kernel(args.kernel)]
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    for ks in kernels:
        inspect(ks, args.hash_count)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
