"""Paired comparison with bootstrap CIs (wrapper for `raisr compare-models`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["compare-models", *sys.argv[1:]]))
