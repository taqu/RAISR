"""Thin wrapper around `raisr compare-models` (see `raisr compare-models --help`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["compare-models", *sys.argv[1:]]))
