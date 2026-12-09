"""Thin wrapper around `raisr analyze-support` (see `raisr analyze-support --help`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["analyze-support", *sys.argv[1:]]))
