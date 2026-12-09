"""Thin wrapper around `raisr inspect` (see `raisr inspect --help`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["inspect", *sys.argv[1:]]))
