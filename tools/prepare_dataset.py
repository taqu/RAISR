"""Thin wrapper around `raisr prepare` (see `raisr prepare --help`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["prepare", *sys.argv[1:]]))
