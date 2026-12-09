"""Prepare a dataset manifest (wrapper for `raisr prepare`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["prepare", *sys.argv[1:]]))
