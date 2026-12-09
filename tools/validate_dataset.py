"""Validate a manifest (wrapper for `raisr validate-dataset`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["validate-dataset", *sys.argv[1:]]))
