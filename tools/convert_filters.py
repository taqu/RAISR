"""Thin wrapper around `raisr convert-model` (see `raisr convert-model --help`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["convert-model", *sys.argv[1:]]))
