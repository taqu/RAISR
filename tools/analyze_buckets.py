"""Bucket occupancy/coverage (wrapper for `raisr analyze-buckets`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["analyze-buckets", *sys.argv[1:]]))
