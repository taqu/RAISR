"""Q conditioning analysis (wrapper for `raisr analyze-conditioning`)."""
import sys

from raisr.cli import main

if __name__ == "__main__":
    sys.exit(main(["analyze-conditioning", *sys.argv[1:]]))
