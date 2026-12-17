"""Rebuild the Amazon Beauty comparison from the saved model runs."""

import argparse
from pathlib import Path

from .comparison import best_validation_seed, build

__all__ = ["best_validation_seed", "build"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.output)
