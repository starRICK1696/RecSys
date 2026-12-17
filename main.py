"""Run a benchmark. See python -m RecSys.main --help."""

from .experiments.runner import parser, run

if __name__ == "__main__":
    run(parser().parse_args())
