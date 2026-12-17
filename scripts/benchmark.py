"""Run and report the same recommendation benchmark on each dataset."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.fetch import fetch
from ..experiments.protocol import DIRECTORIES, PROFILES, SEEDS, SPLITS, profiles
from ..experiments.runner import parser
from ..visualization.comparison import build, overview
from ..visualization.report import build_report


def arguments(dataset, profile, seed, data, runs):
    return [
        "--dataset",
        dataset,
        "--data",
        str(data / dataset),
        "--split",
        SPLITS[dataset],
        "--sampling",
        "popularity",
        "--output",
        str(runs / profile / str(seed)),
        "--seeds",
        str(seed),
        *PROFILES[profile].split(),
    ]


def completed(args, sources):
    """Reuse a run only when its parameters and the local inputs still match."""
    path = args.output / "manifest.json"
    if not path.exists():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise RuntimeError(f"Unfinished run. Move it aside before resuming: {args.output}")
    changed = [
        key
        for key, value in vars(args).items()
        if key not in {"output", "data"} and manifest["args"].get(key) != value
    ]
    if manifest.get("protocol", {}).get("split", "").startswith(("per-user", "random per-user")):
        changed.append("split protocol")
    if manifest["source_files"] != sources:
        changed.append("source_files")
    if changed:
        raise ValueError(
            f"Incompatible run {args.output} ({', '.join(changed)}). Choose a new run directory."
        )
    return True


def run_seed(argv):
    args = parser().parse_args(argv)
    print(f"Training {args.output}", flush=True)
    env = os.environ.copy()
    if args.baseline_only and args.baselines == ["EASE"] and args.dataset == "amazon_beauty":
        env["OPENBLAS_NUM_THREADS"] = "4"
    subprocess.run([sys.executable, "-m", "RecSys.main", *argv], env=env, check=True)


def run_dataset(dataset, data, runs, report, sources, jobs, subset_only):
    for profile in profiles(dataset, subset_only):
        commands = [arguments(dataset, profile, seed, data, runs) for seed in SEEDS]
        pending = [cmd for cmd in commands if not completed(parser().parse_args(cmd), sources)]
        print(
            f"{dataset}/{profile}: {len(pending)} to train, {len(commands) - len(pending)} saved", flush=True
        )
        # Keep the peak memory of dense Cholesky solves bounded.
        workers = 1 if profile == "ease" else jobs
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_seed, pending))
        build_report(runs / profile, report / profile, samples=1000)
    if not subset_only:
        build(runs, report, dataset)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, nargs="?", help="Input root (default: datasets)")
    cli.add_argument("runs", type=Path, nargs="?", help="Saved runs (default: results)")
    cli.add_argument("report", type=Path, nargs="?", help="Report directory (default: output)")
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--subset", action="store_true")
    cli.add_argument(
        "--dataset", choices=list(DIRECTORIES), help="Run a single dataset in the given directories"
    )
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    if args.data is None:
        args.data, args.runs = Path("datasets"), Path("results")
        args.report = Path("output")
        if args.dataset:
            args.runs /= DIRECTORIES[args.dataset]
            args.report /= DIRECTORIES[args.dataset]
        elif args.subset:
            args.report /= "subsets"
    elif args.runs is None:
        cli.error("Supply both data and runs or omit both")
    elif args.report in (None, Path("subset"), Path("full")):
        # Original CLI: DATA_ROOT RUN_ROOT [subset|full].
        args.subset = args.subset or args.report != Path("full")
        args.report = args.runs / "report"
    datasets = [args.dataset] if args.dataset else list(DIRECTORIES)
    records = fetch(args.data, datasets)
    for dataset in datasets:
        directory = Path() if args.dataset else Path(DIRECTORIES[dataset])
        sources = {r["file"]: r["sha256"] for r in records[dataset] if r["file"] != "README.source"}
        run_dataset(
            dataset,
            args.data,
            args.runs / directory,
            args.report / directory,
            sources,
            args.jobs,
            args.subset,
        )
    if not args.dataset:
        overview(args.report, args.subset)


if __name__ == "__main__":
    main()
