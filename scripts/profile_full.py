"""Measure one full-cohort fit and VALIDATION ranking; never reads test metrics.

Run as python -m RecSys.scripts.profile_full. Each invocation is a fresh process.
"""
import argparse
import json
import resource
from time import perf_counter
from pathlib import Path

from RecSys.benchmark_data import load_benchmark
from RecSys.data import split_interactions
from RecSys.engine import evaluate
from RecSys.experiment_resources import memory_plan, check_ease
from RecSys.kt2_models import ResearchAE, LightFMBaseline
from RecSys.models import EASE, SVD_AE, MultVAE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=['ml1m', 'lastfm', 'amazon_beauty'])
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--model', required=True, choices=['unit', 'gaussian', 'crossfit', 'EASE', 'SVD_AE', 'MultVAE', 'LightFM'])
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    matrix, _, mapping = load_benchmark(args.data, args.dataset)
    ds = split_interactions(matrix, seed=42)
    plan = memory_plan(matrix.shape, matrix.nnz)
    if args.model == 'EASE':
        check_ease(plan)
    models = {
        'unit': lambda: ResearchAE(method='unit'),
        'gaussian': lambda: ResearchAE(method='gaussian'),
        'crossfit': lambda: ResearchAE(method='gaussian', crossfit=3),
        'EASE': lambda: EASE(regularization=10),
        'SVD_AE': lambda: SVD_AE(rank=64, seed=42),
        'MultVAE': lambda: MultVAE(latent_dim=16, hidden_dim=128, epochs=args.epochs, device='cpu'),
        'LightFM': lambda: LightFMBaseline(rank=16, epochs=args.epochs),
    }
    model = models[args.model]()
    start = perf_counter()
    model.fit(ds.train)
    fit_seconds = perf_counter() - start
    result = evaluate(model, ds.train, ds.validation)
    record = dict(dataset=args.dataset, model=args.model, epochs=args.epochs, seed=42,
                  fit_seconds=fit_seconds, validation_seconds=result.inference_seconds,
                  max_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1024**3,
                  memory_plan=plan, source_files=mapping['source_files'],
                  matrix_sha256=mapping['matrix_sha256'], scope='timing only; clean validation; not final results')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
