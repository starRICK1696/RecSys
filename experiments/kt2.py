"""Reproducible KT-2 suite. Run with python -m RecSys.experiments.kt2 --help."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import scipy.sparse as sp

from ..data import inject_noise, shorten, split_interactions
from ..data.benchmark import load_benchmark
from ..evaluation.metrics import detection, evaluate, terciles
from ..evaluation.tables import write_csv
from ..models import EASE, SVD_AE, GenreCosine, ResearchAE


def load_movielens(directory, max_users=0, max_items=0, *, with_timestamps=False):
    matrix, features, mapping, *times = load_benchmark(
        directory, "ml1m", max_users, max_items, min_events=22, with_timestamps=with_timestamps
    )
    ids = {key: mapping[key] for key in ("raw_user_ids", "raw_item_ids", "genres")}
    return (matrix, features, ids, *times)


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    output_error = f"Output directory is not empty: {out}. Choose a fresh directory with --output."
    if any(out.iterdir()):
        raise FileExistsError(output_error)
    matrix, features, mapping, times = load_movielens(
        args.data, args.max_users, args.max_items, with_timestamps=True
    )
    if min(matrix.shape) < 2:
        raise ValueError("not enough eligible data")
    manifest = {
        "dataset": "MovieLens-1M",
        "shape": list(matrix.shape),
        "nnz": matrix.nnz,
        "subset": bool(args.max_users or args.max_items),
        "selection": "ratings>=4; most popular items if capped; random eligible users seed 1729; >=22 positives",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "protocol": "GTS 80/10/10; noise after split, train only; exclude heldouts from additions; mask original train UNION observed noisy train",
        "tuning": "per variant clean validation NDCG@20; 3 trials per lambda, alpha=[.005,.01,.05], trim paired with [.05,.1,.2]; freeze across noise levels; test never used for selection",
        "limitations": "original events are not verified clean; subset results exploratory; no transfer claim beyond this linear decoder",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        **mapping,
    }
    manifest_path = out / "manifest.json"
    try:
        # Claim the directory before writing reports, even if another run just passed the check.
        with manifest_path.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, indent=2)
    except FileExistsError as exc:
        raise FileExistsError(output_error) from exc
    rows, diagnostics, groups, tuning = [], [], [], []
    methods = ["unit", "trim", "gaussian", "student", "cauchy"]

    def record(model, train, ds, meta, clean=None):
        start = perf_counter()
        model.fit(train)
        duration = perf_counter() - start
        mask = ds.train.maximum(train)
        result = evaluate(model, train, ds.test, seen=mask)
        row = {
            **meta,
            "ndcg": result.ndcg,
            "recall": result.recall,
            "train_seconds": duration,
            "inference_seconds": result.inference_seconds,
            "users": result.users_evaluated,
        }
        if hasattr(model, "confidence_"):
            rr, cc = train.nonzero()
            original = ds.train if clean is None else clean
            labels = np.asarray(original[rr, cc]).ravel() == 0
            row.update(detection(labels, 1 - model.confidence_))
            if meta["suite"] == "robustness" and meta["noise_type"] == "noisy_1" and meta["noise"] == 0.1:
                popularity = np.asarray(original.sum(0)).ravel()
                history = np.asarray(original.sum(1)).ravel()
                for axis, values in [
                    ("popularity", terciles(popularity)[cc]),
                    ("history", terciles(history)[rr]),
                ]:
                    for group in range(3):
                        for added in [False, True]:
                            sel = (values == group) & (labels == added)
                            if sel.any():
                                w = model.confidence_[sel]
                                diagnostics.append(
                                    {
                                        **meta,
                                        "axis": axis,
                                        "group": group,
                                        "added": added,
                                        "count": int(sel.sum()),
                                        "mean_weight": float(w.mean()),
                                        "q10": float(np.quantile(w, 0.1)),
                                        "q50": float(np.median(w)),
                                        "q90": float(np.quantile(w, 0.9)),
                                        "low_weight_fraction": float((w < 0.5).mean()),
                                    }
                                )
                # Preserve actual distributions, not just aggregate means.
                np.savez_compressed(
                    out / f"weights_{meta['model']}_{meta['seed']}.npz",
                    weights=model.confidence_,
                    added=labels,
                    popularity=popularity[cc],
                    history=history[rr],
                    errors=model.errors_,
                    popularity_group=terciles(popularity)[cc],
                    history_group=terciles(history)[rr],
                )
        if meta["suite"] == "robustness" and meta["noise_type"] == "noisy_1" and meta["noise"] == 0.1:
            for axis, value in [
                ("history", np.asarray(ds.train.sum(1)).ravel()),
                ("popularity", (ds.test @ np.asarray(ds.train.sum(0)).ravel()) / np.maximum(1, np.diff(ds.test.indptr))),
            ]:
                membership = terciles(value)
                for group in range(3):
                    heldout = sp.diags((membership == group).astype(float)) @ ds.test
                    if heldout.nnz:
                        metric = evaluate(model, train, heldout.tocsr(), seen=mask)
                        groups.append(
                            {
                                **meta,
                                "axis": axis,
                                "group": group,
                                "ndcg": metric.ndcg,
                                "users": metric.users_evaluated,
                            }
                        )
        rows.append(row)
        write_csv(out / "metrics.csv", rows)
        write_csv(out / "diagnostics.csv", diagnostics)
        write_csv(out / "groups.csv", groups)
        print(f"{len(rows):03} {meta} NDCG={result.ndcg:.4f}", flush=True)
        return model

    def tune(ds, seed, name, method, features=None, rank=None, train=None):
        train = ds.train if train is None else train
        candidates = []
        for lam in args.lambdas:
            for alpha, candidate_trim in zip([0.005, 0.01, 0.05], [0.05, 0.1, 0.2]):
                trim = candidate_trim if method == "trim" else 0.1
                kw = dict(
                    rank=rank or args.rank,
                    regularization=lam,
                    method=method,
                    outer=args.outer,
                    trim=trim,
                    zero_weight=alpha,
                    features=features,
                    seed=seed,
                )
                model = ResearchAE(**kw).fit(train)
                metric = evaluate(model, train, ds.validation, seen=ds.train)
                tuning.append(
                    {
                        "seed": seed,
                        "variant": name,
                        "lambda": lam,
                        "trim": trim,
                        "zero_weight": alpha,
                        "ndcg": metric.ndcg,
                    }
                )
                candidates.append((metric.ndcg, kw))
        write_csv(out / "tuning.csv", tuning)
        return max(candidates, key=lambda x: x[0])[1]

    for seed in args.seeds:
        ds = split_interactions(matrix, seed=seed, name="ml1m", timestamps=times)
        if {"robustness", "stability", "crossfit"}.intersection(args.suites):
            selected = {method: tune(ds, seed, method, method) for method in methods}
        if "robustness" in args.suites:
            ease_lam = max(
                args.lambdas, key=lambda lam: evaluate(EASE(lam).fit(ds.train), ds.train, ds.validation).ndcg
            )
            for noise_type in ["noisy_1", "noisy_0"]:
                for level in args.noise_levels:
                    noisy = inject_noise(
                        ds.train, level, noise_type=noise_type, exclude=ds.validation + ds.test, seed=seed
                    )
                    for method in methods + ["EASE", "SVD_AE"]:
                        model = (
                            EASE(ease_lam)
                            if method == "EASE"
                            else SVD_AE(args.rank, seed)
                            if method == "SVD_AE"
                            else ResearchAE(**selected[method])
                        )
                        record(
                            model,
                            noisy,
                            ds,
                            dict(
                                suite="robustness",
                                model=method,
                                seed=seed,
                                noise_type=noise_type,
                                noise=level,
                            ),
                        )
        if "hybrid" in args.suites:
            shuffled = features[np.random.default_rng(seed + 312).permutation(len(features))]
            for length in [5, 10, 20]:
                short = shorten(ds.train, length, seed)
                variants = [
                    ("CF unit", "unit", None, args.rank),
                    ("CF weights", "gaussian", None, args.rank),
                    ("Hybrid unit", "unit", features, args.rank),
                    ("Hybrid weights", "gaussian", features, args.rank),
                    ("Shuffled genres", "gaussian", shuffled, args.rank),
                    ("CF matched dimension", "gaussian", None, args.rank + features.shape[1]),
                ]
                for name, method, f, rank in variants:
                    config = tune(ds, seed, f"{name} history={length}", method, f, rank, short)
                    record(
                        ResearchAE(**config),
                        short,
                        ds,
                        dict(suite="hybrid", model=name, seed=seed, history=length),
                    )
                record(
                    GenreCosine(features),
                    short,
                    ds,
                    dict(suite="hybrid", model="Genre cosine", seed=seed, history=length),
                )
        if "stability" not in args.suites and "crossfit" not in args.suites:
            continue
        noisy = inject_noise(ds.train, 0.1, noise_type="noisy_1", exclude=ds.validation + ds.test, seed=seed)
        if "stability" in args.suites:
            for method in ["gaussian", "student", "cauchy"]:
                for init, mix_seed in [("quantile", 0), ("random", 11), ("random", 29)]:
                    for outer in [0, 1, 2, 5, 10]:
                        config = {
                            **selected[method],
                            "outer": outer,
                            "initialization": init,
                            "mixture_seed": mix_seed,
                        }
                        record(
                            ResearchAE(**config),
                            noisy,
                            ds,
                            dict(
                                suite="stability",
                                model=method,
                                seed=seed,
                                noise=0.1,
                                outer=outer,
                                initialization=init,
                                mixture_seed=mix_seed,
                            ),
                        )
        if "crossfit" in args.suites:
            for method in ["gaussian", "student", "cauchy"]:
                for folds in [0, 3]:
                    config = {**selected[method], "crossfit": folds}
                    record(
                        ResearchAE(**config),
                        noisy,
                        ds,
                        dict(suite="crossfit", model=method, seed=seed, noise=0.1, folds=folds),
                    )
    manifest["completed_runs"] = len(rows)
    temporary_manifest = manifest_path.with_suffix(".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    return rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--output", type=Path, default=Path("results/kt2/full"), help="new or empty directory for this run"
    )
    p.add_argument("--max-users", type=int, default=0)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--outer", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--lambdas", type=float, nargs="+", default=[1.0, 10.0, 100.0])
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0, 0.05, 0.1, 0.15, 0.2])
    p.add_argument(
        "--suites",
        nargs="+",
        choices=["robustness", "hybrid", "stability", "crossfit"],
        default=["robustness", "hybrid", "stability", "crossfit"],
    )
    return p


if __name__ == "__main__":
    run(parser().parse_args())
