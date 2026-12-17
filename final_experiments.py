"""Final controlled suite on ML-1M, Amazon Beauty and Last.fm.

Run one dataset with --dataset/--data, or use scripts/run_final.sh for all three.
All decisions use clean validation; test results never enter configuration choice.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import scipy.sparse as sp

from .benchmark_data import DATASETS, load_benchmark, matrix_hash
from .data import InteractionDataset, inject_noise, shorten, split_interactions
from .engine import detection, evaluate, terciles
from .experiment_resources import check_ease, memory_plan
from .kt2_models import GenreCosine, LightFMBaseline, ResearchAE
from .models import EASE, SVD_AE, MultVAE
from .results_io import write_csv

MIXTURES = ["gaussian", "student", "cauchy"]
METHODS = ["unit", "trim", *MIXTURES]
BASELINES = {"EASE": EASE, "SVD_AE": SVD_AE, "MultVAE": MultVAE, "LightFM": LightFMBaseline}
ORIGINAL_ALPHAS = [0.005, 0.01, 0.05]
SUITES = ["robustness", "hybrid", "natural", "stability", "crossfit", "floor", "sampling", "alpha"]


class Experiment:
    def __init__(self, args):
        self.args = args
        self.matrix, self.features, mapping = load_benchmark(
            args.data, args.dataset, args.max_users, args.max_items, args.min_events
        )
        resources = memory_plan(self.matrix.shape, self.matrix.nnz, args.rank)
        if "EASE" in args.baselines and "robustness" in args.suites:
            check_ease(resources)
        self.raw_users = np.asarray(mapping["raw_user_ids"])
        if any(s in args.suites for s in ["hybrid", "natural"]) and self.features is None:
            print("No independent item metadata: hybrid/natural suites will be skipped.", flush=True)
        self.out = args.output
        self.out.mkdir(parents=True, exist_ok=True)
        if any(self.out.iterdir()):
            raise FileExistsError(f"Choose a new or empty output directory: {self.out}")
        self.manifest = {
            "schema": 3,
            "dataset": DATASETS[args.dataset],
            "dataset_key": args.dataset,
            "shape": list(self.matrix.shape),
            "nnz": self.matrix.nnz,
            "subset": bool(args.max_users or args.max_items),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "protocol": {
                "split": "random per-user one validation + one test event; >=1 train event",
                "noise": "after split; train only; additions exclude validation AND test",
                "sampling": "uniform without replacement over all allowed zero pairs; legacy only in sampling control",
                "candidates": "full selected catalog; mask ORIGINAL train UNION observed noisy train",
                "selection": "clean validation NDCG@20 only; freeze across noise levels; no validation refit",
                "research_budget": "same lambda x alpha grid for all five methods; trim fraction fixed",
                "hybrid": "all feature variants share CF method's validation-selected lambda/alpha; same regularization",
                "natural": "fit whole cohort; stratify by unshortened train degree, not naturally new users",
                "detection": "labels identify injected events only; compare 1-w, final squared error, and weight-generating error",
                "intervals": "paired crossed user/seed bootstrap, same sampled users and seeds for both methods",
            },
            "limitations": [
                "original events are not verified clean",
                "random split is not temporal generalization",
                "mixture membership is not verified noise probability",
                "weighting claims limited to ResearchAE",
                "catalog caps use pre-split popularity",
            ],
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "skipped_suites": [
                s for s in ["hybrid", "natural"] if s in args.suites and self.features is None
            ],
            "completed_runs": 0,
            "status": "running",
            **mapping,
            "resources": resources,
        }
        for package in ["torch", "lightfm"]:
            try:
                self.manifest["versions"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        with (self.out / "manifest.json").open("x") as stream:
            json.dump(self.manifest, stream, indent=2)
        (self.out / "users").mkdir()
        self.rows, self.tuning, self.groups, self.diagnostics, self.noise_rows = [], [], [], [], []
        self.recorded_noise = set()

    def save_manifest(self):
        temporary = self.out / "manifest.tmp"
        temporary.write_text(json.dumps(self.manifest, indent=2), encoding="utf-8")
        temporary.replace(self.out / "manifest.json")

    def tune(self, method, ds, seed, *, train=None, name=None):
        args = self.args
        train = ds.train if train is None else train
        candidates = []
        for lam in args.lambdas:
            for alpha in args.zero_weights:
                config = dict(
                    rank=args.rank,
                    regularization=lam,
                    zero_weight=alpha,
                    method=method,
                    outer=args.outer,
                    trim=args.trim,
                    seed=seed,
                )
                model = ResearchAE(**config).fit(train)
                metric = evaluate(model, train, ds.validation, seen=ds.train)
                self.tuning.append(
                    {
                        "dataset": args.dataset,
                        "seed": seed,
                        "variant": name or method,
                        "lambda": lam,
                        "zero_weight": alpha,
                        "trim": args.trim,
                        "ndcg": metric.ndcg,
                    }
                )
                candidates.append((metric.ndcg, config))
        write_csv(self.out / "tuning.csv", self.tuning)
        best = max(candidates, key=lambda x: x[0])[1]
        old = [trial for trial in candidates if trial[1]["zero_weight"] in ORIGINAL_ALPHAS]
        return best, max(old, key=lambda x: x[0])[1] if old else None

    def baseline_configs(self, ds, seed):
        factories = {}
        for name in self.args.baselines:
            build = BASELINES[name]
            if name == "EASE":
                trials = [{"regularization": lam} for lam in self.args.lambdas]
            elif name == "SVD_AE":
                trials = [{"rank": rank, "seed": seed} for rank in self.args.baseline_ranks]
            elif name == "MultVAE":
                trials = [
                    dict(latent_dim=self.args.rank, hidden_dim=128, epochs=epochs, device="cpu", seed=seed)
                    for epochs in self.args.neural_epochs
                ]
            else:
                trials = [
                    dict(rank=self.args.rank, epochs=epochs, seed=seed, regularization=reg)
                    for epochs in self.args.neural_epochs
                    for reg in [1e-6, 1e-4]
                ]
            candidates = []
            for config in trials:
                metric = evaluate(build(**config).fit(ds.train), ds.train, ds.validation)
                candidates.append((metric.ndcg, config))
                self.tuning.append(
                    {
                        "dataset": self.args.dataset,
                        "seed": seed,
                        "variant": name,
                        "config": json.dumps(config),
                        "ndcg": metric.ndcg,
                    }
                )
            config = max(candidates, key=lambda x: x[0])[1]
            factories[name] = (build, config)
            write_csv(self.out / "tuning.csv", self.tuning)
        return factories

    def noise(self, ds, seed, level, noise_type="noisy_1", sampling="uniform"):
        train = inject_noise(
            ds.train,
            level,
            noise_type=noise_type,
            exclude=ds.validation + ds.test,
            seed=seed,
            sampling=sampling,
        )
        noise_key = (seed, level, sampling)
        if noise_type == "noisy_1" and level == 0.1 and noise_key not in self.recorded_noise:
            self.recorded_noise.add(noise_key)
            counts = np.asarray((train - ds.train).sum(1)).ravel()
            available = ds.n_items - np.asarray((ds.train + ds.validation + ds.test).sum(1)).ravel()
            expected = (train.nnz - ds.train.nnz) * available / available.sum()
            # Per-user counts allow checking ID-dependent sampling artifacts.
            for user, (count, mean) in enumerate(zip(counts, expected)):
                self.noise_rows.append(
                    {
                        "seed": seed,
                        "noise": level,
                        "sampling": sampling,
                        "user": self.raw_users[user].item(),
                        "added": int(count),
                        "uniform_expected": float(mean),
                    }
                )
            write_csv(self.out / "noise_counts.csv", self.noise_rows)
        return train

    def record(self, model, train, ds, meta, *, user_indices=None):
        start = perf_counter()
        model.fit(train)
        duration = perf_counter() - start
        mask = ds.train.maximum(train)
        result = evaluate(model, train, ds.test, seen=mask, return_users=True)
        run_id = len(self.rows)
        if user_indices is None:
            user_indices = np.arange(ds.n_users)
        meta = {"dataset": self.args.dataset, "population": "all", **meta}
        user_path = f"users/{run_id:05d}.npz"
        # Assign groups on the clean train split. Test only selects the target item.
        popularity = np.asarray(ds.train.sum(0)).ravel()
        degree = np.asarray(ds.train.sum(1)).ravel()
        item_groups = terciles(popularity)
        history_groups = terciles(degree)
        target_pop = np.asarray(ds.test @ item_groups).ravel().astype(int)
        np.savez_compressed(
            self.out / user_path,
            user_ids=self.raw_users[user_indices[result.user_ids]],
            ndcg=result.user_ndcg,
            recall=result.user_recall,
            train_degree=degree[result.user_ids],
            popularity_group=target_pop[result.user_ids],
            history_group=history_groups[result.user_ids],
        )
        row = {
            **meta,
            "run_id": run_id,
            "ndcg": result.ndcg,
            "recall": result.recall,
            "train_seconds": duration,
            "inference_seconds": result.inference_seconds,
            "users": result.users_evaluated,
            "user_metrics": user_path,
        }
        if isinstance(model, ResearchAE):
            row.update(
                {
                    "lambda": model.regularization,
                    "alpha": model.zero_weight,
                    "weight_floor": model.weight_floor,
                    "rank": model.rank,
                }
            )
            rr, cc = train.nonzero()
            labels = np.asarray(ds.train[rr, cc]).ravel() == 0
            row.update(detection(labels, 1 - model.confidence_))
            for prefix, scores in [("error", model.errors_), ("weighting_error", model.weighting_errors_)]:
                row.update(
                    {
                        f"{prefix}_{key}": value
                        for key, value in detection(labels, scores).items()
                        if key != "prevalence"
                    }
                )
            if (
                meta["suite"] in {"robustness", "floor", "sampling", "crossfit"}
                and meta.get("noise") == 0.1
                and meta.get("noise_type", "noisy_1") == "noisy_1"
            ):
                self.record_weights(
                    model, meta, labels, popularity[cc], degree[rr], item_groups[cc], history_groups[rr]
                )

        memberships = [("popularity", target_pop), ("history", history_groups)]
        if meta["suite"] == "natural":
            memberships.append(("natural_history", np.digitize(degree, [5, 10, 20], right=True)))
        for axis, membership in memberships:
            for group in np.unique(membership):
                selected = membership[result.user_ids] == group
                if selected.any():
                    self.groups.append(
                        {
                            **meta,
                            "axis": axis,
                            "group": int(group),
                            "ndcg": float(result.user_ndcg[selected].mean()),
                            "recall": float(result.user_recall[selected].mean()),
                            "users": int(selected.sum()),
                        }
                    )
        self.rows.append(row)
        for name, records in [
            ("metrics", self.rows),
            ("groups", self.groups),
            ("diagnostics", self.diagnostics),
        ]:
            write_csv(self.out / f"{name}.csv", records)
        self.manifest["completed_runs"] = len(self.rows)
        self.save_manifest()
        print(f"{len(self.rows):04d} {meta} NDCG={result.ndcg:.5f}", flush=True)
        return model

    def record_weights(self, model, meta, labels, popularity, degree, pop_group, hist_group):
        for axis, values in [("popularity", pop_group), ("history", hist_group)]:
            for group in range(3):
                for added in [False, True]:
                    sel = (values == group) & (labels == added)
                    if not sel.any():
                        continue
                    w, e = model.confidence_[sel], model.weighting_errors_[sel]
                    self.diagnostics.append(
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
                            "mean_error": float(e.mean()),
                        }
                    )
        if meta["suite"] == "robustness":
            np.savez_compressed(
                self.out / f"weights_{meta['model']}_{meta['seed']}.npz",
                weights=model.confidence_,
                errors=model.errors_,
                weighting_errors=model.weighting_errors_,
                added=labels,
                popularity=popularity,
                history=degree,
                popularity_group=pop_group,
                history_group=hist_group,
            )

    def feature_suite(self, ds, seed, suite, train=None, length=None, user_indices=None):
        train = ds.train if train is None else train
        shuffled = self.features[np.random.default_rng(seed + 312).permutation(len(self.features))]
        base = {
            method: self.tune(method, ds, seed, train=train, name=f"{suite}/{length}/{method}")[0]
            for method in ["unit", "gaussian"]
        }
        variants = [
            ("CF unit", "unit", None, self.args.rank),
            ("CF weights", "gaussian", None, self.args.rank),
            ("Hybrid unit", "unit", self.features, self.args.rank),
            ("Hybrid weights", "gaussian", self.features, self.args.rank),
            ("Shuffled genres unit", "unit", shuffled, self.args.rank),
            ("Shuffled genres", "gaussian", shuffled, self.args.rank),
            ("CF matched dimension unit", "unit", None, self.args.rank + self.features.shape[1]),
            ("CF matched dimension", "gaussian", None, self.args.rank + self.features.shape[1]),
        ]
        meta = dict(suite=suite, seed=seed, population="eligible22" if suite == "hybrid" else "all")
        if length is not None:
            meta["history"] = length
        for name, method, features, rank in variants:
            config = {**base[method], "features": features, "rank": rank}
            self.record(ResearchAE(**config), train, ds, {**meta, "model": name}, user_indices=user_indices)
        self.record(
            GenreCosine(self.features),
            train,
            ds,
            {**meta, "model": "Genre cosine"},
            user_indices=user_indices,
        )
        if "LightFM" in self.args.baselines:
            # Shared validation-selected optimizer settings across CF/genres.
            trials = []
            for epochs in self.args.neural_epochs:
                model = LightFMBaseline(rank=self.args.rank, epochs=epochs, seed=seed).fit(train)
                metric = evaluate(model, train, ds.validation, seen=ds.train)
                trials.append((metric.ndcg, epochs))
                self.tuning.append(
                    {
                        "dataset": self.args.dataset,
                        "seed": seed,
                        "variant": f"{suite}/{length}/LightFM",
                        "epochs": epochs,
                        "ndcg": metric.ndcg,
                    }
                )
            epochs = max(trials, key=lambda x: x[0])[1]
            write_csv(self.out / "tuning.csv", self.tuning)
            for name, f in [("LightFM CF", None), ("LightFM genres", self.features)]:
                self.record(
                    LightFMBaseline(rank=self.args.rank, epochs=epochs, features=f, seed=seed),
                    train,
                    ds,
                    {**meta, "model": name},
                    user_indices=user_indices,
                )

    def run(self):
        args = self.args
        for seed in args.seeds:
            ds = split_interactions(self.matrix, seed=seed, name=args.dataset)
            split_dir = self.out / f"split_{seed}"
            split_dir.mkdir()
            for name in ["train", "validation", "test"]:
                sp.save_npz(split_dir / f"{name}.npz", getattr(ds, name))
            self.manifest.setdefault("splits", {})[str(seed)] = {
                name: matrix_hash(getattr(ds, name)) for name in ["train", "validation", "test"]
            }
            self.save_manifest()
            selected, original = {}, {}
            if not args.baseline_only and set(args.suites) - {"natural", "hybrid"}:
                for method in args.methods:
                    selected[method], original[method] = self.tune(method, ds, seed)
            if "robustness" in args.suites:
                self.robustness(ds, seed, selected)
            if self.features is not None:
                if "natural" in args.suites:
                    self.feature_suite(ds, seed, "natural")
                if "hybrid" in args.suites:
                    eligible = np.flatnonzero(np.diff(self.matrix.indptr) >= 22)
                    if len(eligible) >= 2:
                        cohort = InteractionDataset(
                            ds.train[eligible], ds.validation[eligible], ds.test[eligible], ds.name
                        )
                        for length in [5, 10, 20]:
                            self.feature_suite(
                                cohort, seed, "hybrid", shorten(cohort.train, length, seed), length, eligible
                            )
                    else:
                        print("No cohort with >=22 events: artificial-history suite skipped", flush=True)
            if selected:
                self.controls(ds, seed, selected, original)
        self.manifest["status"] = "complete"
        self.save_manifest()
        return self.rows

    def robustness(self, ds, seed, selected):
        models = {name: (ResearchAE, config) for name, config in selected.items()}
        models.update(self.baseline_configs(ds, seed))
        for noise_type in ["noisy_1", "noisy_0"]:
            for level in self.args.noise_levels:
                noisy = self.noise(ds, seed, level, noise_type)
                for name, (build, config) in models.items():
                    meta = dict(suite="robustness", model=name, seed=seed, noise_type=noise_type, noise=level)
                    self.record(build(**config), noisy, ds, meta)

    def controls(self, ds, seed, selected, original):
        args = self.args

        def corrupted(level):
            return inject_noise(
                ds.train, level, noise_type="noisy_1", exclude=ds.validation + ds.test, seed=seed
            )

        def record(suite, method, train, level, config, **details):
            meta = dict(suite=suite, model=method, seed=seed, noise=level, **details)
            self.record(ResearchAE(**config), train, ds, meta)

        if "stability" in args.suites or "crossfit" in args.suites:
            noisy = corrupted(0.1)

        if "stability" in args.suites:
            for method in MIXTURES:
                for initialization, mixture_seed in [("quantile", 0), ("random", 11), ("random", 29)]:
                    for outer in args.stability_iterations:
                        settings = dict(outer=outer, initialization=initialization, mixture_seed=mixture_seed)
                        record("stability", method, noisy, 0.1, selected[method] | settings, **settings)

        if "crossfit" in args.suites:
            for method in MIXTURES:
                for folds in [0, 3]:
                    config = selected[method] | {"crossfit": folds}
                    record("crossfit", method, noisy, 0.1, config, folds=folds)

        if "floor" in args.suites:
            for level in args.floor_noise_levels:
                train = corrupted(level)
                record("floor", "unit", train, level, selected["unit"], noise_type="noisy_1", floor=1.0)
                for floor in args.weight_floors:
                    config = selected["gaussian"] | {"weight_floor": floor}
                    record("floor", "gaussian", train, level, config, noise_type="noisy_1", floor=floor)

        if "sampling" in args.suites:
            for sampling in ["legacy", "uniform"]:
                train = self.noise(ds, seed, 0.1, sampling=sampling)
                for method in ["unit", "gaussian"]:
                    record("sampling", method, train, 0.1, selected[method], sampling=sampling)

        if "alpha" in args.suites:
            for grid, configs in [("original", original), ("expanded", selected)]:
                for method, config in configs.items():
                    if config is None:
                        raise ValueError("alpha suite needs at least one original-grid alpha")
                    for level in [0.0, 0.1, 0.2]:
                        record("alpha", method, corrupted(level), level, config, grid=grid)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=list(DATASETS), default="ml1m")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-users", type=int, default=0)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--min-events", type=int, default=3)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--outer", type=int, default=2)
    p.add_argument("--trim", type=float, default=0.1)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--lambdas", type=float, nargs="+", default=[1.0, 10.0])
    p.add_argument(
        "--zero-weights", type=float, nargs="+", default=[0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2]
    )
    p.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.15, 0.2])
    p.add_argument("--floor-noise-levels", type=float, nargs="+", default=[0.0, 0.1])
    p.add_argument("--weight-floors", type=float, nargs="+", default=[0.02, 0.1, 0.2, 0.5, 1.0])
    p.add_argument("--baseline-ranks", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--neural-epochs", type=int, nargs="+", default=[10, 30])
    p.add_argument("--baselines", nargs="*", choices=list(BASELINES), default=["EASE", "SVD_AE", "MultVAE"])
    p.add_argument(
        "--baseline-only", action="store_true", help="Only external baselines; requires --suites robustness"
    )
    p.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=METHODS,
        help="ResearchAE methods; a reduced list is supported only for robustness",
    )
    p.add_argument("--stability-iterations", type=int, nargs="+", default=[0, 1, 2, 5, 10])
    p.add_argument("--suites", nargs="+", choices=SUITES, default=SUITES)
    return p


def run(args):
    if args.baseline_only and (args.suites != ["robustness"] or not args.baselines):
        raise ValueError("baseline-only requires --suites robustness and nonempty --baselines")
    if len(args.methods) != len(set(args.methods)):
        raise ValueError("duplicate methods")
    if args.methods != METHODS and args.suites != ["robustness"]:
        raise ValueError("reduced methods require --suites robustness")
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("duplicate seeds")
    if args.outer < 0 or args.rank < 1 or any(not 0 < a < 1 for a in args.zero_weights):
        raise ValueError("invalid model grid")
    if any(not 0 <= n <= 1 for n in args.noise_levels + args.floor_noise_levels):
        raise ValueError("invalid noise level")
    if "LightFM" in args.baselines:
        importlib.import_module("lightfm")
    return Experiment(args).run()


if __name__ == "__main__":
    run(parser().parse_args())
