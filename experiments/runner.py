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

from ..data import InteractionDataset, inject_noise, shorten, split_interactions
from ..data.benchmark import DATASETS, load_benchmark, matrix_hash
from ..evaluation.metrics import detection, evaluate, terciles
from ..evaluation.tables import write_csv
from ..models import ResearchAE
from .hybrid import feature_suite
from .resources import check_ease, memory_plan
from .robustness import MIXTURES, controls, robustness
from .selection import BASELINES, tune

METHODS = ["unit", "trim", *MIXTURES]
SUITES = ["robustness", "hybrid", "natural", "stability", "crossfit", "floor", "sampling", "alpha"]


class Experiment:
    def __init__(self, args):
        self.args = args
        loaded = load_benchmark(
            args.data,
            args.dataset,
            args.max_users,
            args.max_items,
            args.min_events,
            with_timestamps=args.split == "temporal",
        )
        self.matrix, self.features, mapping = loaded[:3]
        self.timestamps = loaded[3] if args.split == "temporal" else None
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
                "split": (
                    "per-user latest positive per pair, last event test, penultimate validation, seeded tie break"
                    if self.timestamps is not None
                    else "random per-user one validation + one test event; >=1 train event"
                ),
                "noise": "after split; train only; additions exclude validation AND test",
                "sampling": (
                    "without replacement, item probability per allowed pair proportional to train count + 1"
                    if args.sampling == "popularity"
                    else "uniform without replacement over allowed pairs"
                ),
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
                "per-user split, no global time cutoff"
                if self.timestamps is not None
                else "random split is not temporal generalization",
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

    def noise(self, ds, seed, level, noise_type="noisy_1", sampling=None):
        sampling = sampling or self.args.sampling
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

    def run(self):
        args = self.args
        for seed in args.seeds:
            ds = split_interactions(self.matrix, seed=seed, name=args.dataset, timestamps=self.timestamps)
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
                    selected[method], original[method] = tune(self, method, ds, seed)
            if "robustness" in args.suites:
                robustness(self, ds, seed, selected)
            if self.features is not None:
                if "natural" in args.suites:
                    feature_suite(self, ds, seed, "natural")
                if "hybrid" in args.suites:
                    eligible = np.flatnonzero(np.diff(self.matrix.indptr) >= 22)
                    if len(eligible) >= 2:
                        cohort = InteractionDataset(
                            ds.train[eligible], ds.validation[eligible], ds.test[eligible], ds.name
                        )
                        for length in [5, 10, 20]:
                            feature_suite(
                                self,
                                cohort,
                                seed,
                                "hybrid",
                                shorten(cohort.train, length, seed),
                                length,
                                eligible,
                            )
                    else:
                        print("No cohort with >=22 events: artificial-history suite skipped", flush=True)
            if selected:
                controls(self, ds, seed, selected, original)
        self.manifest["status"] = "complete"
        self.save_manifest()
        return self.rows


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split",
        choices=["random", "temporal"],
        help="hold out the last two events per user by default, random for Last.fm",
    )
    p.add_argument(
        "--sampling",
        choices=["uniform", "popularity"],
        default="popularity",
        help="distribution for added interactions",
    )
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
    if args.split is None:
        args.split = "random" if args.dataset == "lastfm" else "temporal"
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
