from __future__ import annotations

import numpy as np

from ..evaluation.metrics import evaluate
from ..evaluation.tables import write_csv
from ..models import GenreCosine, LightFMBaseline, ResearchAE
from .selection import tune


def feature_suite(experiment, ds, seed, suite, train=None, length=None, user_indices=None):
    train = ds.train if train is None else train
    shuffled = experiment.features[np.random.default_rng(seed + 312).permutation(len(experiment.features))]
    base = {
        method: tune(experiment, method, ds, seed, train=train, name=f"{suite}/{length}/{method}")[0]
        for method in ["unit", "gaussian"]
    }
    variants = [
        ("CF unit", "unit", None, experiment.args.rank),
        ("CF weights", "gaussian", None, experiment.args.rank),
        ("Hybrid unit", "unit", experiment.features, experiment.args.rank),
        ("Hybrid weights", "gaussian", experiment.features, experiment.args.rank),
        ("Shuffled genres unit", "unit", shuffled, experiment.args.rank),
        ("Shuffled genres", "gaussian", shuffled, experiment.args.rank),
        ("CF matched dimension unit", "unit", None, experiment.args.rank + experiment.features.shape[1]),
        ("CF matched dimension", "gaussian", None, experiment.args.rank + experiment.features.shape[1]),
    ]
    meta = dict(suite=suite, seed=seed, population="eligible22" if suite == "hybrid" else "all")
    if length is not None:
        meta["history"] = length
    for name, method, features, rank in variants:
        config = {**base[method], "features": features, "rank": rank}
        experiment.record(ResearchAE(**config), train, ds, {**meta, "model": name}, user_indices=user_indices)
    experiment.record(
        GenreCosine(experiment.features),
        train,
        ds,
        {**meta, "model": "Genre cosine"},
        user_indices=user_indices,
    )
    if "LightFM" in experiment.args.baselines:
        # Shared validation-selected optimizer settings across CF/genres.
        trials = []
        for epochs in experiment.args.neural_epochs:
            model = LightFMBaseline(rank=experiment.args.rank, epochs=epochs, seed=seed).fit(train)
            metric = evaluate(model, train, ds.validation, seen=ds.train)
            trials.append((metric.ndcg, epochs))
            experiment.tuning.append(
                {
                    "dataset": experiment.args.dataset,
                    "seed": seed,
                    "variant": f"{suite}/{length}/LightFM",
                    "epochs": epochs,
                    "ndcg": metric.ndcg,
                }
            )
        epochs = max(trials, key=lambda x: x[0])[1]
        write_csv(experiment.out / "tuning.csv", experiment.tuning)
        for name, f in [("LightFM CF", None), ("LightFM genres", experiment.features)]:
            experiment.record(
                LightFMBaseline(rank=experiment.args.rank, epochs=epochs, features=f, seed=seed),
                train,
                ds,
                {**meta, "model": name},
                user_indices=user_indices,
            )
