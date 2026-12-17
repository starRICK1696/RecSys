from __future__ import annotations

import json

from ..evaluation.metrics import evaluate
from ..evaluation.tables import write_csv
from ..models import EASE, SVD_AE, LightFMBaseline, MultVAE, ResearchAE

BASELINES = {"EASE": EASE, "SVD_AE": SVD_AE, "MultVAE": MultVAE, "LightFM": LightFMBaseline}
ORIGINAL_ALPHAS = [0.005, 0.01, 0.05]


def tune(experiment, method, ds, seed, *, train=None, name=None):
    args = experiment.args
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
            experiment.tuning.append(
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
    write_csv(experiment.out / "tuning.csv", experiment.tuning)
    best = max(candidates, key=lambda x: x[0])[1]
    old = [trial for trial in candidates if trial[1]["zero_weight"] in ORIGINAL_ALPHAS]
    return best, max(old, key=lambda x: x[0])[1] if old else None


def baseline_configs(experiment, ds, seed):
    factories = {}
    for name in experiment.args.baselines:
        build = BASELINES[name]
        if name == "EASE":
            trials = [{"regularization": lam} for lam in experiment.args.lambdas]
        elif name == "SVD_AE":
            trials = [{"rank": rank, "seed": seed} for rank in experiment.args.baseline_ranks]
        elif name == "MultVAE":
            trials = [
                dict(latent_dim=experiment.args.rank, hidden_dim=128, epochs=epochs, device="cpu", seed=seed)
                for epochs in experiment.args.neural_epochs
            ]
        else:
            trials = [
                dict(rank=experiment.args.rank, epochs=epochs, seed=seed, regularization=reg)
                for epochs in experiment.args.neural_epochs
                for reg in [1e-6, 1e-4]
            ]
        candidates = []
        for config in trials:
            metric = evaluate(build(**config).fit(ds.train), ds.train, ds.validation)
            candidates.append((metric.ndcg, config))
            experiment.tuning.append(
                {
                    "dataset": experiment.args.dataset,
                    "seed": seed,
                    "variant": name,
                    "config": json.dumps(config),
                    "ndcg": metric.ndcg,
                }
            )
        config = max(candidates, key=lambda x: x[0])[1]
        factories[name] = (build, config)
        write_csv(experiment.out / "tuning.csv", experiment.tuning)
    return factories
