from __future__ import annotations

from ..models import ResearchAE
from .selection import baseline_configs

MIXTURES = ["gaussian", "student", "cauchy"]


def robustness(experiment, ds, seed, selected):
    models = {name: (ResearchAE, config) for name, config in selected.items()}
    models.update(baseline_configs(experiment, ds, seed))
    for noise_type in ["noisy_1", "noisy_0"]:
        for level in experiment.args.noise_levels:
            noisy = experiment.noise(ds, seed, level, noise_type)
            for name, (build, config) in models.items():
                meta = dict(suite="robustness", model=name, seed=seed, noise_type=noise_type, noise=level)
                experiment.record(build(**config), noisy, ds, meta)


def controls(experiment, ds, seed, selected, original):
    args = experiment.args

    def corrupted(level):
        return experiment.noise(ds, seed, level)

    def record(suite, method, train, level, config, **details):
        meta = dict(suite=suite, model=method, seed=seed, noise=level, **details)
        experiment.record(ResearchAE(**config), train, ds, meta)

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
        for sampling in ["uniform", "popularity"]:
            train = experiment.noise(ds, seed, 0.1, sampling=sampling)
            for method in ["unit", "gaussian"]:
                record("sampling", method, train, 0.1, selected[method], sampling=sampling)

    if "alpha" in args.suites:
        for grid, configs in [("original", original), ("expanded", selected)]:
            for method, config in configs.items():
                if config is None:
                    raise ValueError("alpha suite needs at least one original-grid alpha")
                for level in [0.0, 0.1, 0.2]:
                    record("alpha", method, corrupted(level), level, config, grid=grid)
