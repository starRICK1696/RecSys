"""Common settings for the final benchmark, including the original Beauty runs."""

SEEDS = range(42, 47)
DIRECTORIES = {"amazon_beauty": "beauty", "ml1m": "ml1m", "lastfm": "lastfm"}
SPLITS = {"amazon_beauty": "temporal", "ml1m": "temporal", "lastfm": "random"}
ROBUSTNESS_MODELS = {
    "focused": ("unit", "gaussian", "SVD_AE"),
    "extra": ("trim", "student", "cauchy", "LightFM", "MultVAE"),
    "ease": ("EASE",),
}

# The same search budgets and noise levels apply to each full catalog.
_GRID = "--lambdas 1 10 --zero-weights .005 .05"
_ROBUSTNESS = "--suites robustness --noise-levels 0 .1 .2"
PROFILES = {
    "subset": "--max-users 240 --max-items 600 --baselines EASE SVD_AE MultVAE LightFM",
    "focused": f"{_ROBUSTNESS} {_GRID} --methods unit gaussian --baselines SVD_AE",
    "extra": f"{_ROBUSTNESS} {_GRID} --methods trim student cauchy --baselines LightFM MultVAE --neural-epochs 3",
    "ease": f"{_ROBUSTNESS} --baseline-only --baselines EASE --lambdas 10",
    "controls": "--suites stability crossfit floor sampling alpha --baselines --lambdas 1 10 --zero-weights .0001 .005 .05 .2",
    "hybrid": f"--suites hybrid natural --baselines LightFM {_GRID} --neural-epochs 3",
}


def profiles(dataset, subset_only=False):
    if subset_only:
        return ["subset"]
    return [p for p in PROFILES if p != "hybrid" or dataset == "ml1m"]
