"""Compare models evaluated on the same splits and noise protocol."""

from __future__ import annotations

import json

import numpy as np
import scipy.sparse as sp
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..data.benchmark import DATASETS, matrix_hash
from ..evaluation.statistics import align_user_metrics, paired_bootstrap
from ..evaluation.tables import read_csv, summarize, write_csv
from ..experiments.protocol import DIRECTORIES, ROBUSTNESS_MODELS, SEEDS, SPLITS

NOISE = {"noisy_1": "Добавление событий", "noisy_0": "Удаление событий"}


def best_validation_seed(trials):
    """Use one common seed for every model, with the smaller seed breaking ties."""
    scores = {}
    for trial in trials:
        if trial["variant"] == "SVD_AE":
            seed = int(trial["seed"])
            scores[seed] = max(scores.get(seed, -np.inf), float(trial["ndcg"]))
    if set(scores) != set(SEEDS) or not np.isfinite(list(scores.values())).all():
        raise ValueError("Missing or invalid SVD-AE validation scores")
    return max(SEEDS, key=scores.get), scores


def collect(root, dataset):
    metrics, trials = [], []
    paired = {}
    masks = []
    for seed in SEEDS:
        reference = None
        predictions = {}
        for profile, models in ROBUSTNESS_MODELS.items():
            path = root / profile / str(seed)
            manifest = json.loads((path / "manifest.json").read_text())
            args = manifest["args"]
            if (
                manifest["status"] != "complete"
                or manifest["subset"]
                or manifest["dataset_key"] != dataset
                or args["seeds"] != [seed]
                or args["split"] != SPLITS[dataset]
                or args["sampling"] != "popularity"
            ):
                raise ValueError(f"Unexpected {dataset} protocol in {path}")
            hashes = {
                part: matrix_hash(sp.load_npz(path / f"split_{seed}" / f"{part}.npz"))
                for part in ("train", "validation", "test")
            }
            identity = (
                manifest["source_files"],
                manifest["raw_user_ids"],
                manifest["raw_item_ids"],
                manifest["protocol"],
                hashes,
            )
            if hashes != manifest["splits"][str(seed)] or (reference is not None and reference != identity):
                raise ValueError(f"Incompatible clean split in {path}")
            reference = identity
            expected = {(m, kind, ratio) for m in models for kind in NOISE for ratio in (0.0, 0.1, 0.2)}
            for row in read_csv(path / "metrics.csv"):
                cell = row["model"], row["noise_type"], float(row["noise"])
                if row["suite"] != "robustness" or int(row["seed"]) != seed or cell not in expected:
                    raise ValueError(f"Unexpected condition in {path}: {cell}")
                expected.remove(cell)
                metrics.append(
                    {k: row[k] for k in ("seed", "model", "noise_type", "noise", "ndcg", "recall")}
                )
                model, kind, ratio = cell
                if model in {"SVD_AE", "EASE"}:
                    with np.load(path / row["user_metrics"]) as saved:
                        users = {k: saved[k] for k in ("user_ids", "ndcg")}
                    predictions.setdefault((kind, ratio), {})[model] = users
            if expected:
                raise ValueError(f"Missing conditions in {path}: {expected}")
            if profile == "focused":
                trials.extend(read_csv(path / "tuning.csv"))
        test = sp.load_npz(path / f"split_{seed}" / "test.npz")
        order = np.argsort(manifest["raw_user_ids"])
        masks.append(np.diff(test.indptr)[order] > 0)
        expected_ids = np.asarray(manifest["raw_user_ids"])[order][masks[-1]]
        for condition, models in predictions.items():
            ids, delta = align_user_metrics(models["SVD_AE"], models["EASE"])
            if not np.array_equal(ids, expected_ids):
                raise ValueError(f"Unexpected user cohort for {dataset}, seed {seed}")
            aligned = np.zeros(len(order))
            aligned[masks[-1]] = delta
            paired.setdefault(condition, []).append(aligned)
    masks = np.asarray(masks)
    active = masks.any(axis=0)
    contrasts = [
        {"noise_type": kind, "noise": ratio, **paired_bootstrap(np.asarray(deltas)[:, active], masks=masks[:, active], samples=1000)}
        for (kind, ratio), deltas in paired.items()
    ]
    return metrics, trials, contrasts


def draw(rows, destination, name, seed=None):
    levels = (0.0, 0.1, 0.2)
    colors = ("#385274", "#00877a", "#cc542f")
    selected = [r for r in rows if seed is None or int(r["seed"]) == seed]
    summary = summarize(selected, ("model", "noise_type", "noise"), ("ndcg", "recall"))
    cells = {(r["model"], r["noise_type"], float(r["noise"])): r for r in summary}
    models = sorted({r["model"] for r in rows}, key=lambda m: -cells[m, "noisy_1", 0]["ndcg_mean"])
    y = np.arange(len(models))
    fig = Figure(figsize=(12, 9.5), facecolor="#fafafa")
    axes = fig.subplots(2, 2, sharey=True, sharex="row")
    fig.subplots_adjust(left=0.115, right=0.97, bottom=0.06, top=0.82, wspace=0.06, hspace=0.23)
    fig.text(0.035, 0.945, f"{name}   /   Полный каталог", fontsize=19, weight="bold", color="#142944")
    subtitle = (
        "Точки — средние по запускам, отрезки — ± одно стандартное отклонение."
        if seed is None
        else "Запуск выбран по лучшему NDCG@20 SVD-AE на чистой валидации."
    )
    fig.text(0.035, 0.907, subtitle, fontsize=11, color="#385274")
    handles = [
        Line2D([], [], marker="o", color=c, linestyle="", label=label)
        for c, label in zip(colors, ("Без шума", "10% истории", "20% истории"))
    ]
    fig.legend(handles=handles, frameon=False, loc="upper right", ncol=3, bbox_to_anchor=(0.98, 0.948))
    for i, metric in enumerate(("ndcg", "recall")):
        for j, (kind, title) in enumerate(NOISE.items()):
            ax = axes[i, j]
            ax.set_facecolor("#fafafa")
            ax.set_title(f"{metric.upper()}@20   ·   {title}", loc="left", fontsize=12, pad=9)
            for k, (level, color) in enumerate(zip(levels, colors)):
                series = [cells[m, kind, level] for m in models]
                means = [r[metric + "_mean"] for r in series]
                errors = [r[metric + "_sd"] for r in series] if seed is None else None
                ax.errorbar(means, y + (k - 1) * 0.23, xerr=errors, fmt="o", ms=4, color=color, capsize=2)
            ax.set_yticks(y, [m.replace("_", "-") for m in models])
            ax.set_ylim(len(y) - 0.45, -0.55)
            ax.tick_params(length=0, pad=6, colors="#344659")
            ax.grid(axis="x", color="#dce2e5")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
        axes[i, 0].set_xlim(left=0)
    fig.savefig(destination, dpi=160)


def build(root, out, dataset="amazon_beauty"):
    name = DATASETS[dataset]
    rows, trials, contrasts = collect(root, dataset)
    seed, scores = best_validation_seed(trials)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "robustness.csv", rows)
    write_csv(out / "svd_vs_ease.csv", contrasts)
    write_csv(
        out / "validation.csv",
        [{"seed": s, "svd_validation_ndcg": scores[s], "selected": s == seed} for s in SEEDS],
    )
    summary = summarize(rows, ("model", "noise_type", "noise"), ("ndcg", "recall"))
    write_csv(out / "summary.csv", summary)
    draw(rows, out / "mean.png", name)
    draw(rows, out / "selected.png", name, seed)


def overview(out, subset_only=False):
    if subset_only:
        return
    rows = [
        {"dataset": dataset, **row}
        for dataset, directory in DIRECTORIES.items()
        for row in read_csv(out / directory / "summary.csv")
    ]
    write_csv(out / "summary.csv", rows)
    from .article import build_article

    build_article(out)
