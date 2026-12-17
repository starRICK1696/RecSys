"""Combine the Beauty runs only after checking their splits and noise protocols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..data.benchmark import matrix_hash
from ..evaluation.tables import read_csv, summarize, write_csv

SEEDS = range(42, 47)
PROFILES = {
    "focused": ("unit", "gaussian", "SVD_AE"),
    "extra": ("trim", "student", "cauchy", "LightFM", "MultVAE"),
    "ease": ("EASE",),
}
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


def collect(root):
    metrics, trials = [], []
    for seed in SEEDS:
        reference = None
        for profile, models in PROFILES.items():
            path = root / profile / str(seed)
            manifest = json.loads((path / "manifest.json").read_text())
            args = manifest["args"]
            if (
                manifest["status"] != "complete"
                or manifest["subset"]
                or manifest["dataset_key"] != "amazon_beauty"
                or args["seeds"] != [seed]
                or args["split"] != "temporal"
                or args["sampling"] != "popularity"
            ):
                raise ValueError(f"Unexpected Beauty protocol in {path}")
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
            if expected:
                raise ValueError(f"Missing conditions in {path}: {expected}")
            if profile == "focused":
                trials.extend(read_csv(path / "tuning.csv"))
    return metrics, trials


def draw(rows, destination, seed=None):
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
    fig.text(0.035, 0.945, "Amazon Beauty   /   Полный каталог", fontsize=19, weight="bold", color="#142944")
    subtitle = (
        "Среднее по сидам 42–46. Отрезки показывают ± одно стандартное отклонение."
        if seed is None
        else f"Сид {seed} выбран по лучшему NDCG@20 SVD-AE на чистой валидации."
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
            ax.set_xlim(left=0)
            ax.tick_params(length=0, pad=6, colors="#344659")
            ax.grid(axis="x", color="#dce2e5")
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
    fig.savefig(destination, dpi=160)


def build(root, out):
    rows, trials = collect(root)
    seed, scores = best_validation_seed(trials)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "robustness.csv", rows)
    write_csv(
        out / "validation.csv",
        [{"seed": s, "svd_validation_ndcg": scores[s], "selected": s == seed} for s in SEEDS],
    )
    summary = summarize(rows, ("model", "noise_type", "noise"), ("ndcg", "recall"))
    write_csv(out / "summary.csv", summary)
    draw(rows, out / "mean.png")
    draw(rows, out / "selected.png", seed)
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Amazon Beauty — качество рекомендаций</title>
<style>body{{max-width:1080px;margin:36px auto;padding:0 20px;font:17px/1.5 system-ui;color:#142944}}
img{{width:100%}}a{{color:#006d65}}nav{{display:flex;flex-wrap:wrap;gap:18px}}</style>
<h1>Как меняется качество рекомендаций на Amazon Beauty</h1>
<p>Для каждого пользователя последнее событие оставили для теста, предпоследнее для валидации.
В пределах одного дня порядок определяет сид. Новые пары выбирали без повторов с весом,
равным числу оценок товара в обучающей выборке плюс один. Удаляли события равновероятно.</p>
<p>Все девять моделей оценены на одних и тех же разбиениях. У моделей разный бюджет подбора параметров.
На полном каталоге LightFM и MultVAE обучались по три эпохи, для EASE использовали λ = 10.
При добавлении шума меняется и список исключённых из рекомендаций товаров.</p>
<nav><a href="summary.csv">Средние и разброс</a><a href="robustness.csv">Все сиды</a>
<a href="validation.csv">Выбор сида</a></nav>
<img src="mean.png" alt="Средние NDCG и Recall для девяти моделей">
<details><summary>Отдельный пример для сида {seed}, лучшего по валидации SVD-AE</summary>
<img src="selected.png" alt="Сравнение моделей на выбранном разбиении"></details>
<h2>Подробные результаты</h2>
<p>В данных нет независимых признаков товаров для проверок hybrid и natural.</p>
<ul><li><a href="focused/index.html">unit, gaussian и SVD-AE</a></li>
<li><a href="extra/index.html">trim, student, cauchy, LightFM и MultVAE</a></li>
<li><a href="ease/index.html">EASE</a></li>
<li><a href="controls/index.html">Выбор весов, распределение шума и устойчивость обучения</a></li>
<li><a href="subset/index.html">Отдельный эксперимент на 240 пользователях и 600 товарах</a></li></ul></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.input, args.output)
