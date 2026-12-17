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
        for condition, models in predictions.items():
            ids, delta = align_user_metrics(models["SVD_AE"], models["EASE"])
            if not np.array_equal(ids, np.sort(manifest["raw_user_ids"])):
                raise ValueError(f"Unexpected user cohort for {dataset}, seed {seed}")
            paired.setdefault(condition, []).append(delta)
    contrasts = [
        {"noise_type": kind, "noise": ratio, **paired_bootstrap(deltas, samples=1000)}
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
        else "Разбиение выбрано по лучшему NDCG@20 SVD-AE на чистой валидации."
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
    if SPLITS[dataset] == "temporal":
        split = (
            "Для каждого пользователя последнее событие оставили для теста, предпоследнее для валидации. "
            "При совпадении времени порядок определяли случайно."
        )
    else:
        split = (
            "В Last.fm есть только суммарные прослушивания. У каждого пользователя случайно выбрали "
            "по одному исполнителю для валидации и теста."
        )
    genre = (
        '<li><a href="hybrid/index.html">Жанры фильмов и длина истории</a></li>' if dataset == "ml1m" else ""
    )
    clean = next(r for r in contrasts if r["noise"] == 0)
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{name} — качество рекомендаций</title>
<style>body{{max-width:1080px;margin:36px auto;padding:0 20px;font:17px/1.5 system-ui;color:#142944}}
img{{width:100%}}a{{color:#006d65}}nav{{display:flex;flex-wrap:wrap;gap:18px}}</style>
<h1>Как меняется качество рекомендаций на {name}</h1>
<p>{split} Новые пары выбирали без повторов с весом, равным числу взаимодействий
с объектом в обучающей выборке плюс один. Удаляли события равновероятно.</p>
<p>Все девять моделей оценены на одних и тех же разбиениях. У моделей разный бюджет подбора параметров.
На полном каталоге LightFM и MultVAE обучались по три эпохи, для EASE использовали λ = 10.
При добавлении шума меняется и список исключённых из рекомендаций объектов.</p>
<nav><a href="summary.csv">Средние и разброс</a><a href="robustness.csv">Метрики по запускам</a>
<a href="validation.csv">Выбор разбиения</a></nav>
<img src="mean.png" alt="Средние NDCG и Recall для девяти моделей">
<p>На чистой истории разность NDCG@20 между SVD-AE и EASE составляет {clean["delta"]:+.5f}.
Парный 95%-й бутстрэп-интервал по пользователям и разбиениям
от {clean["ci_low"]:+.5f} до {clean["ci_high"]:+.5f}.
<a href="svd_vs_ease.csv">Разность SVD-AE − EASE при всех уровнях шума</a>.</p>
<details><summary>Разбиение с лучшим NDCG@20 SVD-AE на чистой валидации</summary>
<img src="selected.png" alt="Сравнение моделей на выбранном разбиении"></details>
<h2>Подробные результаты</h2>
<ul><li><a href="focused/index.html">unit, gaussian и SVD-AE</a></li>
<li><a href="extra/index.html">trim, student, cauchy, LightFM и MultVAE</a></li>
<li><a href="ease/index.html">EASE</a></li>
<li><a href="controls/index.html">Выбор весов, распределение шума и устойчивость обучения</a></li>
{genre}
<li><a href="subset/index.html">Подвыборка из 240 пользователей и 600 объектов</a></li></ul></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")


def overview(out, subset_only=False):
    """Keep the catalogs separate. Report the same three conditions for each model."""
    sections = []
    combined = []
    for dataset, directory in DIRECTORIES.items():
        name = DATASETS[dataset]
        if subset_only:
            sections.append(f'<h2><a href="{directory}/subset/index.html">{name}</a></h2>')
            continue
        rows = read_csv(out / directory / "summary.csv")
        combined.extend({"dataset": dataset, **row} for row in rows)
        cells = {(r["model"], r["noise_type"], float(r["noise"])): r for r in rows}
        models = sorted({r["model"] for r in rows}, key=lambda m: -float(cells[m, "noisy_1", 0]["ndcg_mean"]))
        table = []
        for model in models:
            values = [
                float(cells[model, kind, level][metric + "_mean"])
                for metric in ("ndcg", "recall")
                for kind, level in (("noisy_1", 0), ("noisy_1", 0.2), ("noisy_0", 0.2))
            ]
            numbers = "".join(f"<td>{value:.5f}</td>" for value in values)
            table.append(f"<tr><th>{model.replace('_', '-')}</th>{numbers}</tr>")
        split = "По времени" if SPLITS[dataset] == "temporal" else "Случайное разбиение"
        sections.append(f"""<section><h2>{name}</h2><p>{split} ·
<a href="{directory}/index.html">Графики и контрольные эксперименты</a> ·
<a href="{directory}/summary.csv">Все уровни шума</a></p>
<div><table><thead><tr><th></th><th colspan="3">NDCG@20</th><th colspan="3">Recall@20</th></tr>
<tr><th>Модель</th>{"<th>Без шума</th><th>+20%</th><th>−20%</th>" * 2}</tr></thead>
<tbody>{"".join(table)}</tbody></table></div></section>""")
    if subset_only:
        intro = "Подвыборки по 240 пользователей и 600 объектов."
    else:
        write_csv(out / "summary.csv", combined)
        intro = """Средние по запускам на полном каталоге каждого набора. В столбцах +20% добавлены
новые взаимодействия с учётом популярности, в −20% случайно удалены известные.
Сравнивайте модели внутри набора. Размер каталогов и способ разбиения различаются.
<a href="summary.csv">Скачать общую таблицу</a>"""
    html = f"""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Устойчивость рекомендаций</title>
<style>body{{font:16px/1.55 system-ui;color:#142944;max-width:980px;margin:40px auto;padding:0 18px}}
a{{color:#006d65}}h2{{margin:36px 0 0}}p{{max-width:820px}}div{{overflow:auto}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
th,td{{padding:7px 12px;text-align:right;border-bottom:1px solid #dfe7ea;white-space:nowrap}}
th:first-child{{text-align:left}}thead{{background:#edf3f6}}thead tr:first-child th{{text-align:center}}
tbody tr:hover{{background:#f0f9f8}}td:nth-child(5),th:nth-child(5){{border-left:2px solid #dfe7ea}}</style>
<h1>Как шум в истории влияет на рекомендации</h1><p>{intro}</p>{"".join(sections)}</html>"""
    (out / "index.html").write_text(html, encoding="utf-8")
