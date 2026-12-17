"""Compile the paper directly from the benchmark's audited CSV exports."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import typst

from ..evaluation.tables import read_csv
from ..experiments.protocol import DIRECTORIES, SEEDS, profiles

NAMES = {"amazon_beauty": "Amazon Beauty", "ml1m": "MovieLens-1M", "lastfm": "Last.fm"}
WEIGHTS = ("unit", "trim", "gaussian", "student", "cauchy")
HYBRIDS = {
    "CF unit": "CF · unit",
    "CF weights": "CF · gaussian",
    "Hybrid unit": "Жанры · unit",
    "Hybrid weights": "Жанры · gaussian",
    "Shuffled genres unit": "Перестановка · unit",
    "Shuffled genres": "Перестановка · gaussian",
    "CF matched dimension unit": "Расширенная CF · unit",
    "CF matched dimension": "Расширенная CF · gaussian",
    "Genre cosine": "Косинус по жанрам",
    "LightFM CF": "LightFM",
    "LightFM genres": "LightFM с жанрами",
}


def number(value, digits=5):
    return f"{float(value):.{digits}f}".replace(".", ",").replace("-", "−")


def pair(row):
    return number(row["ndcg_mean"], 4) + " / " + number(row["recall_mean"], 4)


def interval(row):
    return [number(row[key], 6) for key in ("delta", "ci_low", "ci_high")]


def one(rows, **conditions):
    hits = [row for row in rows if all(row[k] == str(v) for k, v in conditions.items())]
    if len(hits) != 1:
        raise ValueError(f"Expected one result for {conditions}, found {len(hits)}")
    return hits[0]


def robustness(rows, subset):
    values = [r for r in rows if r["suite"] == "robustness"]
    levels = (5, 10, 15, 20) if subset else (10, 20)
    levels = (0, *levels, *(-v for v in levels))

    def cell(model, level):
        return one(
            values, model=model, noise_type="noisy_0" if level < 0 else "noisy_1", noise=abs(level) / 100
        )

    models = sorted(
        (*WEIGHTS, "EASE", "SVD_AE", "LightFM", "MultVAE"), key=lambda m: -float(cell(m, 0)["ndcg_mean"])
    )
    result = {"levels": ["Без шума" if not v else f"{v:+d}%".replace("-", "−") for v in levels]}
    for metric in ("ndcg", "recall"):
        table = []
        for model in models:
            cells = []
            for v in levels:
                r = cell(model, v)
                value = number(r[metric + "_mean"], 4 if subset else 5)
                if not subset:
                    value += " ± " + number(r[metric + "_sd"], 4)
                cells.append(value)
            table.append([model.replace("_", "-"), *cells])
        result[metric] = table
    result["detection"] = [
        [
            model,
            *[
                number(cell(model, 10)[k + "_mean"], 4)
                for k in (
                    "auroc",
                    "ap",
                    "error_auroc",
                    "error_ap",
                    "weighting_error_auroc",
                    "weighting_error_ap",
                )
            ],
        ]
        for model in WEIGHTS
    ]
    clean = cell(models[0], 0)
    result["winner"] = [
        models[0].replace("_", "-"),
        *[number(cell(models[0], v)["ndcg_mean"]) for v in levels],
    ]
    result["loss"] = [
        100 * (1 - float(cell(models[0], v)["ndcg_mean"]) / float(clean["ndcg_mean"])) for v in (20, -20)
    ]
    return result


def controls(rows):
    def score(suite, model, **kwargs):
        return pair(one(rows, suite=suite, model=model, **kwargs))

    stability = [
        [
            f"{model} · {label}",
            *[score("stability", model, mixture_seed=seed, outer=n) for n in (0, 1, 2, 5, 10)],
        ]
        for model in WEIGHTS[2:]
        for label, seed in (("Q", 0), ("A", 11), ("B", 29))
    ]
    alpha = [
        [
            model,
            *[
                score("alpha", model, grid=grid, noise=v)
                for grid in ("original", "expanded")
                for v in (0.0, 0.1, 0.2)
            ],
        ]
        for model in WEIGHTS
    ]
    floors = [
        [model + " · " + number(floor, 2), *[score("floor", model, floor=floor, noise=v) for v in (0.0, 0.1)]]
        for model, floor in [("unit", 1.0), *(("gaussian", v) for v in (0.02, 0.1, 0.2, 0.5, 1.0))]
    ]
    crossfit = [[m, *[score("crossfit", m, folds=k) for k in (0, 3)]] for m in WEIGHTS[2:]]
    sampling = [
        [m, *[score("sampling", m, sampling=k) for k in ("uniform", "popularity")]]
        for m in ("unit", "gaussian")
    ]
    return dict(stability=stability, alpha=alpha, floors=floors, crossfit=crossfit, sampling=sampling)


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def paper_data(root):
    catalogs, hybrid = [], []
    attachments = defaultdict(list)
    for dataset, directory in DIRECTORIES.items():
        folder = root / directory
        tables = {False: [], True: []}
        contrasts = []
        for profile in profiles(dataset):
            base = folder / profile
            coverage_rows = read_csv(base / "coverage.csv")
            if len(coverage_rows) != 1:
                raise ValueError(f"Expected a single benchmark protocol in {base}")
            coverage = coverage_rows[0]
            path = base / coverage["protocol"]
            summary = read_csv(path / "summary.csv")
            subset = profile == "subset"
            if (
                not summary
                or any(int(r["n_seeds"]) != len(SEEDS) for r in summary)
                or len(summary) * len(SEEDS) != int(coverage["evaluations"])
                or not coverage["protocol"].startswith(dataset + ("-subset-" if subset else "-full-"))
            ):
                raise ValueError(f"Incomplete or mismatched results in {path}")
            tables[subset].extend(summary)
            for name in ("summary", "group_summary", "weight_diagnostics", "paired_intervals"):
                rows = summary if name == "summary" else read_csv(path / (name + ".csv"))
                attachments[name].extend(dict(dataset=dataset, profile=profile, **r) for r in rows)
                if name == "paired_intervals" and not subset:
                    contrasts.extend(rows)

        catalog = {"name": NAMES[dataset], "scopes": []}
        for subset, rows in tables.items():
            catalog["scopes"].append(dict(subset=subset, **robustness(rows, subset), **controls(rows)))
            if dataset == "ml1m":
                hybrid.append(
                    [
                        [
                            label,
                            *[
                                pair(one(rows, suite="hybrid" if h else "natural", model=m, history=h))
                                for h in ("5", "10", "20", "")
                            ],
                        ]
                        for m, label in HYBRIDS.items()
                    ]
                )
        svd = read_csv(folder / "svd_vs_ease.csv")
        for r in svd:
            attachments["paired_intervals"].append(
                dict(
                    dataset=dataset,
                    profile="focused+ease",
                    suite="robustness",
                    population="all",
                    model="SVD_AE",
                    reference="EASE",
                    metric="ndcg",
                    comparison="SVD_AE - EASE",
                    contrast="difference",
                    group="all",
                    status="ok",
                    **r,
                )
            )
        catalog["svd"] = [interval(one(svd, noise_type="noisy_1", noise=v)) for v in (0.0, 0.2)]
        catalog["gaussian"] = interval(
            one(
                contrasts,
                suite="robustness",
                model="gaussian",
                noise_type="noisy_1",
                noise=0.2,
                group="all",
                contrast="difference",
            )
        )
        catalog["noise"] = [
            [label, *[number(r[k + "_mean"], 5 if k == "ndcg" else 3) for k in ("auroc", "ap", "ndcg")]]
            for key, label in (("uniform", "Равномерно"), ("popularity", "По популярности"))
            for r in [one(tables[False], suite="sampling", model="gaussian", sampling=key)]
        ]
        catalogs.append(catalog)
    return {
        "catalogs": catalogs,
        "hybrid": hybrid,
        "files": {name + ".csv": csv_text(rows) for name, rows in attachments.items()},
    }


def build_article(root):
    data = paper_data(root)
    pdf = typst.compile(
        str(Path(__file__).with_suffix(".typ")), sys_inputs={"data": json.dumps(data, ensure_ascii=False)}
    )
    destination = root / "article.pdf"
    temporary = destination.with_suffix(".pdf.tmp")
    temporary.write_bytes(pdf)
    temporary.replace(destination)
    print(f"Saved paper: {destination}")
    return destination


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, nargs="?", default=Path("output"))
    build_article(cli.parse_args().output)
