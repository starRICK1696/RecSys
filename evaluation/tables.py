"""CSV tables shared by experiment runners and reports."""

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Different suites contribute different columns.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(
    rows: list[dict[str, Any]], dimensions: Sequence[str], metrics: Sequence[str]
) -> list[dict[str, Any]]:
    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(field, "") for field in dimensions)].append(row)
    result = []
    for identity, values in buckets.items():
        record = dict(zip(dimensions, identity))
        record["n_seeds"] = len({row["seed"] for row in values})
        for metric in metrics:
            numbers = [float(row[metric]) for row in values if row.get(metric, "") not in ("", None)]
            record[metric + "_mean"] = float(np.mean(numbers)) if numbers else ""
            record[metric + "_sd"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else ""
        result.append(record)
    return result
