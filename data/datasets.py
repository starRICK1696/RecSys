from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Iterator, Literal

import numpy as np
import scipy.sparse as sp

from .split import InteractionDataset, _binary_csr, split_interactions


def generate_synthetic_graph(
    *,
    n_users: int = 2_000,
    n_items: int = 1_000,
    interactions_per_user: int = 30,
    n_topics: int = 24,
    user_concentration: float = 0.3,
    item_concentration: float = 0.05,
    seed: int = 42,
) -> sp.csr_matrix:
    """Sample implicit interactions from a Dirichlet-Categorical topic model.

    Each user has a Dirichlet-distributed preference over topics.  Each topic
    has a Dirichlet-distributed probability vector over items.  An interaction
    samples a topic from the user's distribution and then an item from that
    topic's distribution.  Repeated user-item draws are rejected, yielding
    exactly ``interactions_per_user`` distinct positives per user.  No latent
    score, dot product, or dense user-item probability matrix is computed.

    Smaller concentrations create more specialized users/topics.  This is a
    synthetic generative model, not a claim to reproduce ML-1M/Amazon Beauty statistics.
    """
    if min(n_users, n_items, interactions_per_user, n_topics) <= 0:
        raise ValueError("all graph dimensions must be positive")
    if interactions_per_user > n_items:
        raise ValueError("interactions_per_user cannot exceed n_items")
    if (
        not np.isfinite(user_concentration)
        or not np.isfinite(item_concentration)
        or user_concentration <= 0
        or item_concentration <= 0
    ):
        raise ValueError("Dirichlet concentrations must be positive")

    rng = np.random.default_rng(seed)
    topic_item_probabilities = rng.dirichlet(
        np.full(n_items, item_concentration, dtype=np.float64), size=n_topics
    )
    user_topic_probabilities = rng.dirichlet(
        np.full(n_topics, user_concentration, dtype=np.float64), size=n_users
    )
    topic_item_cdf = np.cumsum(topic_item_probabilities, axis=1)
    user_topic_cdf = np.cumsum(user_topic_probabilities, axis=1)
    topic_item_cdf[:, -1] = 1.0
    user_topic_cdf[:, -1] = 1.0

    rows = np.repeat(np.arange(n_users, dtype=np.int64), interactions_per_user)
    cols = np.empty(n_users * interactions_per_user, dtype=np.int64)
    for user in range(n_users):
        start = user * interactions_per_user
        seen = np.zeros(n_items, dtype=bool)
        chosen = 0
        proposals_seen = 0

        while chosen < interactions_per_user:
            # Draw several independent topic->item pairs at once.  Rejecting
            # duplicates implements sampling from the mixture without repeats.
            batch_size = max(32, 2 * (interactions_per_user - chosen))
            topics = np.searchsorted(user_topic_cdf[user], rng.random(batch_size), side="right")
            proposed_items = np.empty(batch_size, dtype=np.int64)
            for topic in np.unique(topics):
                positions = np.flatnonzero(topics == topic)
                proposed_items[positions] = np.searchsorted(
                    topic_item_cdf[topic], rng.random(positions.size), side="right"
                )

            for item in proposed_items:
                if not seen[item]:
                    seen[item] = True
                    cols[start + chosen] = item
                    chosen += 1
                    if chosen == interactions_per_user:
                        break
            proposals_seen += batch_size

            if proposals_seen > max(1_000, 20 * n_items) and chosen < interactions_per_user:
                # Dense requests can have very low rejection acceptance.  The
                # exact conditional mixture below finishes without stalling.
                while chosen < interactions_per_user:
                    available = np.flatnonzero(~seen)
                    remaining_mass = topic_item_probabilities[:, available].sum(axis=1)
                    topic_weights = user_topic_probabilities[user] * remaining_mass
                    topic_weights /= topic_weights.sum()
                    topic = int(rng.choice(n_topics, p=topic_weights))
                    item_weights = topic_item_probabilities[topic, available]
                    item_weights /= item_weights.sum()
                    chosen_item = int(rng.choice(available, p=item_weights))
                    seen[chosen_item] = True
                    cols[start + chosen] = chosen_item
                    chosen += 1

    return sp.csr_matrix(
        (np.ones(rows.size, dtype=np.float32), (rows, cols)),
        shape=(n_users, n_items),
    )


def _iter_delimited(
    path: Path,
    *,
    delimiter: str,
    user_column: str,
    item_column: str,
    rating_column: str | None,
    min_rating: float,
) -> Iterator[tuple[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        if delimiter == "::":
            header = stream.readline().strip().split(delimiter)
            has_header = user_column in header and item_column in header
            if not has_header:
                stream.seek(0)
                header = [user_column, item_column, rating_column or "rating", "timestamp"]
            for line in stream:
                values = line.rstrip("\n").split(delimiter)
                row = dict(zip(header, values))
                if rating_column is None or float(row[rating_column]) >= min_rating:
                    yield row[user_column], row[item_column]
            return
        reader = csv.DictReader(stream, delimiter=delimiter)
        for row in reader:
            if rating_column is None or float(row[rating_column]) >= min_rating:
                yield row[user_column], row[item_column]


def beauty_reviews(path: Path, min_rating: float) -> Iterator[tuple[str, str, int | None]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if float(row["overall"]) >= min_rating:
                yield str(row["reviewerID"]), str(row["asin"]), row.get("unixReviewTime")


def load_interaction_file(
    path: str | Path,
    *,
    format: Literal["csv", "tsv", "ml1m", "amazon_beauty"] = "csv",
    user_column: str = "user_id",
    item_column: str = "item_id",
    rating_column: str | None = "rating",
    min_rating: float | None = None,
) -> sp.csr_matrix:
    """Load CSV/TSV, MovieLens ``ratings.dat``, or Amazon Beauty review JSONL."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    if min_rating is None:
        min_rating = 4.0 if format == "amazon_beauty" else 0.0
    pairs: Iterator[tuple[str, str]]
    if format == "amazon_beauty":
        pairs = ((u, i) for u, i, _ in beauty_reviews(source, min_rating))
    else:
        delimiter = {"csv": ",", "tsv": "\t", "ml1m": "::"}[format]
        if format == "ml1m":
            user_column, item_column, rating_column = "user_id", "item_id", "rating"
        pairs = _iter_delimited(
            source,
            delimiter=delimiter,
            user_column=user_column,
            item_column=item_column,
            rating_column=rating_column,
            min_rating=min_rating,
        )

    user_map: dict[str, int] = {}
    item_map: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    for raw_user, raw_item in pairs:
        rows.append(user_map.setdefault(raw_user, len(user_map)))
        cols.append(item_map.setdefault(raw_item, len(item_map)))
    if not rows:
        raise ValueError(f"no interactions passed the filter in {source}")
    matrix = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(user_map), len(item_map)),
    )
    return _binary_csr(matrix)


def load_dataset(
    path: str | Path | None = None,
    *,
    format: Literal["synthetic", "npz", "csv", "tsv", "ml1m", "amazon_beauty"] = "synthetic",
    seed: int = 42,
    n_users: int = 2_000,
    n_items: int = 1_000,
    interactions_per_user: int = 30,
    n_topics: int = 24,
    user_concentration: float = 0.3,
    item_concentration: float = 0.05,
    min_rating: float | None = None,
) -> InteractionDataset:
    """Unified loader used by both scripts and notebooks."""
    if format == "synthetic":
        matrix = generate_synthetic_graph(
            n_users=n_users,
            n_items=n_items,
            interactions_per_user=interactions_per_user,
            n_topics=n_topics,
            user_concentration=user_concentration,
            item_concentration=item_concentration,
            seed=seed,
        )
        name = "synthetic_dirichlet"
    elif format == "npz":
        if path is None:
            raise ValueError("path is required for npz data")
        matrix = _binary_csr(sp.load_npz(path))
        name = Path(path).stem
    else:
        if path is None:
            raise ValueError(f"path is required for {format} data")
        matrix = load_interaction_file(path, format=format, min_rating=min_rating)
        name = Path(path).stem
    return split_interactions(matrix, seed=seed, name=name)
