"""Three real-data sources with explicit ID alignment and provenance.

Yelp2018 is the public LightGCN implicit benchmark, NOT the raw Yelp JSONL
reader in data.py. Its supplied train/test edges are pooled and re-split.
Last.fm listening counts are binarized; user-generated tags are deliberately
not treated as independent item metadata (they could leak held-out events).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp

DATASETS = {
    "ml1m": "MovieLens-1M",
    "yelp2018": "Yelp2018 (LightGCN)",
    "lastfm": "Last.fm HetRec-2011",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matrix_hash(matrix):
    matrix = matrix.tocsr(copy=True)
    matrix.sort_indices()
    digest = hashlib.sha256()
    for array in [np.asarray(matrix.shape, dtype="<i8"), matrix.indptr.astype("<i8"),
                  matrix.indices.astype("<i8")]:
        digest.update(array.tobytes())
    return digest.hexdigest()


def load_benchmark(directory, dataset="ml1m", max_users=0, max_items=0,
                   min_events=3, selection_seed=1729):
    """Return binary interactions, optional metadata, and selected raw IDs.

    Catalog caps, when requested, use global positive counts *before* splitting
    and therefore define an exploratory cohort, not a held-out catalog study.
    No synthetic data or silently substituted source is used.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown benchmark: {dataset}")
    if max_users < 0 or max_items < 0 or min_events < 3:
        raise ValueError("caps must be nonnegative and min_events >= 3")
    directory = Path(directory)
    pairs, source_files = [], []
    metadata = None
    if dataset == "ml1m":
        source_files = [directory / "ratings.dat", directory / "movies.dat"]
        with source_files[0].open() as stream:
            for line in stream:
                user, item, rating, _ = line.strip().split("::")
                if float(rating) >= 4:
                    pairs.append((int(user), int(item)))
        metadata = {}
        with source_files[1].open(encoding="latin-1") as stream:
            for line in stream:
                item, _, genres = line.strip().split("::")
                metadata[int(item)] = genres.split("|")
        definition = "ratings >= 4; binary user/movie pairs; genres from movies.dat"
    elif dataset == "yelp2018":
        source_files = [directory / "train.txt", directory / "test.txt"]
        for path in source_files:
            with path.open() as stream:
                for line in stream:
                    values = list(map(int, line.split()))
                    if values:
                        pairs.extend((values[0], item) for item in values[1:])
        definition = ("LightGCN preprocessed implicit Yelp2018; supplied train/test "
                      "pooled BEFORE our random split; no rating threshold or metadata available")
    else:
        source_files = [directory / "user_artists.dat"]
        with source_files[0].open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if float(row["weight"]) > 0:
                    pairs.append((int(row["userID"]), int(row["artistID"])))
        definition = "positive listening counts binarized; artists; no tag features used"
    if not pairs:
        raise ValueError(f"no positive interactions in {directory}")
    pairs = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
    raw_shape = [len(np.unique(pairs[:, 0])), len(np.unique(pairs[:, 1]))]
    raw_nnz = len(pairs)
    ids, counts = np.unique(pairs[:, 1], return_counts=True)
    if max_items:
        ids = np.sort(ids[np.argsort(-counts, kind="stable")[:max_items]])
    pairs = pairs[np.isin(pairs[:, 1], ids)]
    users, counts = np.unique(pairs[:, 0], return_counts=True)
    users = users[counts >= min_events]
    if max_users and len(users) > max_users:
        users = np.sort(np.random.default_rng(selection_seed).choice(users, max_users, replace=False))
    pairs = pairs[np.isin(pairs[:, 0], users)]
    if len(users) < 2 or len(ids) < 2 or not len(pairs):
        raise ValueError("not enough eligible data after filtering")
    matrix = sp.csr_matrix((np.ones(len(pairs)),
        (np.searchsorted(users, pairs[:, 0]), np.searchsorted(ids, pairs[:, 1]))),
        shape=(len(users), len(ids)))
    matrix.sort_indices()
    features, genres = None, []
    if metadata is not None:
        if any(int(item) not in metadata for item in ids):
            raise ValueError("item metadata missing for selected movie IDs")
        genres = sorted({g for item in ids for g in metadata[int(item)]})
        features = np.array([[float(g in metadata[int(item)]) for g in genres] for item in ids])
    mapping = {
        "raw_user_ids": users.tolist(), "raw_item_ids": ids.tolist(), "genres": genres,
        "raw_shape": raw_shape, "raw_nnz": raw_nnz, "definition": definition,
        "source_files": {path.name: sha256(path) for path in source_files},
        "matrix_sha256": matrix_hash(matrix), "min_events": min_events,
        "selection_seed": selection_seed,
        "selection": (f"all source items unless capped by popularity; eligible users >= {min_events} "
                      f"positives after catalog filtering; random user cap seed {selection_seed}; "
                      "caps use pre-split data and define an exploratory subset"),
    }
    return matrix, features, mapping
