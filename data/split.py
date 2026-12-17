from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp


def _binary_csr(matrix: sp.spmatrix, dtype: npt.DTypeLike = np.float32) -> sp.csr_matrix:
    result = matrix.tocsr().astype(dtype, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.data.fill(1.0)
    result.sort_indices()
    return result


@dataclass(frozen=True, slots=True)
class InteractionDataset:
    """Clean implicit-feedback train/validation/test split."""

    train: sp.csr_matrix
    validation: sp.csr_matrix
    test: sp.csr_matrix
    name: str = "dataset"

    def __post_init__(self) -> None:
        shape = self.train.shape
        if self.validation.shape != shape or self.test.shape != shape:
            raise ValueError("train, validation, and test must have equal shapes")
        if len(shape) != 2:
            raise ValueError("interaction matrices must be two-dimensional")

    @property
    def n_users(self) -> int:
        return int(self.train.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.train.shape[1])


def split_interactions(
    interactions: sp.spmatrix,
    *,
    validation_per_user: int = 1,
    test_per_user: int = 1,
    seed: int = 42,
    name: str = "dataset",
    timestamps: sp.csr_matrix | None = None,
) -> InteractionDataset:
    """Keep at least one train event and reserve test before validation.

    Without timestamps, sample uniformly. Otherwise hold out the latest events,
    using the seed only to order interactions with equal timestamps.
    """
    if validation_per_user < 0 or test_per_user < 0:
        raise ValueError("holdout counts must be non-negative")
    matrix = _binary_csr(interactions)
    rng = np.random.default_rng(seed)
    if timestamps is not None:
        timestamps = timestamps.sorted_indices()
        if (
            timestamps.shape != matrix.shape
            or not np.array_equal(timestamps.indptr, matrix.indptr)
            or not np.array_equal(timestamps.indices, matrix.indices)
            or not np.isfinite(timestamps.data).all()
        ):
            raise ValueError("timestamps must match every interaction")
    train_rows: list[int] = []
    train_cols: list[int] = []
    val_rows: list[int] = []
    val_cols: list[int] = []
    test_rows: list[int] = []
    test_cols: list[int] = []

    for user in range(matrix.shape[0]):
        items = matrix.indices[matrix.indptr[user] : matrix.indptr[user + 1]].copy()
        if timestamps is None:
            rng.shuffle(items)
        else:
            # Shuffle before stable sorting so ties do not favor low item IDs.
            start, end = matrix.indptr[user : user + 2]
            times = timestamps.data[start:end]
            order = rng.permutation(items.size)
            items = items[order[np.argsort(times[order], kind="stable")[::-1]]]
        available = max(0, items.size - 1)
        n_test = min(test_per_user, available)
        available -= n_test
        n_val = min(validation_per_user, available)
        test_items = items[:n_test]
        val_items = items[n_test : n_test + n_val]
        train_items = items[n_test + n_val :]
        train_rows.extend([user] * train_items.size)
        train_cols.extend(train_items.tolist())
        val_rows.extend([user] * val_items.size)
        val_cols.extend(val_items.tolist())
        test_rows.extend([user] * test_items.size)
        test_cols.extend(test_items.tolist())

    shape = matrix.shape

    def build(rows: Sequence[int], cols: Sequence[int]) -> sp.csr_matrix:
        values = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix((values, (rows, cols)), shape=shape)

    return InteractionDataset(
        train=build(train_rows, train_cols),
        validation=build(val_rows, val_cols),
        test=build(test_rows, test_cols),
        name=name,
    )


def shorten(matrix: sp.csr_matrix, length: int, seed: int) -> sp.csr_matrix:
    """Use the same permutation for nested history lengths at a fixed seed."""
    result = matrix.copy()
    rng = np.random.default_rng(seed)
    for u in range(matrix.shape[0]):
        lo, hi = result.indptr[u : u + 2]
        order = rng.permutation(hi - lo)
        result.data[lo + order[length:]] = 0
    result.eliminate_zeros()
    return result
