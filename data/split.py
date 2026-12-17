from __future__ import annotations

from dataclasses import dataclass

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
    seed: int = 42,
    name: str = "dataset",
    timestamps: sp.csr_matrix | None = None,
) -> InteractionDataset:
    """Split globally at 80% and 90%, keeping equal timestamps together."""
    matrix = _binary_csr(interactions)
    if timestamps is None:
        order = np.random.default_rng(seed).permutation(matrix.nnz)
        first, second = int(0.8 * matrix.nnz), int(0.9 * matrix.nnz)
    else:
        timestamps = timestamps.sorted_indices()
        if (
            timestamps.shape != matrix.shape
            or not np.array_equal(timestamps.indptr, matrix.indptr)
            or not np.array_equal(timestamps.indices, matrix.indices)
            or not np.isfinite(timestamps.data).all()
        ):
            raise ValueError("timestamps must match every interaction")
        order = np.argsort(timestamps.data, kind="stable")
        times = timestamps.data[order]
        cuts = np.flatnonzero(times[1:] != times[:-1]) + 1
        if cuts.size < 2:
            raise ValueError("GTS requires at least three distinct timestamps")
        first = cuts[np.argmin(abs(cuts[:-1] - 0.8 * matrix.nnz))]
        remaining = cuts[cuts > first]
        second = remaining[np.argmin(abs(remaining - 0.9 * matrix.nnz))]

    rows, cols = matrix.nonzero()

    def build(indices: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix(
            (matrix.data[indices], (rows[indices], cols[indices])), shape=matrix.shape
        )

    return InteractionDataset(
        train=build(order[:first]),
        validation=build(order[first:second]),
        test=build(order[second:]),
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
