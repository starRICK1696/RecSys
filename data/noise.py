from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from .split import _binary_csr

NoiseType = Literal["noisy_1", "noisy_0", "mixed"]
IntArray = npt.NDArray[np.int64]


def _blocked_pairs(matrix: sp.csr_matrix, n_items: int) -> IntArray:
    rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
    return np.sort(rows * n_items + matrix.indices)


def _sample_unobserved(
    matrix: sp.csr_matrix,
    count: int,
    rng: np.random.Generator,
    *,
    forbidden: sp.csr_matrix | None = None,
) -> tuple[IntArray, IntArray]:
    n_users, n_items = matrix.shape
    universe = n_users * n_items
    blocked_matrix = matrix if forbidden is None else forbidden
    blocked = _blocked_pairs(blocked_matrix, n_items)
    available = universe - blocked.size
    if count > available:
        raise ValueError(f"cannot draw {count} zeros; only {available} are available")
    # Sample ranks in the complement uniformly, then map them to linear IDs.
    # Truncating a set of oversampled proposals biases selection by hash-table
    # iteration order (and hence by user ID). No dense U x I mask is needed.
    ranks = rng.choice(available, size=count, replace=False)
    shifted = blocked - np.arange(blocked.size, dtype=np.int64)
    linear = ranks + np.searchsorted(shifted, ranks, side="right")
    return linear // n_items, linear % n_items


def _sample_unobserved_legacy(
    matrix: sp.csr_matrix,
    count: int,
    rng: np.random.Generator,
    *,
    forbidden: sp.csr_matrix | None = None,
) -> tuple[IntArray, IntArray]:
    """Reproduce the original sampling bias for comparison."""
    n_users, n_items = matrix.shape
    universe = n_users * n_items
    blocked_matrix = matrix if forbidden is None else forbidden
    blocked = _blocked_pairs(blocked_matrix, n_items)
    if count > universe - blocked.size:
        raise ValueError("not enough unobserved pairs")
    selected: set[int] = set()
    while len(selected) < count:
        needed = count - len(selected)
        proposals = rng.integers(0, universe, size=max(64, needed * 2), dtype=np.int64)
        positions = np.searchsorted(blocked, proposals)
        positions = np.minimum(positions, blocked.size - 1) if blocked.size else positions
        is_blocked = np.zeros(proposals.size, dtype=bool)
        if blocked.size:
            is_blocked = blocked[positions] == proposals
        selected.update(int(value) for value in proposals[~is_blocked])
    linear = np.fromiter(selected, dtype=np.int64, count=len(selected))[:count]
    return linear // n_items, linear % n_items


def _sample_popular(
    clean: sp.csr_matrix, count: int, rng: np.random.Generator, *, forbidden: sp.csr_matrix
) -> tuple[IntArray, IntArray]:
    """Sample allowed pairs without replacement, weighted by train degree + 1."""
    users, items = clean.shape
    blocked = forbidden.tocsc()
    free = users - np.diff(blocked.indptr).astype(np.int64)
    if count > free.sum():
        raise ValueError("not enough unobserved pairs")
    weights = (1 + np.diff(clean.tocsc().indptr)).astype(float)
    # Draw a column proportional to its remaining mass. Within a column
    # a random permutation of free row indices supplies distinct users.
    # Rejection sampling from a fixed envelope within each batch. Refresh
    # after each batch so nearly full columns do not slow dense draws.
    chosen = np.empty(count, dtype=np.int64)
    offset = 0
    while offset < count:
        mass = weights * free
        proposals = rng.choice(items, count - offset, p=mass / mass.sum())
        limits = rng.integers(free[proposals])
        for item, limit in zip(proposals, limits):
            if limit < free[item]:
                chosen[offset] = item
                offset += 1
                free[item] -= 1
    cols, counts = np.unique(chosen, return_counts=True)
    rows = np.empty(count, dtype=np.int64)
    offset = 0
    for col, size in zip(cols, counts):
        start, end = blocked.indptr[col : col + 2]
        occupied = blocked.indices[start:end]
        ranks = rng.choice(users - len(occupied), size=size, replace=False)
        shifts = np.searchsorted(occupied - np.arange(len(occupied)), ranks, side="right")
        rows[offset : offset + size] = ranks + shifts
        offset += size
    return rows, np.repeat(cols, counts)


def inject_noise(
    interactions: sp.spmatrix,
    noise_ratio: float,
    *,
    noise_type: NoiseType = "mixed",
    exclude: sp.spmatrix | None = None,
    seed: int = 42,
    sampling: Literal["uniform", "legacy", "popularity"] = "uniform",
) -> sp.csr_matrix:
    """Add false positives, drop positives uniformly, or combine both.

    Popularity sampling gives each allowed pair weight 1 + clean item count.

    ``noise_ratio`` is measured against the number of original nonzeros.  For
    ``mixed``, half of that budget is assigned to each noise type.  False
    positives are sampled only from zeros in the *original* matrix and, if
    provided, from outside ``exclude`` (typically validation + test).
    """
    if not 0.0 <= noise_ratio <= 1.0:
        raise ValueError("noise_ratio must lie in [0, 1]")
    if noise_type not in {"noisy_1", "noisy_0", "mixed"}:
        raise ValueError(f"unknown noise type: {noise_type}")
    if sampling not in {"uniform", "legacy", "popularity"}:
        raise ValueError("sampling must be uniform, popularity or legacy")
    clean = _binary_csr(interactions)
    blocked = clean
    if exclude is not None:
        excluded = _binary_csr(exclude)
        if excluded.shape != clean.shape:
            raise ValueError("exclude must have the same shape as interactions")
        blocked = _binary_csr(clean + excluded)
    if noise_ratio == 0.0 or clean.nnz == 0:
        return clean.copy()
    rng = np.random.default_rng(seed)
    budget = min(clean.nnz, int(round(noise_ratio * clean.nnz)))
    n_remove = budget if noise_type == "noisy_0" else (budget // 2 if noise_type == "mixed" else 0)
    n_add = budget if noise_type == "noisy_1" else (budget - n_remove if noise_type == "mixed" else 0)

    noisy = clean.copy()
    if n_remove:
        removed = rng.choice(noisy.nnz, size=n_remove, replace=False)
        noisy.data[removed] = 0.0
        noisy.eliminate_zeros()
    if n_add:
        sampler = {
            "uniform": _sample_unobserved,
            "legacy": _sample_unobserved_legacy,
            "popularity": _sample_popular,
        }[sampling]
        rows, cols = sampler(clean, n_add, rng, forbidden=blocked)
        additions = sp.csr_matrix((np.ones(n_add, dtype=np.float32), (rows, cols)), shape=clean.shape)
        noisy = _binary_csr(noisy + additions)
    return noisy
