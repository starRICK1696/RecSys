from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from typing_extensions import Self

from ..data.split import _binary_csr
from .base import FloatArray


class SVD_AE:
    """SVD-AE from Hong et al. (IJCAI 2024), evaluated without dense R-hat.

    If ``R_tilde = Q S V^T``, Eq. 15 simplifies to ``R_hat = Q Q^T R``.
    """

    def __init__(self, rank: int = 64, seed: int = 42) -> None:
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.rank = rank
        self.seed = seed
        self.user_factors_: FloatArray | None = None
        self.projected_items_: FloatArray | None = None

    def fit(self, interactions: sp.csr_matrix) -> Self:
        matrix = _binary_csr(interactions)
        max_rank = min(matrix.shape) - 1
        if max_rank < 1:
            raise ValueError("SVD_AE needs at least two users and two items")
        rank = min(self.rank, max_rank)
        user_degree = np.asarray(matrix.sum(axis=1)).ravel()
        item_degree = np.asarray(matrix.sum(axis=0)).ravel()
        user_scale = np.zeros_like(user_degree, dtype=np.float32)
        item_scale = np.zeros_like(item_degree, dtype=np.float32)
        np.power(user_degree, -0.5, out=user_scale, where=user_degree > 0)
        np.power(item_degree, -0.5, out=item_scale, where=item_degree > 0)
        normalized = sp.diags(user_scale) @ matrix @ sp.diags(item_scale)
        # Disconnected interaction graphs can have many identical singular values.
        if max(normalized.shape) <= 1024:
            left, singular, _ = np.linalg.svd(normalized.toarray().astype(np.float64), full_matrices=False)
            left, singular = left[:, :rank], singular[:rank]
        else:
            try:
                left, singular, _ = svds(normalized.astype(np.float64), k=rank, random_state=self.seed)
            except sp.linalg.ArpackNoConvergence:
                left, singular, _ = svds(
                    normalized.astype(np.float64), k=rank, solver="propack", random_state=self.seed
                )
        order = np.argsort(singular)[::-1]
        left = left[:, order].astype(np.float32, copy=False)
        self.user_factors_ = left
        self.projected_items_ = np.asarray(left.T @ matrix, dtype=np.float32)
        return self

    def score(self, users: npt.NDArray[np.int64], interactions: sp.csr_matrix) -> FloatArray:
        del interactions
        if self.user_factors_ is None or self.projected_items_ is None:
            raise RuntimeError("fit must be called before score")
        return np.asarray(self.user_factors_[users] @ self.projected_items_, dtype=np.float32)
