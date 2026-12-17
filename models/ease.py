from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.linalg as la
import scipy.sparse as sp
from typing_extensions import Self

from ..data.split import _binary_csr
from .base import FloatArray


class EASE:
    """Embarrassingly Shallow Autoencoder with an exact zero diagonal."""

    def __init__(self, regularization: float = 300.0, dtype: npt.DTypeLike = np.float64) -> None:
        if regularization <= 0:
            raise ValueError("regularization must be positive")
        self.regularization = float(regularization)
        self.dtype = np.dtype(dtype)
        self.coef_: FloatArray | None = None
        self._dual: tuple[sp.csr_matrix, npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None

    @staticmethod
    def use_dual(shape: tuple[int, int]) -> bool:
        users, items = shape
        return items >= 4096 and items > 4 * users

    def _fit_dual(self, matrix: sp.csr_matrix) -> None:
        # Woodbury: (XᵀX + λI)⁻¹ = (I - LX) / λ, L = Xᵀ(XXᵀ + λI)⁻¹.
        # Only the diagonal of LX is needed to normalize each column.
        gram = (matrix @ matrix.T).toarray(order="F")
        gram.flat[:: len(gram) + 1] += self.regularization
        factor = la.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
        inverse = la.cho_solve(factor, np.eye(len(gram), dtype=self.dtype), check_finite=False)
        left = matrix.T @ inverse
        diagonal = np.asarray(matrix.multiply(left.T).sum(axis=0)).ravel()
        self._dual = matrix, left, diagonal

    def fit(self, interactions: sp.csr_matrix) -> Self:
        matrix = _binary_csr(interactions).astype(self.dtype)
        self.coef_ = self._dual = None
        if self.use_dual(matrix.shape):
            self._fit_dual(matrix)
            return self
        gram = (matrix.T @ matrix).toarray(order="F")
        gram.flat[:: gram.shape[0] + 1] += self.regularization
        # Invert the Cholesky factor in place. LAPACK writes one triangle,
        # so mirror it in blocks without constructing another dense matrix.
        factor = la.cholesky(gram, lower=True, overwrite_a=True, check_finite=False)
        potri = la.get_lapack_funcs("potri", (factor,))
        precision, info = potri(factor, lower=True, overwrite_c=True)
        if info:
            raise np.linalg.LinAlgError(f"EASE inverse failed (potri info={info})")
        for start in range(0, len(precision), 512):
            block = slice(start, start + 512)
            precision[:start, block] = precision[block, :start].T
            diagonal_block = precision[block, block]
            i, j = np.triu_indices(len(diagonal_block), k=1)
            diagonal_block[i, j] = diagonal_block[j, i]
        precision /= -np.diag(precision).copy()
        np.fill_diagonal(precision, 0)
        self.coef_ = precision.astype(np.float32, order="C", copy=False)
        return self

    def score(self, users: npt.NDArray[np.int64], interactions: sp.csr_matrix) -> FloatArray:
        if self._dual is not None:
            matrix, left, diagonal = self._dual
            batch = interactions[users]
            scores = (batch @ left) @ matrix
            rows, cols = batch.nonzero()
            if rows.size:
                scores[rows, cols] -= np.asarray(batch[rows, cols]).ravel() * diagonal[cols]
            return np.asarray(scores / (1 - diagonal), dtype=np.float32)
        if self.coef_ is None:
            raise RuntimeError("fit must be called before score")
        return np.asarray(interactions[users] @ self.coef_, dtype=np.float32)
