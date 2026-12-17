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

    def fit(self, interactions: sp.csr_matrix) -> Self:
        matrix = _binary_csr(interactions).astype(self.dtype)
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
        if self.coef_ is None:
            raise RuntimeError("fit must be called before score")
        return np.asarray(interactions[users] @ self.coef_, dtype=np.float32)
