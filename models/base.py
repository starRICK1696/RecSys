from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from typing_extensions import Self

FloatArray = npt.NDArray[np.float32]


class Recommender(Protocol):
    def fit(self, interactions: sp.csr_matrix) -> Self: ...

    def score(self, users: npt.NDArray[np.int64], interactions: sp.csr_matrix) -> FloatArray: ...
