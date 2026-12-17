from __future__ import annotations

import numpy as np
import scipy.sparse as sp


class LightFMBaseline:
    """WARP with identity features, optionally concatenated with genres.

    Explicit one-thread fitting makes the random seed reproducible. Feature
    dimensions and optimization differ from ResearchAE; this is a baseline,
    not evidence that its posterior weights transfer to another architecture.
    """

    def __init__(self, rank=16, epochs=30, regularization=1e-5, features=None, seed=42):
        self.rank, self.epochs = rank, epochs
        self.regularization, self.features, self.seed = regularization, features, seed

    def fit(self, matrix):
        from lightfm import LightFM

        self.item_features_ = (
            None
            if self.features is None
            else sp.hstack(
                [sp.eye(matrix.shape[1], dtype=np.float32), sp.csr_matrix(self.features, dtype=np.float32)],
                format="csr",
            )
        )
        self.model_ = LightFM(
            no_components=self.rank,
            loss="warp",
            random_state=self.seed,
            item_alpha=self.regularization,
            user_alpha=self.regularization,
        )
        self.model_.fit(
            matrix.astype(np.float32), item_features=self.item_features_, epochs=self.epochs, num_threads=1
        )
        self.user_bias_, self.users_ = self.model_.get_user_representations()
        self.item_bias_, self.items_ = self.model_.get_item_representations(self.item_features_)
        return self

    def score(self, users, interactions):
        return self.users_[users] @ self.items_.T + self.item_bias_ + self.user_bias_[users, None]
