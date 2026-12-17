"""Controlled error-weighting experiments; target-excluded linear decoder.

Heavy tails describe log squared errors, not the decoder residual likelihood.
The outer reweighting loop is not claimed to maximize a joint EM objective.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve
from scipy.special import expit

from .data import _binary_csr


def mixture_weights(errors, family="gaussian", initialization="quantile", seed=0, iterations=40, floor=0.02):
    if family not in {"gaussian", "student", "cauchy"}:
        raise ValueError("unknown mixture family")
    if initialization not in {"quantile", "random"}:
        raise ValueError("unknown initialization")
    errors = np.asarray(errors, dtype=float)
    if errors.size < 2 or np.any(errors < 0) or not np.isfinite(errors).all():
        raise ValueError("need at least two finite nonnegative errors")
    x = np.log(errors + 1e-8)
    rng = np.random.default_rng(seed)
    mu = np.quantile(x, [0.25, 0.75]) if initialization == "quantile" else rng.choice(x, 2, replace=False)
    scale2 = np.full(2, max(np.var(x), 1e-4))
    pi = np.full(2, 0.5)
    nu = 3.0 if family == "student" else 1.0

    def expectation():
        # Two-component posterior via log odds avoids large N x 2 logsumexp
        # temporaries. The component normalizing constants cancel exactly.
        d0, d1 = (x - mu[0]) ** 2 / scale2[0], (x - mu[1]) ** 2 / scale2[1]
        odds = np.log(max(pi[0], 1e-12) / max(pi[1], 1e-12)) - 0.5 * np.log(scale2[0] / scale2[1])
        if family == "gaussian":
            odds = odds - 0.5 * (d0 - d1)
        else:
            odds = odds - (nu + 1) / 2 * (np.log1p(d0 / nu) - np.log1p(d1 / nu))
        return expit(odds), (d0, d1)

    for _ in range(iterations):
        r0, distances = expectation()
        mass = np.empty(2)
        for component, resp in enumerate([r0, 1 - r0]):
            mass[component] = max(resp.sum(), 1e-8)
            effective = resp if family == "gaussian" else resp * (nu + 1) / (nu + distances[component])
            mu[component] = np.dot(effective, x) / max(effective.sum(), 1e-8)
            scale2[component] = max(np.dot(effective, (x - mu[component]) ** 2) / mass[component], 1e-4)
        pi = mass / mass.sum()
    r0, _ = expectation()
    signal = int(np.argmin(mu))
    return np.clip(r0 if signal == 0 else 1 - r0, floor, 1), {
        "location": mu.tolist(),
        "scale2": scale2.tolist(),
        "mixing": pi.tolist(),
    }


class ResearchAE:
    """Exact per-item ridge, with the target removed from all input features.

    Cross-fitting removes held-out edges from features AND from the loss
    (they are not converted into negative training examples).
    """

    def __init__(
        self,
        rank=16,
        regularization=10.0,
        zero_weight=0.01,
        method="gaussian",
        outer=2,
        trim=0.1,
        features=None,
        seed=42,
        mixture_seed=0,
        initialization="quantile",
        crossfit=0,
        weight_floor=0.02,
    ):
        if method not in {"unit", "trim", "gaussian", "student", "cauchy"}:
            raise ValueError("unknown method")
        if (
            rank < 1
            or regularization <= 0
            or not 0 < zero_weight < 1
            or outer < 0
            or not 0 <= trim < 1
            or crossfit == 1
            or crossfit < 0
        ):
            raise ValueError("invalid model parameters")
        self.rank, self.regularization, self.zero_weight = rank, regularization, zero_weight
        self.method, self.outer, self.trim = method, outer, trim
        self.features, self.seed, self.mixture_seed = features, seed, mixture_seed
        self.initialization, self.crossfit = initialization, crossfit
        if not 0 < weight_floor <= 1:
            raise ValueError("weight_floor must be in (0, 1]")
        self.weight_floor = weight_floor

    def _prepare(self, matrix):
        self.matrix_ = matrix.tocsr().astype(float)
        self.matrix_.sort_indices()
        self.projection_ = np.random.default_rng(self.seed).choice(
            [-1.0, 1.0], (matrix.shape[1], self.rank)
        ) / np.sqrt(self.rank)
        self.degree_ = np.asarray(matrix.sum(1)).ravel()
        blocks = [np.asarray(matrix @ self.projection_)]
        if self.features is not None:
            self.genre_sum_ = np.asarray(matrix @ self.features)
            blocks.append(self.genre_sum_ / np.maximum(self.degree_[:, None], 1))
        blocks.append(np.ones((matrix.shape[0], 1)))
        self.design_ = np.column_stack(blocks)

    def _target_design(self, item):
        z = self.design_.copy()
        users = self.matrix_[:, item].nonzero()[0]
        z[users, : self.rank] -= self.projection_[item]
        if self.features is not None:
            z[users, self.rank : -1] = (self.genre_sum_[users] - self.features[item]) / np.maximum(
                self.degree_[users, None] - 1, 1
            )
        return z

    def _solve(self, weights, excluded=None):
        m = self.matrix_
        wc = sp.csr_matrix((weights, m.indices, m.indptr), shape=m.shape).tocsc()
        ec = None if excluded is None else excluded.tocsc()
        beta = np.zeros((self.design_.shape[1], m.shape[1]))
        gram = self.design_.T @ self.design_
        for j in range(m.shape[1]):
            lo, hi = wc.indptr[j : j + 2]
            users = wc.indices[lo:hi]
            w = wc.data[lo:hi]
            # Only positive rows differ from the shared design. Updating the
            # shared Gram avoids a full U x d multiplication for every item.
            original = self.design_[users]
            positive = original.copy()
            positive[:, : self.rank] -= self.projection_[j]
            if self.features is not None:
                positive[:, self.rank : -1] = (self.genre_sum_[users] - self.features[j]) / np.maximum(
                    self.degree_[users, None] - 1, 1
                )
            a = self.zero_weight * (gram - original.T @ original) + positive.T @ (w[:, None] * positive)
            if ec is not None:
                ignored = ec.indices[ec.indptr[j] : ec.indptr[j + 1]]
                z_ignored = self.design_[ignored]
                a -= self.zero_weight * (z_ignored.T @ z_ignored)
            a.flat[:: a.shape[0] + 1] += self.regularization
            beta[:, j] = solve(a, positive.T @ w, assume_a="pos", check_finite=False)
        return beta

    def pair_scores(self, rows, cols):
        z = self.design_[rows].copy()
        present = np.asarray(self.matrix_[rows, cols]).ravel()
        z[:, : self.rank] -= present[:, None] * self.projection_[cols]
        if self.features is not None:
            z[:, self.rank : -1] = (
                self.genre_sum_[rows] - present[:, None] * self.features[cols]
            ) / np.maximum(self.degree_[rows, None] - present[:, None], 1)
        return np.einsum("ij,ji->i", z, self.decoder_[:, cols])

    def fit(self, matrix, excluded=None):
        matrix = _binary_csr(matrix, dtype=float)
        if excluded is not None and (excluded.shape != matrix.shape or matrix.multiply(excluded).nnz):
            raise ValueError("excluded events must be disjoint from training")
        self._prepare(matrix)
        rows, cols = self.matrix_.nonzero()
        weights = np.ones(len(rows))
        self.history_ = []
        self.decoder_ = self._solve(weights, excluded)
        iterations = self.outer if self.method != "unit" else 0
        if self.crossfit and iterations:
            folds = np.random.default_rng(self.seed + 991).permutation(len(rows)) % self.crossfit
        for iteration in range(iterations):
            if self.crossfit:
                scores = np.empty(len(rows))
                for fold in range(self.crossfit):
                    mask = folds == fold
                    omitted = sp.csr_matrix(
                        (np.ones(mask.sum()), (rows[mask], cols[mask])), shape=matrix.shape
                    )
                    auxiliary = ResearchAE(
                        rank=self.rank,
                        regularization=self.regularization,
                        zero_weight=self.zero_weight,
                        method=self.method,
                        outer=iteration,
                        trim=self.trim,
                        features=self.features,
                        seed=self.seed,
                        mixture_seed=self.mixture_seed,
                        initialization=self.initialization,
                        weight_floor=self.weight_floor,
                    )
                    auxiliary.fit(self.matrix_ - omitted, excluded=omitted)
                    scores[mask] = auxiliary.pair_scores(rows[mask], cols[mask])
            else:
                scores = self.pair_scores(rows, cols)
            errors = (1 - scores) ** 2
            self.weighting_errors_ = errors.copy()
            if self.method == "trim":
                weights = (errors <= np.quantile(errors, 1 - self.trim)).astype(float)
                state = {}
            else:
                weights, state = mixture_weights(
                    errors, self.method, self.initialization, self.mixture_seed, floor=self.weight_floor
                )
            self.history_.append({"iteration": iteration + 1, "mean_weight": float(weights.mean()), **state})
            self.decoder_ = self._solve(weights, excluded)
        self.confidence_ = weights
        self.errors_ = (1 - self.pair_scores(rows, cols)) ** 2
        if not iterations:
            self.weighting_errors_ = self.errors_.copy()
        return self

    def score(self, users, interactions):
        return np.asarray(self.design_[users] @ self.decoder_, dtype=np.float32)


class GenreCosine:
    def __init__(self, features):
        self.features = features

    def fit(self, matrix):
        h = np.asarray(matrix @ self.features)
        self.h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
        self.f = self.features / np.maximum(np.linalg.norm(self.features, axis=1, keepdims=True), 1e-12)
        return self

    def score(self, users, interactions):
        return np.asarray(self.h[users] @ self.f.T, dtype=np.float32)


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
        self.n_items_ = matrix.shape[1]
        return self

    def score(self, users, interactions):
        items = np.tile(np.arange(self.n_items_, dtype=np.int32), len(users))
        rows = np.repeat(users.astype(np.int32), self.n_items_)
        return self.model_.predict(rows, items, item_features=self.item_features_, num_threads=1).reshape(
            len(users), self.n_items_
        )
