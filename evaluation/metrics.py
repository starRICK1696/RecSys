"""Training timers, full-ranking Recall/NDCG, and experiment utilities."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
from scipy.stats import rankdata

from ..models import Recommender


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    recall: float
    ndcg: float
    users_evaluated: int
    inference_seconds: float
    user_ids: npt.NDArray[np.int64] | None = None
    user_recall: npt.NDArray[np.float64] | None = None
    user_ndcg: npt.NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    dataset: str
    model: str
    noise_type: str
    noise_ratio: float
    train_seconds: float
    inference_seconds: float
    recall: float
    ndcg: float
    users_evaluated: int
    train_nnz: int
    k: int = 20

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "model": self.model,
            "noise_type": self.noise_type,
            "noise_ratio": self.noise_ratio,
            "train_seconds": self.train_seconds,
            "inference_seconds": self.inference_seconds,
            f"recall_at_{self.k}": self.recall,
            f"ndcg_at_{self.k}": self.ndcg,
            "users_evaluated": self.users_evaluated,
            "train_nnz": self.train_nnz,
        }


def _mask_seen(scores: npt.NDArray[np.float32], seen: sp.csr_matrix) -> None:
    for row in range(seen.shape[0]):
        start, end = seen.indptr[row : row + 2]
        scores[row, seen.indices[start:end]] = -np.inf


def _top_items(scores: npt.NDArray[np.float32], k: int) -> npt.NDArray[np.intp]:
    candidates = np.argpartition(scores, -k, axis=1)[:, -k:]
    values = np.take_along_axis(scores, candidates, axis=1)
    order = np.argsort(values, axis=1)[:, ::-1]
    return np.take_along_axis(candidates, order, axis=1)


def evaluate(
    model: Recommender,
    train: sp.csr_matrix,
    heldout: sp.csr_matrix,
    *,
    k: int = 20,
    batch_size: int = 512,
    seen: sp.csr_matrix | None = None,
    return_users: bool = False,
) -> EvaluationResult:
    """Evaluate full-catalog ranking while masking observed training items."""
    if train.shape != heldout.shape:
        raise ValueError("train and heldout shapes differ")
    if k <= 0 or batch_size <= 0:
        raise ValueError("k and batch_size must be positive")
    seen = train if seen is None else seen
    if seen.shape != train.shape:
        raise ValueError("seen mask and train shapes differ")
    top_k = min(k, train.shape[1])
    discounts = 1.0 / np.log2(np.arange(2, top_k + 2, dtype=np.float64))
    recall_sum = 0.0
    ndcg_sum = 0.0
    evaluated = 0
    started = perf_counter()
    user_ids, user_recall, user_ndcg = [], [], []

    eligible = np.flatnonzero(np.diff(heldout.indptr))
    for start in range(0, eligible.size, batch_size):
        users = eligible[start : start + batch_size]
        scores = np.asarray(model.score(users, train), dtype=np.float32)
        if scores.shape != (users.size, train.shape[1]):
            raise ValueError(f"model returned scores with invalid shape {scores.shape}")
        _mask_seen(scores, seen[users])
        target_batch = heldout[users]
        if np.all(np.diff(target_batch.indptr) == 1):
            # Each user in this batch has a single relevant rank. Count higher scores
            # directly, preserving the general top-k tie order when needed.
            targets = target_batch.indices
            actual = scores[np.arange(len(users)), targets]
            ranks = np.count_nonzero(scores > actual[:, None], axis=1)
            tied = (ranks < top_k) & (np.count_nonzero(scores == actual[:, None], axis=1) > 1)
            if tied.any():
                ranking = _top_items(scores[tied], top_k)
                matches = ranking == targets[tied, None]
                ranks[tied] = np.where(matches.any(axis=1), matches.argmax(axis=1), top_k)
            hits = (ranks < top_k) & np.isfinite(actual)
            gains = np.zeros(len(users))
            gains[hits] = discounts[ranks[hits]]
            recall_sum += float(hits.sum())
            ndcg_sum += float(gains.sum())
            evaluated += len(users)
            if return_users:
                user_ids.extend(users.tolist())
                user_recall.extend(hits.astype(float).tolist())
                user_ndcg.extend(gains.tolist())
            continue

        ranking = _top_items(scores, top_k)
        finite_ranked = np.isfinite(np.take_along_axis(scores, ranking, axis=1))
        for local_user in range(users.size):
            left, right = target_batch.indptr[local_user : local_user + 2]
            relevant = target_batch.indices[left:right]
            if relevant.size == 0:
                continue
            hits = np.isin(ranking[local_user], relevant, assume_unique=False) & finite_ranked[local_user]
            recall = float(hits.sum()) / relevant.size
            recall_sum += recall
            dcg = float(np.dot(hits, discounts))
            ideal = float(discounts[: min(relevant.size, top_k)].sum())
            ndcg_sum += dcg / ideal
            if return_users:
                user_ids.append(int(users[local_user]))
                user_recall.append(recall)
                user_ndcg.append(dcg / ideal)
            evaluated += 1

    elapsed = perf_counter() - started
    if evaluated == 0:
        raise ValueError("heldout matrix has no evaluable users")
    return EvaluationResult(
        recall=recall_sum / evaluated,
        ndcg=ndcg_sum / evaluated,
        users_evaluated=evaluated,
        inference_seconds=elapsed,
        user_ids=np.asarray(user_ids, dtype=np.int64) if return_users else None,
        user_recall=np.asarray(user_recall, dtype=np.float64) if return_users else None,
        user_ndcg=np.asarray(user_ndcg, dtype=np.float64) if return_users else None,
    )


def fit_and_evaluate(
    model: Recommender,
    train: sp.csr_matrix,
    test: sp.csr_matrix,
    *,
    dataset: str,
    model_name: str,
    noise_type: str,
    noise_ratio: float,
    k: int = 20,
    batch_size: int = 512,
    seen: sp.csr_matrix | None = None,
) -> RunResult:
    started = perf_counter()
    model.fit(train)
    train_seconds = perf_counter() - started
    metrics = evaluate(model, train, test, k=k, batch_size=batch_size, seen=seen)
    return RunResult(
        dataset=dataset,
        model=model_name,
        noise_type=noise_type,
        noise_ratio=noise_ratio,
        train_seconds=train_seconds,
        inference_seconds=metrics.inference_seconds,
        recall=metrics.recall,
        ndcg=metrics.ndcg,
        users_evaluated=metrics.users_evaluated,
        train_nnz=train.nnz,
        k=k,
    )


def detection(labels: npt.ArrayLike, scores: npt.ArrayLike) -> dict[str, float | None]:
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    p, n = labels.sum(), (~labels).sum()
    if not p or not n:
        return {"auroc": None, "ap": None, "prevalence": float(labels.mean())}
    auc = (rankdata(scores)[labels].sum() - p * (p + 1) / 2) / (p * n)
    order = np.argsort(-scores, kind="stable")
    y, s = labels[order], scores[order]
    # Count tied scores at the same precision threshold.
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[ends]
    precision = tp / (ends + 1)
    ap = np.sum(np.diff(np.r_[0, tp]) / p * precision)
    return {"auroc": float(auc), "ap": float(ap), "prevalence": float(p / len(labels))}


def terciles(values: npt.ArrayLike) -> npt.NDArray[np.intp]:
    bounds = np.quantile(np.asarray(values), [1 / 3, 2 / 3])
    return np.searchsorted(bounds, values, side="right")
