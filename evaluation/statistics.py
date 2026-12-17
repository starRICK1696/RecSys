"""Paired uncertainty over crossed random splits and user identities.

Users recur across random splits: resampling each split's users independently
would lose that dependence. We resample user identities once per replicate,
and split seeds independently, applying both draws to the paired differences.
Intervals are exploratory percentile intervals, not multiple-test corrections.
"""

from __future__ import annotations

import numpy as np


def paired_bootstrap(differences, *, masks=None, samples=2000, seed=1729):
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 2 or not differences.size or not np.isfinite(differences).all():
        raise ValueError("need finite seed x user paired differences")
    if samples < 1:
        raise ValueError("samples must be positive")
    n_seeds, n_users = differences.shape
    masks = np.ones_like(differences, dtype=bool) if masks is None else np.asarray(masks, dtype=bool)
    if masks.shape != differences.shape or np.any(masks.sum(1) == 0):
        raise ValueError("each split must contain users from the requested group")
    mean = float(np.mean((differences * masks).sum(1) / masks.sum(1)))
    rng = np.random.default_rng(seed)
    # Multiplicities avoid copying a seed × user matrix for each resample.
    masked = differences * masks
    membership = masks.astype(float)
    values = []
    for _ in range(samples):
        users = rng.integers(n_users, size=n_users)
        seeds = rng.integers(n_seeds, size=n_seeds)
        weights = np.bincount(users, minlength=n_users).astype(float)
        counts = (membership @ weights)[seeds]
        if np.any(counts == 0):
            continue
        totals = (masked @ weights)[seeds]
        values.append(float(np.mean(totals / counts)))
    if not values:
        raise ValueError("no bootstrap replicate contains the requested group")
    low, high = np.quantile(values, [0.025, 0.975])
    return {
        "delta": mean,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_seeds": n_seeds,
        "n_users": n_users,
        "bootstrap_samples": len(values),
    }


def align_user_metrics(left, right, metric="ndcg"):
    """Align explicitly by raw user ID; never silently pair array positions."""
    a, b = np.asarray(left["user_ids"]), np.asarray(right["user_ids"])
    if len(np.unique(a)) != len(a) or len(np.unique(b)) != len(b):
        raise ValueError("duplicate user IDs in saved metrics")
    if not np.array_equal(np.sort(a), np.sort(b)):
        raise ValueError("paired runs have different user cohorts")
    ai, bi = np.argsort(a), np.argsort(b)
    return a[ai], np.asarray(left[metric])[ai] - np.asarray(right[metric])[bi]
