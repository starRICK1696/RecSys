import gzip
import json

import numpy as np
import pytest
import scipy.sparse as sp
from RecSys.data import inject_noise, split_interactions
from RecSys.data.benchmark import load_benchmark
from RecSys.evaluation.metrics import evaluate
from RecSys.main import parser, run


@pytest.mark.parametrize("dataset", ["amazon_beauty", "ml1m"])
def test_temporal_order_after_filtering_and_deduplication(tmp_path, dataset):
    # Item 10 has two positive ratings. The later one determines the holdout.
    events = [(10, 4, 1), (40, 4, 4), (30, 5, 3), (10, 5, 6), (50, 1, 7), (20, 4, 2)]
    if dataset == "amazon_beauty":
        with gzip.open(tmp_path / "reviews_Beauty_5.json.gz", "wt") as stream:
            for u in [8, 3]:
                for item, rating, stamp in events:
                    print(
                        json.dumps(dict(reviewerID=u, asin=item, overall=rating, unixReviewTime=stamp)),
                        file=stream,
                    )
    else:
        (tmp_path / "ratings.dat").write_text(
            "\n".join(f"{u}::{item}::{rating}::{stamp}" for u in [8, 3] for item, rating, stamp in events)
        )
        (tmp_path / "movies.dat").write_text("\n".join(f"{i}::movie::Drama" for i in [10, 20, 30, 40]))
    matrix, _, _, times = load_benchmark(tmp_path, dataset, with_timestamps=True)
    split = split_interactions(matrix, timestamps=times)
    assert split.train.indices.tolist() == [1, 2, 1, 2]
    assert split.validation.indices.tolist() == [3, 3]
    assert split.test.indices.tolist() == [0, 0]
    assert (split.train + split.test + split.validation != matrix).nnz == 0


def test_temporal_ties_and_missing_times(tmp_path):
    matrix = sp.csr_matrix(np.ones((10, 5)))
    times = sp.csr_matrix(np.arange(1, 51).reshape(10, 5))
    split = split_interactions(matrix, timestamps=times, seed=13)
    different = split_interactions(matrix, timestamps=times, seed=14)
    assert (split.test != different.test).nnz == 0
    assert [part.nnz for part in (split.train, split.validation, split.test)] == [40, 5, 5]
    assert times.multiply(split.train).max() < times.multiply(split.validation).data.min()
    assert times.multiply(split.validation).max() < times.multiply(split.test).data.min()
    with pytest.raises(ValueError, match="distinct timestamps"):
        split_interactions(matrix, timestamps=matrix)
    with pytest.raises(ValueError, match="timestamps"):
        split_interactions(matrix, timestamps=sp.csr_matrix(matrix.shape))
    with pytest.raises(ValueError, match="Last.fm"):
        run(
            parser().parse_args(
                [
                    "--dataset",
                    "lastfm",
                    "--data",
                    str(tmp_path),
                    "--split",
                    "temporal",
                    "--output",
                    str(tmp_path / "out"),
                ]
            )
        )
    assert not (tmp_path / "out").exists()


def test_popularity_sampling_respects_capacity_and_exclusions():
    train = sp.csr_matrix([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 0, 0]])
    held = sp.csr_matrix([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0]])
    kwargs = dict(sampling="popularity", noise_type="noisy_1", exclude=held)
    noisy = inject_noise(train, 3 / 7, **kwargs)
    assert noisy.nnz == 10 and noisy.multiply(held).nnz == 0
    assert np.all(noisy.data == 1)
    with pytest.raises(ValueError, match="not enough"):
        inject_noise(train, 1, **kwargs)


def test_popular_items_are_sampled_more_often():
    train = sp.csr_matrix((np.ones(500), (np.arange(500), np.zeros(500, int))), shape=(1000, 20))
    kwargs = dict(noise_type="noisy_1", seed=3)
    weighted = inject_noise(train, 0.4, sampling="popularity", **kwargs)
    uniform = inject_noise(train, 0.4, sampling="uniform", **kwargs)
    assert weighted.nnz == uniform.nnz == 700
    assert (weighted - train)[:, 0].nnz > 150
    assert (uniform - train)[:, 0].nnz < 20
    assert (weighted != inject_noise(train, 0.4, sampling="popularity", **kwargs)).nnz == 0


def test_single_target_metrics_agree_with_general_ranking_on_ties():
    class Scores:
        def score(self, users, interactions):
            return np.tile([5, 5, 5, 4, 3], (len(users), 1)).astype(float)

    held = sp.eye(5, format="csr")
    train = sp.csr_matrix(held.shape)
    fast = evaluate(Scores(), train, held, k=2, return_users=True)
    # Force the general path by adding an empty user.
    general = evaluate(
        Scores(), sp.csr_matrix((6, 5)), sp.vstack([held, train[:1]], format="csr"), k=2, return_users=True
    )
    np.testing.assert_array_equal(fast.user_ndcg, general.user_ndcg)
    np.testing.assert_array_equal(fast.user_recall, general.user_recall)


def test_seed_selection_uses_only_svd_validation():
    from RecSys.visualization.beauty import best_validation_seed

    trials = [
        dict(variant="SVD_AE", seed=s, ndcg=v) for s, v in zip(range(42, 47), [0.1, 0.2, 0.2, 0.0, 0.1])
    ]
    trials.append(dict(variant="unit", seed=46, ndcg=1.0))
    assert best_validation_seed(trials)[0] == 43
    with pytest.raises(ValueError, match="validation"):
        best_validation_seed(trials[1:])


def test_block_ease_matches_direct_inverse():
    from RecSys.models import EASE

    # Cross the boundary of the triangular block used by EASE.
    x = sp.random(30, 514, density=0.02, random_state=4).tocsr()
    x.data.fill(1)
    model = EASE(10).fit(x)
    precision = np.linalg.inv((x.T @ x).toarray() + 10 * np.eye(x.shape[1]))
    expected = -precision / precision.diagonal()
    np.fill_diagonal(expected, 0)
    np.testing.assert_allclose(model.coef_, expected, atol=1e-7)


def test_paired_bootstrap_matches_resampling_with_replacement():
    from RecSys.evaluation.statistics import paired_bootstrap

    rng = np.random.default_rng(42)
    values = np.array([[0.4, -0.1, 0.3], [0.2, 0.8, -0.2]])
    masks = np.array([[True, True, False], [True, False, True]])
    samples = []
    for _ in range(100):
        users = rng.integers(3, size=3)
        seeds = rng.integers(2, size=2)
        valid = masks[seeds][:, users]
        if valid.any(axis=1).all():
            draws = values[seeds][:, users]
            samples.append(np.mean([row[keep].mean() for row, keep in zip(draws, valid)]))
    result = paired_bootstrap(values, masks=masks, seed=42, samples=100)
    assert result["bootstrap_samples"] == len(samples)
    np.testing.assert_allclose([result["ci_low"], result["ci_high"]], np.quantile(samples, [0.025, 0.975]))
