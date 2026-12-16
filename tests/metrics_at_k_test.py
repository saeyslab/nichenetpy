# type: ignore

"""
Tests of the ranking metrics at k (precision@k, AP@k, DCG@k, NDCG@k) against their definitions, scikit-learn and
hand-computed values. k is an index: a metric at k uses the first k + 1 positions of the ranking.
"""

from itertools import permutations, product

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, dcg_score, ndcg_score

from nichenetpy.metrics import average_precision_at_k, dcg_at_k, ndcg_at_k, precision_at_k


def _orders(prediction):
    # every order of the positions from the highest to the lowest prediction, with tied predictions in any order
    prediction = np.asarray(prediction, dtype=float)
    groups = [np.flatnonzero(prediction == value).tolist() for value in sorted(set(prediction.tolist()), reverse=True)]
    for group_orders in product(*(permutations(group) for group in groups)):
        yield [i for group_order in group_orders for i in group_order]


def _ap_definition(ranked, k):
    # average precision at k: the precision at every position (up to k) of a true target, divided by the number of
    # true targets
    hits = 0
    total = 0.0
    for position, relevant in enumerate(ranked[: k + 1], start=1):
        if relevant:
            hits += 1
            total += hits / position
    return total / sum(ranked)


def _dcg_definition(gains):
    return sum(gain / np.log2(position + 1) for position, gain in enumerate(gains, start=1))


def _expected_over_orders(response, prediction, metric):
    # the expected value of the metric over all orders of the tied predictions (each order equally likely)
    response = np.asarray(response, dtype=float)
    values = [metric(response[order].tolist()) for order in _orders(prediction)]
    return float(np.mean(values))


# small cases: binary response, predictions with and without ties
CASES = [
    ([1, 0, 1, 0, 1], [0.9, 0.8, 0.7, 0.6, 0.5]),
    ([0, 1, 0, 0, 1, 1], [0.1, 0.9, 0.4, 0.3, 0.2, 0.8]),
    ([1, 0, 1, 0, 1], [0.5, 0.5, 0.5, 0.2, 0.2]),
    ([0, 0, 1, 1, 0, 1, 0], [1.0, 1.0, 0.7, 0.3, 0.3, 0.3, 0.0]),
    ([1, 1, 0, 0], [0.4, 0.4, 0.4, 0.4]),
    ([0, 1, 0, 1, 0, 0], [0.2, 0.2, 0.9, 0.9, 0.2, 0.1]),
]


def test_precision_at_k_hand_computed():
    # ranking: indices from best to worst
    ranking = [2, 0, 1, 3]
    response = [1, 0, 1, 0]
    # ranked response: response[2], response[0], response[1], response[3] = 1, 1, 0, 0
    assert precision_at_k(ranking, response, 0) == pytest.approx(1.0)
    assert precision_at_k(ranking, response, 1) == pytest.approx(1.0)
    assert precision_at_k(ranking, response, 2) == pytest.approx(2 / 3)
    assert precision_at_k(ranking, response, 3) == pytest.approx(2 / 4)


def test_precision_at_k_numpy_input():
    assert precision_at_k(np.array([3, 1, 0, 2]), np.array([0.0, 1.0, 0.0, 1.0]), 1) == pytest.approx(1.0)


def test_dcg_at_k_hand_computed():
    # ranked response 1, 1, 0, 0
    ranking = [2, 0, 1, 3]
    response = [1, 0, 1, 0]
    assert dcg_at_k(ranking, response, 0) == pytest.approx(1.0)
    assert dcg_at_k(ranking, response, 1) == pytest.approx(1 + 1 / np.log2(3))
    assert dcg_at_k(ranking, response, 3) == pytest.approx(1 + 1 / np.log2(3))


@pytest.mark.parametrize("seed", range(5))
def test_dcg_at_k_equal_sklearn(seed):
    rng = np.random.default_rng(seed)
    n = 12
    response = rng.integers(0, 2, n).astype(float)
    ranking = rng.permutation(n)
    # a score that ranks the indices in the order of ranking, without ties
    score = np.empty(n)
    score[ranking] = np.arange(n, 0, -1)
    for k in range(n):
        assert dcg_at_k(ranking, response, k) == pytest.approx(dcg_score([response], [score], k=k + 1))


@pytest.mark.parametrize(("response", "prediction"), CASES)
def test_average_precision_at_k_expected_over_tied_orders(response, prediction):
    for k in range(len(response)):
        expected = _expected_over_orders(response, prediction, lambda ranked, k=k: _ap_definition(ranked, k))
        assert average_precision_at_k(response, prediction, k) == pytest.approx(expected)


@pytest.mark.parametrize(("response", "prediction"), CASES)
def test_ndcg_at_k_expected_over_tied_orders(response, prediction):
    ideal = sorted(response, reverse=True)
    for k in range(len(response)):
        expected = _expected_over_orders(
            response, prediction, lambda ranked, k=k: _dcg_definition(ranked[: k + 1]) / _dcg_definition(ideal[: k + 1])
        )
        assert ndcg_at_k(response, prediction, k) == pytest.approx(expected)


@pytest.mark.parametrize(("response", "prediction"), CASES)
def test_ndcg_at_k_equal_sklearn(response, prediction):
    # scikit-learn averages the gain over tied predictions (ignore_ties=False), which is the expected value over the
    # orders of the ties
    for k in range(len(response)):
        assert ndcg_at_k(response, prediction, k) == pytest.approx(ndcg_score([response], [prediction], k=k + 1))
    assert ndcg_at_k(response, prediction) == pytest.approx(ndcg_score([response], [prediction]))


@pytest.mark.parametrize("seed", range(5))
def test_average_precision_without_ties_equal_sklearn(seed):
    rng = np.random.default_rng(seed)
    n = 30
    response = rng.integers(0, 2, n)
    response[0] = 1
    prediction = rng.permutation(n) / n
    # k=None: over the whole ranking, scikit-learn's average precision (no ties, so no interpolation question)
    assert average_precision_at_k(response.tolist(), prediction.tolist()) == pytest.approx(
        average_precision_score(response, prediction)
    )


def test_average_precision_at_k_hand_computed():
    # ranked response 1, 0, 1, 0, 1: precision 1 at position 1, 2/3 at position 3 and 3/5 at position 5, 3 true targets
    response = [1, 0, 1, 0, 1]
    prediction = [0.9, 0.8, 0.7, 0.6, 0.5]
    assert average_precision_at_k(response, prediction) == pytest.approx((1 + 2 / 3 + 3 / 5) / 3)
    assert average_precision_at_k(response, prediction, 1) == pytest.approx(1 / 3)
    assert average_precision_at_k(response, prediction, 2) == pytest.approx((1 + 2 / 3) / 3)


def test_average_precision_at_k_all_tied():
    # all predictions tied: the expected precision at every position is the fraction of true targets
    response = [1, 1, 0, 0]
    prediction = [0.4, 0.4, 0.4, 0.4]
    assert average_precision_at_k(response, prediction) == pytest.approx(
        _expected_over_orders(response, prediction, lambda ranked: _ap_definition(ranked, 3))
    )


def test_metrics_independent_of_input_order():
    response = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    prediction = np.array([0.3, 0.3, 0.8, 0.8, 0.1, 0.5, 0.3, 0.5])
    order = np.random.default_rng(1).permutation(len(response))
    for k in (0, 2, 5, 7):
        assert average_precision_at_k(response[order], prediction[order], k) == pytest.approx(
            average_precision_at_k(response, prediction, k)
        )
        assert ndcg_at_k(response[order], prediction[order], k) == pytest.approx(ndcg_at_k(response, prediction, k))


@pytest.mark.parametrize("metric", [average_precision_at_k, ndcg_at_k])
def test_no_true_targets_nan(metric):
    assert np.isnan(metric([0, 0, 0], [0.3, 0.2, 0.1]))
    assert np.isnan(metric([0, 0, 0], [0.3, 0.2, 0.1], 1))


def test_ndcg_single_true_target():
    # one true target at position 3: dcg 1 / log2(4), ideal dcg 1
    assert ndcg_at_k([0, 0, 1, 0], [0.9, 0.8, 0.7, 0.6]) == pytest.approx(1 / np.log2(4))
    # not in the top 2 (k = 1): 0
    assert ndcg_at_k([0, 0, 1, 0], [0.9, 0.8, 0.7, 0.6], 1) == pytest.approx(0.0)


def test_perfect_ranking():
    response = [1, 1, 0, 0, 0]
    prediction = [0.9, 0.8, 0.3, 0.2, 0.1]
    for k in range(5):
        assert ndcg_at_k(response, prediction, k) == pytest.approx(1.0)
    assert average_precision_at_k(response, prediction) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("func", "args"),
    [
        (precision_at_k, ([0, 1], [1, 0], 1.0)),
        (precision_at_k, ({0, 1}, [1, 0], 1)),
        (average_precision_at_k, ([1, 0], [0.5, 0.2], 1.0)),
        (average_precision_at_k, ({1, 0}, [0.5, 0.2])),
        (ndcg_at_k, ([1, 0], [0.5, 0.2], 1.0)),
        (ndcg_at_k, ([1, 0], {0.5, 0.2})),
        (dcg_at_k, ({0, 1}, [1, 0], 1)),
    ],
)
def test_wrong_types(func, args):
    with pytest.raises(TypeError):
        func(*args)
