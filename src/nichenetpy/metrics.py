import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix
from scipy.stats import pearsonr
from sklearn.exceptions import UndefinedMetricWarning

from nichenetpy.ann_utils import _as_gene_sequence, _gene2index, _subset_layer, subset_ann
from nichenetpy.exception import NicheNetError, NoTrueSamplesError
from nichenetpy.typing import (
    EvalMetric,
    GeneSymbol,
    _check_iterable,
    _is_float,
    _is_int,
    _reiterable,
    eval_metric_t,
    nichenet_matrix,
    validate_matrix_type,
)
from nichenetpy.utils import _count_nonzero, subset_matrix
from nichenetpy.wilcoxon import _rank_sum_test_with_correlation, _ranks_and_tie_adjustment, wilcoxon_rank_sum_test


def _auc_reverse(
    x: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    y: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> float:
    """
    Calculates the area under the curve using the trapezoid rule. The points should be specified in descending order of the x-values.

    Parameters
    ----------
    x : list or tuple or numpy.ndarray of float
        list of x-values on the curve
    y : list or tuple or numpy.ndarray of float
        list of y-values on the curve

    Returns
    -------
    float
        the area under the curve

    Examples
    --------
    >>> _auc_reverse(
        (1, 1, 1, 1, 1, 1, 0.85714286, 0.85714286, 0.57142857, 0.42857143, 0.42857143, 0.28571429, 0.14285714, 0),
        (0.5, 0.53846154, 0.58333333, 0.63636364, 0.7, 0.77777778, 0.75, 0.85714286, 0.8, 0.75, 1, 1, 1, 1)
    )
    0.8851473922902493
    """
    if type(x) is np.ndarray and type(y) is np.ndarray:
        return ((x[:-1] - x[1:]) * (y[1:] + y[:-1])).sum() / 2
    return sum((x[i - 1] - x[i]) * (y[i] + y[i - 1]) for i in range(1, len(x))) / 2


def calculate_aupr(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> float:
    """
    Calculates the area under the precision-recall curve using the trapezoid rule.

    Parameters
    ----------
    response : list or tuple or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    prediction : list or tuple or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)

    Returns
    -------
    float
        the area under the precision-recall curve

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if response and prediction aren't 1-dimensional or have different lengths, prediction contains NaN or infinity,
        or response isn't binary (0/1 or -1/1)

    Examples
    --------
    >>> calculate_aupr(
        (1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
        (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66, 0.24, 0.42, 0.95, 0.47, 0.39, 0.07)
    )
    0.8851473922902493
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(prediction, (Sequence, np.ndarray)):
        raise TypeError(f"prediction should be a Sequence or numpy.ndarray of floats, had type {type(prediction)}")
    if len(response) == 0 and len(prediction) == 0:
        # _binary_curve needs at least one prediction
        warnings.warn("There are no true samples in response, AUPR is undefined", stacklevel=2)
        return np.nan
    # the curve checks the response (binary, 0/1 or -1/1) and counts the positives (1) of both labelings
    fps, tps = _binary_curve(response, prediction)
    if tps[-1] == 0:
        warnings.warn("There are no true samples in response, AUPR is undefined", stacklevel=2)
        return np.nan
    return _aupr_from_curve(fps, tps)


def _binary_curve(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    # the false and true positives at every distinct prediction, from the highest to the lowest, computed as
    # scikit-learn's confusion_matrix_at_thresholds (and with its input checks, which raise a ValueError), so that the
    # AUPR and AUROC below equal those from precision_recall_curve and roc_curve; the curve is computed once for both
    y = np.asarray(response)
    score = np.asarray(prediction)
    if y.ndim != 1 or score.ndim != 1:
        raise ValueError("response and prediction should be 1-dimensional")
    if len(y) != len(score):
        raise ValueError(f"response and prediction should have the same length, were {len(y)} and {len(score)}")
    if not np.isfinite(score).all():
        raise ValueError("prediction contains NaN or infinity")
    if y.dtype.kind not in "biuf" or not np.isfinite(y).all():
        raise ValueError("response should be finite numbers")
    # the labels of a binary response: a subset of {0, 1} or of {-1, 1}, 1 is the positive label
    labels = set(np.unique(y).tolist())
    if not (labels <= {0, 1} or labels <= {-1, 1}):
        raise ValueError(f"response should be binary (0/1 or -1/1), had the values {sorted(labels)[:5]}")
    # the predictions from the highest to the lowest, and the last position of every group of tied predictions; at each
    # of these positions, the true positives are the positives with a prediction at least as high (counted with a
    # binary search in the sorted predictions of the positives, which is faster than sorting the response along) and
    # the false positives the other genes up to that position
    ranked = np.sort(score)[::-1]
    thresholds = np.concatenate([np.nonzero(np.diff(ranked))[0], [len(ranked) - 1]])
    positives = np.sort(score[y == 1])
    tps = (len(positives) - np.searchsorted(positives, ranked[thresholds], side="left")).astype(np.float64)
    fps = 1 + thresholds.astype(np.float64) - tps
    return fps, tps


def _aupr_from_curve(fps: np.ndarray[Any, np.dtype[np.float64]], tps: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    # the area under the precision-recall curve, as scikit-learn's precision_recall_curve (drop_intermediate=False)
    # followed by the trapezoid rule of _auc_reverse
    ps = tps + fps
    precision = np.where(ps != 0, np.divide(tps, ps, out=np.zeros_like(tps), where=ps != 0), 0.0)
    recall = np.ones_like(tps) if tps[-1] == 0 else tps / tps[-1]
    return _auc_reverse(np.concatenate([recall[::-1], [0.0]]), np.concatenate([precision[::-1], [1.0]]))


def _auroc_from_curve(fps: np.ndarray[Any, np.dtype[np.float64]], tps: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    # the area under the roc-curve, as scikit-learn's roc_curve (drop_intermediate=True) followed by the trapezoid rule
    # of _auc_reverse (which adds the terms one by one, as np.cumsum does)
    if len(fps) > 2:
        keep = np.concatenate([[True], np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), [True]])
        fps, tps = fps[keep], tps[keep]
    fps = np.concatenate([[0.0], fps])
    tps = np.concatenate([[0.0], tps])
    if fps[-1] <= 0:
        warnings.warn(
            "No negative samples in y_true, false positive value should be meaningless",
            UndefinedMetricWarning,
            stacklevel=3,
        )
        return np.nan
    if tps[-1] <= 0:
        warnings.warn(
            "No positive samples in y_true, true positive value should be meaningless",
            UndefinedMetricWarning,
            stacklevel=3,
        )
        return np.nan
    fpr, tpr = fps / fps[-1], tps / tps[-1]
    # fpr is non-decreasing: the area is -_auc_reverse(fpr, tpr), the terms summed one by one
    return float(np.cumsum((fpr[:-1] - fpr[1:]) * (tpr[1:] + tpr[:-1]))[-1] / 2 * -1)


def calculate_auroc(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> float:
    """
    Calculates the area under the roc-curve using the trapezoid rule.

    Parameters
    ----------
    response : Sequence or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    prediction : Sequence or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)

    Returns
    -------
    float
        the area under the roc-curve, NaN (with an UndefinedMetricWarning) if response is empty or has no positives or
        no negatives

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if response and prediction aren't 1-dimensional or have different lengths, prediction contains NaN or infinity,
        or response isn't binary (0/1 or -1/1)
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(prediction, (Sequence, np.ndarray)):
        raise TypeError(f"prediction should be a Sequence or numpy.ndarray of floats, had type {type(prediction)}")
    if len(response) == 0 and len(prediction) == 0:
        # _binary_curve needs at least one prediction
        warnings.warn("response is empty, AUROC is undefined", UndefinedMetricWarning, stacklevel=2)
        return np.nan
    return _auroc_from_curve(*_binary_curve(response, prediction))


def _tied_ranking(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.intp]], np.ndarray[Any, np.dtype[np.intp]]
]:
    # the response ordered from the highest to the lowest prediction, the group of tied predictions of every position
    # and the first position of every group (groups in ranking order)
    prediction = np.asarray(prediction, dtype=np.float64)
    order = np.argsort(-prediction, kind="stable")
    ranked_prediction = prediction[order]
    new_group = np.empty(len(order), dtype=bool)
    new_group[:1] = True
    np.not_equal(ranked_prediction[1:], ranked_prediction[:-1], out=new_group[1:])
    group = np.cumsum(new_group) - 1
    return np.asarray(response, dtype=np.float64)[order], group, np.flatnonzero(new_group)


def _dcg(gains: np.ndarray[Any, np.dtype[np.float64]]) -> float:
    # discounted cumulative gain of gains in ranked order: gain / log2(position + 1), positions starting at 1
    return float((gains / np.log2(np.arange(2, len(gains) + 2))).sum())


def precision_at_k(
    ranking: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    k: int,
) -> float:
    """
    Calculates the precision at index k in the ranking.

    Parameters
    ----------
    ranking : list or tuple or numpy.ndarray of float
        the ranking of response indices from best to worst
    response : list or tuple or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    k : int
        the index at which to compute the precision (0 is the top 1); positions after the end of the ranking count as
        false (the precision is divided by k + 1)

    Returns
    -------
    float
        the precision at k

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if k is negative
    """
    if not isinstance(ranking, (Sequence, np.ndarray)):
        raise TypeError(f"ranking should be a Sequence or numpy.ndarray of floats, had type {type(ranking)}")
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not _is_int(k):
        raise TypeError(f"k should be of type int, had type {type(k)}")
    k = int(k)
    if k < 0:
        raise ValueError(f"k should be at least 0 (the index of the last position in the top), was {k}")
    top = np.asarray(ranking[: k + 1], dtype=np.intp)
    return float(np.asarray(response, dtype=np.float64)[top].sum() / (k + 1))


def average_precision_at_k(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    k: int | None = None,
) -> float:
    """
    Calculates the average precision at index k in the ranking.
    Tied predictions don't depend on their input order: the result is the expected value over all their orders
    (McSherry & Najork, 2008).

    Parameters
    ----------
    response : list or tuple or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    prediction : list or tuple or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)
    k : int or None
        the index at which to compute the precision (0 is the top 1) or None to compute the precision over everything

    Returns
    -------
    float
        the average precision at k

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if k is negative
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(prediction, (Sequence, np.ndarray)):
        raise TypeError(f"prediction should be a Sequence or numpy.ndarray of floats, had type {type(prediction)}")
    if k is None:
        k = len(response) - 1
    else:
        if not _is_int(k):
            raise TypeError(f"k should be of type int, had type {type(k)}")
        k = int(k)
        if k < 0:
            raise ValueError(f"k should be at least 0 (the index of the last position in the top), was {k}")
    ranked, group, starts = _tied_ranking(response, prediction)
    n = ranked.sum()
    if n == 0:
        return np.nan  # without true targets the average precision is undefined
    hits = (ranked != 0).astype(np.float64)
    positions = np.arange(1, len(ranked) + 1)
    if len(starts) == len(ranked):
        # no ties: the precision at every position, summed over the positions (up to k) of the true targets
        return float((hits * np.cumsum(ranked) / positions)[: k + 1].sum() / n)
    # expected value over all orders of tied predictions (McSherry & Najork, 2008): at the t-th position of a group
    # of size n_g, the expected hit x (response up to here) is
    # hits_g / n_g * before_g + (hits x response)_g / n_g + (t - 1) / (n_g (n_g - 1)) * (hits_g response_g - (hits x response)_g)
    # with before_g the response of the groups ranked before; without ties this is hit x cumulative response
    hits_g = np.add.reduceat(hits, starts)
    response_g = np.add.reduceat(ranked, starts)
    hit_response_g = np.add.reduceat(hits * ranked, starts)
    size_g = np.diff(starts, append=len(ranked))
    before_g = np.cumsum(response_g) - response_g
    size = size_g[group]
    t = np.arange(len(ranked)) - starts[group] + 1
    pair = np.divide(t - 1, size * (size - 1), out=np.zeros(len(ranked)), where=size > 1)
    expected = (
        hits_g[group] / size * before_g[group]
        + hit_response_g[group] / size
        + pair * (hits_g * response_g - hit_response_g)[group]
    )
    # the expected precision at every position, summed over the positions up to k
    return float((expected / positions)[: k + 1].sum() / n)


def dcg_at_k(
    ranking: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    k: int,
) -> float:
    """
    Calculates the discounted cumulative gain at index k in the ranking.

    Parameters
    ----------
    ranking : list or tuple or numpy.ndarray of float
        the ranking of response indices from best to worst
    response : list or tuple or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    k : int
        the index at which to compute the dcg (0 is the top 1)

    Returns
    -------
    float
        the discounted cumulative gain at k

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if k is negative
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(ranking, (Sequence, np.ndarray)):
        raise TypeError(f"ranking should be a Sequence or numpy.ndarray of floats, had type {type(ranking)}")
    if not _is_int(k):
        raise TypeError(f"k should be of type int, had type {type(k)}")
    k = int(k)
    if k < 0:
        raise ValueError(f"k should be at least 0 (the index of the last position in the top), was {k}")
    top = np.asarray(ranking[: k + 1], dtype=np.intp)
    return _dcg(np.asarray(response, dtype=np.float64)[top])


def ndcg_at_k(
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    k: int | None = None,
) -> float:
    """
    Calculates the normalized discounted cumulative gain at index k in the ranking.
    Tied predictions don't depend on their input order: the result is the expected value over all their orders
    (McSherry & Najork, 2008).

    Parameters
    ----------
    response : Sequence or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    prediction : Sequence or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)
    k : int or None
        the index at which to compute the ndcg (0 is the top 1) or None to compute the ndcg over everything

    Returns
    -------
    float
        the normalized discounted cumulative gain at k

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if k is negative
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a Sequence or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(prediction, (Sequence, np.ndarray)):
        raise TypeError(f"prediction should be a Sequence or numpy.ndarray of floats, had type {type(prediction)}")
    if k is None:
        k = len(response) - 1
    else:
        if not _is_int(k):
            raise TypeError(f"k should be of type int, had type {type(k)}")
        k = int(k)
        if k < 0:
            raise ValueError(f"k should be at least 0 (the index of the last position in the top), was {k}")
    ranked, group, starts = _tied_ranking(response, prediction)
    n = ranked.sum()
    if n == 0:
        return np.nan  # without true targets the ndcg is undefined
    # expected value over all orders of tied predictions: every position of a group of ties gets the mean gain of
    # the group (as scikit-learn's ndcg_score); without ties that is the gain itself
    if len(starts) == len(ranked):
        expected = ranked
    else:
        expected = (np.add.reduceat(ranked, starts) / np.diff(starts, append=len(ranked)))[group]
    # the ideal ranking
    ideal = np.sort(ranked)[::-1]
    # if there is 1 true target then ideal dcg@k is 1, so let's take a shortcut
    return _dcg(expected[: k + 1]) / (1 if n == 1 else _dcg(ideal[: k + 1]))


_metric_dct: dict[
    eval_metric_t,
    Callable[
        [
            Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
            Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
        ],
        float,
    ],
] = {
    "aupr": calculate_aupr,
    "aupr_corrected": lambda response, prediction: calculate_aupr(response, prediction) - sum(response) / len(response),
    "auroc": calculate_auroc,
    "pearson": lambda response, prediction: pearsonr(response, prediction).statistic,
    "map": average_precision_at_k,
    "ndcg": ndcg_at_k,
}

# the metrics of _metric_dct that are computed from the curve of _binary_curve: (response, curve) -> metric
_curve_metric_dct: dict[str, Callable[[Any, tuple], float]] = {
    "aupr": lambda response, curve: _aupr_from_curve(*curve),
    # the sum of a binary response is exact in any order, so np.sum gives the same value as sum (and is much faster)
    "aupr_corrected": lambda response, curve: (
        _aupr_from_curve(*curve) - float(np.sum(np.asarray(response, dtype=np.float64))) / len(response)
    ),
    "auroc": lambda response, curve: _auroc_from_curve(*curve),
}


def calculate_evaluation_metrics(
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    metrics: Iterable[EvalMetric],
    allow_nan: bool = False,
) -> dict[EvalMetric, float]:
    """
    Calculates evaluation metrics that can be used to rank ligands or to evaluate the ligand ranking.

    Parameters
    ----------
    prediction : list or tuple or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)
    response : list or tuple or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0 or -1;
        a response of -1/1 gives the same metrics as the same response as 0/1)
    metrics : Iterable of str
        the metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg")
    allow_nan : bool
        if True, return nan values in case a specific metric is undefined, if False the errors are not caught

    Returns
    -------
    dict[str, float]
        dictionary with as keys the names of the supported metrics and as values the computed metrics

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if metrics contains a name that isn't one of the metrics above (also with allow_nan)
    nichenetpy.exception.NoTrueSamplesError
        if response doesn't contain any true samples (a ValueError)
    """
    if not isinstance(response, (Sequence, np.ndarray)):
        raise TypeError(f"response should be a list or tuple or numpy.ndarray of floats, had type {type(response)}")
    if not isinstance(prediction, (Sequence, np.ndarray)):
        raise TypeError(f"prediction should be a list or tuple or numpy.ndarray of floats, had type {type(prediction)}")
    _check_iterable(metrics, "metrics", "metric names")
    # iterated twice: checked here (before the loop below, where allow_nan would turn the error into NaN) and computed
    metrics = _reiterable(metrics)
    unknown = [metric for metric in metrics if metric not in _metric_dct]
    if len(unknown) > 0:
        raise ValueError(f"metrics should be a subset of {', '.join(map(repr, _metric_dct))}, contained {unknown}")
    # the true samples are the 1s (or True) of the response, the false ones 0 or -1; a -1/1 response is computed as 0/1,
    # so every metric counts only the 1s as true (the prevalence of aupr_corrected and map would count -1 as a weight);
    # a response that isn't binary is left to the metrics, which raise a ValueError (NaN with allow_nan)
    y = np.asarray(response)
    if y.dtype.kind in "biuf":
        positives = y == 1
        negatives = y == -1
        if not positives.any() and (negatives | (y == 0)).all():
            raise NoTrueSamplesError(
                "There are no true samples in response. aupr, auroc and pearson correlation coëfficient are undefined."
            )
        if negatives.any() and (positives | negatives).all():
            response = positives.astype(np.float64)
    output: dict[EvalMetric, float] = {}
    # the curve of AUPR, corrected AUPR and AUROC is computed once for the three (the error it raises, if any, is raised
    # by each of them, as when they were computed separately)
    curve: tuple | ValueError | None = None
    # silence the warnings of the metric functions (e.g. undefined metrics) in this block only, catch_warnings restores
    # the caller's warning filters afterwards, also when an error is raised
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for metric in metrics:
            try:
                if metric in _curve_metric_dct:
                    if curve is None:
                        try:
                            curve = _binary_curve(response, prediction)
                        except ValueError as ex:
                            curve = ex
                    if isinstance(curve, ValueError):
                        raise curve
                    output[metric] = _curve_metric_dct[metric](response, curve)
                else:
                    output[metric] = _metric_dct[metric](response, prediction)
            except ValueError as ex:
                if allow_nan:
                    output[metric] = np.nan
                else:
                    raise ex
    return output


def calculate_prediction_evaluation_metrics(
    prediction: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    response: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    allow_nan: bool = False,
) -> dict[eval_metric_t, float]:
    """
    Calculates metrics that can be used to rank ligands.
    currently supported metrics are:

        AUPR
        corrected AUPR
        AUROC
        Pearson correlation

    Parameters
    ----------
    prediction : Sequence or numpy.ndarray of float
        vector which contains probability scores for each target gene (for one particular ligand)
    response : Sequence or numpy.ndarray of float
        vector indicating whether a target is a True (1) target of the possibly active ligand(s) or a False (0)
    allow_nan : bool
        if True, return nan values in case a specific metric is undefined, if False the errors are not caught

    Returns
    -------
    dict[str, float]
        dictionary with as keys the names of the supported metrics and as values the computed metrics

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if response doesn't contain any true samples
    """
    return calculate_evaluation_metrics(
        prediction=prediction,
        response=response,
        metrics=("aupr", "aupr_corrected", "auroc", "pearson"),
        allow_nan=allow_nan,
    )


def _sub_log_fold_change(
    data: nichenet_matrix,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
    pseudocount: float = 1,
) -> np.ndarray[Any, np.dtype[np.floating]]:
    if denormalize is not None:
        data = denormalize(data)
        validate_matrix_type(
            data, f"denormalize should return a nichenet_matrix, returned {type(data)}", "the result of denormalize"
        )
    return np.log2((data.sum(axis=0) + pseudocount) / data.shape[0])


def log_fold_change(
    mat1: nichenet_matrix,
    mat2: nichenet_matrix,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
    pseudocount: float = 1,
) -> np.ndarray[Any, np.dtype[np.floating]]:
    """
    Calculates the log fold changes the way seurat does it.

    Parameters
    ----------
    mat1 : numpy.ndarray or scipy.sparse.csc_matrix or scipy.sparse.csr_matrix
        the first matrix
    mat2 : numpy.ndarray or scipy.sparse.csc_matrix or scipy.sparse.csr_matrix
        the second matrix
    denormalize : Callable
        a denormalization function to apply prior to the calculation
    pseudocount : float
        the pseudocount, to ensure that the log of 0 is never taken
        the pseudocount is divided by the amount of cells

    Returns
    -------
    numpy.ndarray
        the log fold changes

    Raises
    ------
    TypeError
        if the arguments have the wrong type or denormalize doesn't return a nichenet_matrix
    """
    validate_matrix_type(mat1, f"mat1 should have type nichenet_matrix, was {type(mat1)}", "mat1")
    validate_matrix_type(mat2, f"mat2 should have type nichenet_matrix, was {type(mat2)}", "mat2")
    if denormalize is not None and not callable(denormalize):
        raise TypeError(f"denormalize should be a Callable or None, had type {type(denormalize)}")
    if not _is_float(pseudocount):
        raise TypeError(f"pseudocount should have type float, was {type(pseudocount)}")
    # make sure the output is a 1D array
    return np.asarray(
        _sub_log_fold_change(mat1, denormalize, pseudocount) - _sub_log_fold_change(mat2, denormalize, pseudocount)
    ).ravel()


def gene_expression_pct(mat: nichenet_matrix) -> list[float]:
    """
    For each gene, calculate the percentage of cells that have an expression value not equal to 0.

    Parameters
    ----------
    mat : numpy.ndarray or scipy.sparse.csc_matrix or scipy.sparse.csr_matrix
        (#cells X #genes) matrix containing the expression values

    Returns
    -------
    list
        for each gene the percentage of cells that have an expression value not equal to 0

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if not isinstance(mat, (csc_matrix, csr_matrix, csc_array, csr_array, np.ndarray)):
        raise TypeError(f"mat should be of type nichenet_matrix, was {type(mat)}")
    # the number of non-zero elements per column (gene), divided by the number of cells
    return (_count_nonzero(mat, axis=0) / mat.shape[0]).tolist()


def _single_group_metrics(
    ann: AnnData,
    mat: nichenet_matrix,
    cell_groups: np.ndarray,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None,
    lfc_pseudocount: float,
    groupby: str,
    group_oi: str,
    group_ref: str | None = None,
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], list[float], list[float]]:
    # the positions of the cells (by position, a cell name can occur more than once), cell_groups has the group of
    # each cell
    cells_oi = np.flatnonzero(cell_groups == group_oi)
    if group_ref is None:
        # reference cells are all cells that are not cells of interest
        cells_ref = np.flatnonzero(cell_groups != group_oi)
    else:
        cells_ref = np.flatnonzero(cell_groups == group_ref)
    if len(cells_oi) == 0:
        raise NicheNetError("There are no cells in the group of interest")
    if len(cells_ref) == 0:
        raise NicheNetError("There are no cells in the reference group")
    mat1 = subset_matrix(mat, rows=cells_oi)
    mat2 = subset_matrix(mat, rows=cells_ref)
    return (
        log_fold_change(mat1, mat2, lfc_denormalize, lfc_pseudocount),
        gene_expression_pct(mat1),
        gene_expression_pct(mat2),
    )


def group_metrics(
    ann: AnnData,
    groupby: str,
    group_oi: str | None = None,
    group_ref: str | None = None,
    layer: str = "data",
    lfc_pseudocount: float = 1,
    tie_correction: bool = True,
    features: Iterable[GeneSymbol] | None = None,
    min_abs_lfc: float = 0,
    min_pct: float = 0,
    pval_thresh: float | None = None,  # 0.01 in seurat
    wilcoxon_limma: bool = False,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> None:
    """
    For each gene, calculate the percentage of cells that have an expression value greater than 0,
    the log fold changes and the p-values / adjusted p-values.
    The result is a pandas dataframe stored in ann.uns["group_metrics"] with the columns "gene", `groupby`, "lfc",
    "pct" (fraction of expressing cells in the group), "pct_ref" (fraction of expressing cells in the reference cells:
    the other groups or `group_ref`), "pval" and "pval_adj".

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    groupby : str
        the column in ann.obs to group by; cells without a value (NaN) are left out (with a warning if group_ref is
        None, otherwise they wouldn't be used anyway)
    group_oi : str or None
        the group of interest
    group_ref : str or None
        the reference group: if given, each group (or only group_oi) is compared with the cells of this group
        (log fold changes, pct_ref and p-values), otherwise with all other cells
    layer : str
        the layer in the AnnData object to use
    lfc_pseudocount : float
        the pseudocount to use in the computation of the log fold changes
    tie_correction : bool
        if True, tie correction is performed through averaging
    features : Iterable of str or None
        the genes to consider (all genes by default); the result has a row per gene name, so a gene listed more than
        once is considered once, and a gene whose name occurs more than once in the var_names can't be considered
    min_abs_lfc : float
        a gene is only tested (and reported) in a comparison if its absolute log fold change is at least this value
        (as logfc.threshold in Seurat's FindMarkers)
    min_pct : float
        a gene is only tested (and reported) in a comparison if it's expressed in at least this fraction of the cells of
        the group or of the reference cells (as min.pct in Seurat's FindMarkers)
    pval_thresh : float or None
        upper bound for the p-values: only genes with a p-value smaller than this threshold are kept (as Seurat's
        return.thresh), None keeps all genes
    wilcoxon_limma : bool
        use wilcoxon-limma (reproduces results from seuratv4)
    lfc_denormalize : Callable or None
        a denormalization function to apply prior to the calculation of the log fold changes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    NicheNetError
        if there are no cells in the group of interest
        if there are no cells in the reference group
    ValueError
        if the arguments are invalid
        if group_oi and group_ref are the same
        if a gene of features (by default: of the var_names) occurs more than once in the var_names

    Notes
    -----
    The result is the same as seurat's FindMarkers function.
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    if not isinstance(groupby, str):
        raise TypeError(f"groupby should be of type str, was {type(groupby)}")
    if group_oi is not None and not isinstance(group_oi, str):
        raise TypeError(f"group_oi should be of type str, was {type(group_oi)}")
    if group_ref is not None and not isinstance(group_ref, str):
        raise TypeError(f"group_ref should be of type str, was {type(group_ref)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should be of type str, was {type(layer)}")
    if not _is_float(lfc_pseudocount):
        raise TypeError(f"lfc_pseudocount should be of type float, was {type(lfc_pseudocount)}")
    if type(tie_correction) is not bool:
        raise TypeError(f"tie_correction should be of type bool, was {type(tie_correction)}")
    if features is not None:
        _check_iterable(features, "features", "gene symbols")
    if not _is_float(min_abs_lfc):
        raise TypeError(f"min_abs_lfc should be of type float, was {type(min_abs_lfc)}")
    if not _is_float(min_pct):
        raise TypeError(f"min_pct should be of type float, was {type(min_pct)}")
    if pval_thresh is not None and not _is_float(pval_thresh):
        raise TypeError(f"pval_thresh should be of type float, was {type(pval_thresh)}")
    if lfc_denormalize is not None and not callable(lfc_denormalize):
        raise TypeError(f"lfc_denormalize should be a Callable or None, had type {type(lfc_denormalize)}")
    try:
        missing = ann.obs[groupby].isna().to_numpy()
    except KeyError as error:
        raise ValueError(f"can't group by {groupby} as it is not present in the AnnData object") from error
    # the result is stored in the caller's AnnData, also when ann is replaced by a subset below
    output_ann = ann
    if missing.any():
        # cells without a group (NaN) are left out: they're in no group and not in the other cells of a group either
        if group_ref is None:
            warnings.warn(
                f"{int(missing.sum())} cells without a value in the column '{groupby}' are left out", stacklevel=2
            )
        ann = subset_ann(
            ann, val=set(ann.obs[groupby][~missing].tolist()), val_col=groupby, layers=[layer], subset_X=False
        )
    if features is None:
        # every gene: the var_names should be unique
        _gene2index(ann.var_names, ann.var_names)
        mat = ann.layers[layer]
        genes = ann.var_names
    else:
        # select genes, each once (in the order in which they first occur): the result has a row per gene name
        mat, genes = _subset_layer(ann, layer, list(dict.fromkeys(_as_gene_sequence(features))))
    validate_matrix_type(
        mat, f"the selected layer should be of type nichenet_matrix, was {type(mat)}", "the selected layer"
    )
    groups = sorted(set(ann.obs[groupby]))
    cell_groups = ann.obs[groupby].to_numpy()
    if group_oi is not None and group_oi == group_ref:
        raise ValueError(f"group_oi and group_ref should be different, both were {group_oi}")
    # the groups that are compared with the reference cells (the other groups or group_ref)
    if group_oi is None:
        comparison_groups = [group for group in groups if group != group_ref]
    else:
        comparison_groups = [group_oi]
    lfc = []
    pct = []
    pct_ref = []
    # start by computing lfc and pct (these are also used for filtering before computing the p-values)
    for group in comparison_groups:
        x, y, z = _single_group_metrics(
            ann,
            mat,  # type: ignore[arg-type] # mat is type checked
            cell_groups,
            lfc_denormalize,
            lfc_pseudocount,
            groupby,
            group,
            group_ref,
        )
        lfc.append(x)
        pct.append(y)
        pct_ref.append(z)
    output = pd.melt(
        pd.DataFrame(np.column_stack(lfc), index=genes, columns=comparison_groups),  # type: ignore[arg-type] # correct, genes is a list, tuple, numpy array or pandas Index
        var_name=groupby,
        value_name="lfc",
        ignore_index=False,
    )
    output.index.name = "gene"
    output = output.reset_index()
    # pct: fraction of expressing cells in the group of interest, pct_ref: in the reference cells (the other groups or
    # group_ref); both are needed for the prefilter, otherwise genes lost in the group of interest
    # (low pct, high pct_ref) would never be tested
    pct_df = pd.DataFrame(
        {
            groupby: np.repeat(comparison_groups, len(genes)),
            "gene": np.tile(np.asarray(genes), len(comparison_groups)),
            "pct": np.concatenate([np.asarray(e, dtype=float) for e in pct]),
            "pct_ref": np.concatenate([np.asarray(e, dtype=float) for e in pct_ref]),
        }
    )
    output = output.merge(pct_df, on=["gene", groupby], how="inner")
    # prefilter as in Seurat's FindMarkers: a gene is tested in a comparison if it's expressed in at least min_pct of
    # the cells of either group and its absolute log fold change is at least min_abs_lfc
    output = output[(np.maximum(output["pct"], output["pct_ref"]) >= min_pct) & (abs(output["lfc"]) >= min_abs_lfc)]
    if len(output) == 0:
        # no gene passes the filters in any comparison, so there is nothing to test
        output_ann.uns["group_metrics"] = output.assign(pval=pd.Series(dtype=float), pval_adj=pd.Series(dtype=float))
        return
    # compute the p-values with the same reference cells as the lfc and pct
    if group_ref is None:
        # one-vs-rest: all groups are tested at once, on the genes passing the filters in at least one comparison
        test_genes = list(set(output["gene"]))
        pvals = _group_pvals(ann, groupby, layer, test_genes, tie_correction, wilcoxon_limma)[comparison_groups]
    else:
        # group vs reference: each comparison only uses the cells of that group and of the reference group
        group_pvals = []
        for group in comparison_groups:
            test_genes = output.loc[output[groupby] == group, "gene"].tolist()
            if len(test_genes) == 0:
                continue
            # only the tested layer and genes: X and the other layers aren't used (and may have any type)
            ann_sub = subset_ann(
                ann, val=(group, group_ref), val_col=groupby, layers=[layer], subset_X=False, genes=test_genes
            )
            group_pvals.append(
                _group_pvals(ann_sub, groupby, layer, test_genes, tie_correction, wilcoxon_limma)[[group]]
            )
        # genes not tested in a comparison get NaN here, they're dropped by the merge below
        pvals = pd.concat(group_pvals, axis=1)
        pvals.index.name = "gene"
    pvals = pd.melt(pvals, var_name=groupby, value_name="pval", ignore_index=False)
    if pval_thresh is not None:
        pvals = pvals[pvals["pval"] < pval_thresh]
    pvals = pvals.reset_index()
    output = output.merge(pvals, on=["gene", groupby], how="inner")
    # divide by amount of genes in AnnData object (not just features)
    output["pval_adj"] = np.clip(output["pval"] * len(ann.var_names), 0, 1)
    output_ann.uns["group_metrics"] = output


def _group_pvals(
    ann: AnnData, groupby: str, layer: str, test_genes: list, tie_correction: bool, wilcoxon_limma: bool
) -> pd.DataFrame:
    # p-values of each group in ann versus all other cells in ann, as a dataframe with genes as index and groups as columns
    if wilcoxon_limma:
        gene2index = dict(zip(ann.var_names, range(len(ann.var_names)), strict=True))
        mat = subset_matrix(ann.layers[layer], cols=[gene2index[gene] for gene in test_genes])  # type: ignore[arg-type] # the layer is type checked
        groups = set(ann.obs[groupby])
        group_masks = {group: (ann.obs[groupby] == group).to_numpy() for group in groups}
        group_pvals: dict[Any, list[float]] = {group: [] for group in groups}
        for i in range(len(test_genes)):
            col = np.asarray(mat[:, i]) if isinstance(mat, np.ndarray) else mat[:, [i]].toarray().ravel()
            # the ranks and the tie adjustment only depend on the gene, they're computed once for all groups
            ranks, adjustment = _ranks_and_tie_adjustment(col)
            for group in groups:
                group_pvals[group].append(
                    min(2 * min(_rank_sum_test_with_correlation(ranks, adjustment, group_masks[group])), 1)
                )
        pvals = pd.DataFrame(group_pvals, index=test_genes)
        pvals.index.name = "gene"
        return pvals
    return wilcoxon_rank_sum_test(
        ann,
        groupby=groupby,
        as_dataframe=True,
        tie_correction=tie_correction,
        layer=layer,
        genes=test_genes,
    )
