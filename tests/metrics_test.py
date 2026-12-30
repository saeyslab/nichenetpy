# type: ignore

"""
Here we test the evaluation metrics.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from common import equals
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import precision_recall_curve, roc_curve

from nichenetpy.exception import NoTrueSamplesError
from nichenetpy.metrics import (
    _auc_reverse,
    calculate_aupr,
    calculate_auroc,
    calculate_evaluation_metrics,
    group_metrics,
    log_fold_change,
)


def test_calculate_aupr_0():
    assert (
        calculate_aupr(
            (1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
            (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66, 0.24, 0.42, 0.95, 0.47, 0.39, 0.07),
        )
        == 0.8851473922902493
    )


def test_calculate_aupr_1():
    assert equals(
        calculate_aupr(
            (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
            (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66, 0.24, 0.42, 0.95, 0.47, 0.39, 0.07),
        ),
        1.0,
    )


def test_calculate_aupr_2():
    assert np.isnan(
        calculate_aupr(
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66, 0.24, 0.42, 0.95, 0.47, 0.39, 0.07),
        )
    )


def test_calculate_aupr_invalid_0():
    with pytest.raises(ValueError):
        calculate_aupr(
            (1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0),
            (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66),
        )


def test_calculate_aupr_invalid_1():
    with pytest.raises(ValueError):
        calculate_aupr((1.0, 0.0, 1.0, 0.0, 0.0), (0.5, 0.12, 0.47, 0.36, 0.0, 1.0, 0.78, 0.66))


def _sklearn_aupr(response, prediction):
    # the earlier implementation of calculate_aupr: scikit-learn's curve and the trapezoid rule
    precision, recall, _ = precision_recall_curve(response, prediction)
    return _auc_reverse(recall, precision)


def _sklearn_auroc(response, prediction):
    # the earlier implementation of calculate_auroc
    fp, tp, _ = roc_curve(response, prediction)
    fp, tp = zip(*sorted(zip(fp, tp, strict=True), key=lambda x: x[0]), strict=True)
    return -_auc_reverse(fp, tp)


@pytest.mark.parametrize("n", [2, 3, 10, 100, 5000])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_aupr_auroc_equal_sklearn(n, ties, seed):
    # AUPR and AUROC are computed without scikit-learn, from one curve for both; the results are exactly those of
    # scikit-learn's precision_recall_curve and roc_curve (also with tied predictions, and in calculate_evaluation_metrics)
    rng = np.random.default_rng(seed)
    prediction = rng.integers(0, 4, n).astype(float) if ties else rng.random(n)
    response = (rng.random(n) < 0.2).astype(float)
    response[0], response[-1] = 1.0, 0.0
    assert calculate_aupr(response, prediction) == _sklearn_aupr(response, prediction)
    assert calculate_auroc(response, prediction) == _sklearn_auroc(response, prediction)
    metrics = calculate_evaluation_metrics(prediction, response, ("aupr", "aupr_corrected", "auroc"))
    assert metrics["aupr"] == _sklearn_aupr(response, prediction)
    assert metrics["aupr_corrected"] == _sklearn_aupr(response, prediction) - sum(response) / len(response)
    assert metrics["auroc"] == _sklearn_auroc(response, prediction)


@pytest.mark.parametrize(
    "response, prediction",
    [
        ([1, 0, 2], [0.1, 0.2, 0.3]),  # not binary
        ([1, 0, 0.5], [0.1, 0.2, 0.3]),  # not binary
        ([1, 0, 1], [0.1, np.nan, 0.3]),  # NaN prediction
        ([1, 0, 1], [0.1, np.inf, 0.3]),  # infinite prediction
        ([1, 0, 1], [0.1, 0.2]),  # different lengths
        ([1, np.nan, 1], [0.1, 0.2, 0.3]),  # NaN response
        (np.array([[1, 0], [0, 1]]), np.array([[0.1, 0.2], [0.3, 0.4]])),  # 2-dimensional
    ],
)
def test_aupr_auroc_invalid_as_sklearn(response, prediction):
    # the inputs that scikit-learn rejects with a ValueError are rejected in the same way
    for f in (_sklearn_aupr, _sklearn_auroc, calculate_aupr, calculate_auroc):
        with pytest.raises(ValueError):
            f(response, prediction)
    # with allow_nan, such a metric is NaN
    metrics = calculate_evaluation_metrics(prediction, response, ("aupr", "auroc"), allow_nan=True)
    assert np.isnan(metrics["aupr"]) and np.isnan(metrics["auroc"])
    # without allow_nan, the error isn't caught
    with pytest.raises(ValueError):
        calculate_evaluation_metrics(prediction, response, ("aupr", "auroc"))


def test_auroc_without_positives_nan():
    # without positives the AUROC is undefined: NaN with an UndefinedMetricWarning
    with pytest.warns(UndefinedMetricWarning, match="No positive samples in y_true"):
        assert np.isnan(calculate_auroc([0, 0, 0], [0.1, 0.2, 0.3]))


def test_auroc_without_negatives_nan():
    # without negatives the AUROC is undefined (NaN), as with scikit-learn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(calculate_auroc([1, 1, 1], [0.1, 0.2, 0.3]))
        assert np.isnan(_sklearn_auroc([1, 1, 1], [0.1, 0.2, 0.3]))


@pytest.mark.parametrize("empty", [[], np.array([])], ids=["list", "ndarray"])
def test_auroc_empty_nan(empty):
    # an empty response has no positives and no negatives, so the AUROC is undefined, as the AUPR is
    with pytest.warns(UndefinedMetricWarning, match="response is empty, AUROC is undefined"):
        assert np.isnan(calculate_auroc(empty, empty))
    with pytest.warns(UserWarning, match="There are no true samples in response, AUPR is undefined"):
        assert np.isnan(calculate_aupr(empty, empty))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_minus_one_one_same_as_zero_one(seed):
    # a -1/1 response (and a bool one) gives the same metrics as the same response as 0/1
    rng = np.random.default_rng(seed)
    prediction = rng.random(50)
    response = (rng.random(50) < 0.3).astype(int)
    response[0] = 1
    minus_one_one = np.where(response == 1, 1, -1)
    metrics = ("aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg")
    expected = calculate_evaluation_metrics(prediction, response, metrics)
    for other in (minus_one_one, minus_one_one.tolist(), response.astype(bool)):
        assert calculate_evaluation_metrics(prediction, other, metrics) == pytest.approx(expected)
        assert calculate_aupr(other, prediction) == calculate_aupr(response, prediction)
        assert calculate_auroc(other, prediction) == calculate_auroc(response, prediction)


def test_minus_one_one_balanced_and_without_positives():
    # the true samples are the 1s: the sum of a balanced -1/1 response is 0 and that of a -1/1 response without 1s is
    # negative, neither decides whether there are true samples
    assert calculate_aupr([1, -1], [0.9, 0.1]) == 1.0
    assert calculate_evaluation_metrics([0.9, 0.1], [1, -1], ("aupr", "aupr_corrected")) == {
        "aupr": 1.0,
        "aupr_corrected": 0.5,
    }
    with pytest.warns(UserWarning, match="There are no true samples in response, AUPR is undefined"):
        assert np.isnan(calculate_aupr([-1, -1], [0.9, 0.1]))
    with pytest.raises(NoTrueSamplesError):
        calculate_evaluation_metrics([0.9, 0.1], [-1, -1], ("aupr",), allow_nan=True)


def test_not_binary_without_positive_label():
    # a response that isn't binary is rejected, also when it has no 1 (it isn't a response without true samples)
    with pytest.raises(ValueError, match="should be binary"):
        calculate_aupr([0, 2, 0], [0.1, 0.2, 0.3])
    assert np.isnan(calculate_evaluation_metrics([0.1, 0.2, 0.3], [0, 2, 0], ("aupr",), allow_nan=True)["aupr"])
    with pytest.raises(ValueError, match="should be binary"):
        calculate_evaluation_metrics([0.1, 0.2, 0.3], [0, 2, 0], ("aupr",))


def _group_metrics(mat, groups, **kwargs):
    obs = pd.DataFrame({"g": groups}, index=[f"c{i}" for i in range(len(groups))])
    ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(mat.shape[1])]))
    ann.layers["data"] = mat.copy()
    group_metrics(ann, "g", **kwargs)
    return ann.uns["group_metrics"]


@pytest.mark.parametrize("kwargs", [{}, {"group_oi": "A"}, {"wilcoxon_limma": True}, {"group_ref": "B"}])
def test_group_metrics_cells_without_group(kwargs):
    # a cell without a group is left out: the same result as without that cell, with a warning
    # unless group_ref is given (then it isn't used anyway)
    mat = np.log1p(np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [4.0, 0.0], [5.0, 2.0], [0.0, 1.0], [3.0, 3.0]]))
    groups = ["A", "A", "B", "B", None, "B", "C"]
    expected = _group_metrics(np.delete(mat, 4, axis=0), ["A", "A", "B", "B", "B", "C"], **kwargs)
    if "group_ref" in kwargs:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*cells without a value")
            result = _group_metrics(mat, groups, **kwargs)
    else:
        with pytest.warns(UserWarning, match="1 cells without a value in the column 'g' are left out"):
            result = _group_metrics(mat, groups, **kwargs)
    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected.reset_index(drop=True))


@pytest.mark.parametrize("wilcoxon_limma", [False, True])
@pytest.mark.parametrize("extra", ["str_layer", "complex_X"])
def test_group_metrics_group_ref_ignores_other_layers_and_x(extra, wilcoxon_limma):
    # only the selected layer is read: another layer or X of an unsupported type doesn't matter, as one-vs-rest
    mat = np.log1p(np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [4.0, 0.0], [5.0, 2.0], [0.0, 1.0], [3.0, 3.0]]))
    groups = ["A", "A", "B", "B", "B", "C", "C"]
    kwargs = {"group_ref": "B", "wilcoxon_limma": wilcoxon_limma, "min_pct": 0, "min_abs_lfc": 0}
    expected = _group_metrics(mat, groups, **kwargs)
    obs = pd.DataFrame({"g": groups}, index=[f"c{i}" for i in range(len(groups))])
    ann = AnnData(obs=obs, var=pd.DataFrame(index=["g0", "g1"]), layers={"data": mat.copy()})
    if extra == "str_layer":
        ann.layers["notes"] = np.full(mat.shape, "x")
    else:
        ann.X = mat.astype(complex)
    group_metrics(ann, "g", **kwargs)
    assert len(expected) > 0
    pd.testing.assert_frame_equal(ann.uns["group_metrics"], expected)


def test_log_fold_change_denormalize():
    mat1 = np.log1p(np.array([[1.0, 0.0], [2.0, 1.0]]))
    mat2 = np.log1p(np.array([[0.0, 3.0], [4.0, 0.0], [5.0, 2.0]]))
    expected = log_fold_change(mat1, mat2)
    # the default denormalize (np.expm1) returns a matrix of the same type for every nichenet_matrix type
    for to_type in (csr_matrix, csc_matrix, csr_array, csc_array):
        np.testing.assert_allclose(log_fold_change(to_type(mat1), to_type(mat2)), expected)
    # denormalize should return a nichenet_matrix
    with pytest.raises(TypeError, match="denormalize should return a nichenet_matrix"):
        log_fold_change(mat1, mat2, denormalize=pd.DataFrame)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({}, id="one_vs_rest"),
        pytest.param({"group_ref": "b"}, id="group_ref"),
        pytest.param({"wilcoxon_limma": True}, id="wilcoxon_limma"),
    ],
)
def test_group_metrics_repeated_feature(kwargs):
    # a gene listed more than once in features is considered once: the same rows as with each gene listed once
    rng = np.random.default_rng(0)
    mat = np.log1p(rng.poisson(2, size=(20, 3)).astype(float))
    ann = AnnData(
        X=mat.copy(),
        obs=pd.DataFrame({"group": ["a"] * 10 + ["b"] * 10}, index=[f"c{i}" for i in range(20)]),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
        layers={"data": mat.copy()},
    )
    group_metrics(ann, "group", features=["g1", "g0"], **kwargs)
    expected = ann.uns["group_metrics"]
    group_metrics(ann, "group", features=["g1", "g0", "g1", "g1"], **kwargs)
    pd.testing.assert_frame_equal(ann.uns["group_metrics"], expected)
    assert not ann.uns["group_metrics"].duplicated(subset=["gene", "group"]).any()
