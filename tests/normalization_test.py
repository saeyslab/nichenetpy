# type: ignore

"""
Here we test the normalization functions.
"""

import numpy as np
import pytest

from nichenetpy.normalization import scale_quantile, scale_quantile_adapted, scaling_zscore

err_bound = 0.001


def equals_iter(xs, ys):
    for x, y in zip(xs, ys, strict=True):
        if abs(x - y) > err_bound:
            return False
    return True


def equals_ndarray(xs, ys):
    return equals_iter(xs.reshape(-1), ys.reshape(-1))


def template_scale_quantile(data, cutoff, exp, equals=equals_iter, by_row=False):
    res = scale_quantile(data, cutoff, by_row=by_row)
    assert equals(res, exp), f"the following output is incorrect: {res}"


def test_scale_quantile_list_0():
    template_scale_quantile([0.1, 0.25, 0.3, 0.5, 0.75, 0.9, 1.2], 0.2, [0, 0, 0.066, 0.393, 0.803, 1, 1])


def test_scale_quantile_list_1():
    template_scale_quantile(
        [[0.1, 0.25, 0.3, 0.5, 0.75, 0.9, 1.2], [0.2, 0.28, 0.3, 0.52, 0.7, 0.81, 1.1]],
        0.2,
        np.array([[0, 0, 0.066, 0.393, 0.803, 1, 1], [0, 0, 0.032, 0.468, 0.825, 1, 1]]),
        equals=equals_ndarray,
        by_row=True,
    )


def test_scale_quantile_list_2():
    template_scale_quantile(
        [[0.1, 0.2], [0.25, 0.28], [0.3, 0.3], [0.5, 0.52], [0.75, 0.7], [0.9, 0.81], [1.2, 1.1]],
        0.2,
        np.array([[0, 0], [0, 0], [0.066, 0.032], [0.393, 0.468], [0.803, 0.825], [1, 1], [1, 1]]),
        equals=equals_ndarray,
    )


def test_scale_quantile_ndarray_0():
    template_scale_quantile(
        np.array([0.1, 0.25, 0.3, 0.5, 0.75, 0.9, 1.2]), 0.2, np.array([0, 0, 0.066, 0.393, 0.803, 1, 1])
    )


def test_scale_quantile_ndarray_1():
    template_scale_quantile(
        np.array([[0.1, 0.25, 0.3, 0.5, 0.75, 0.9, 1.2], [0.2, 0.28, 0.3, 0.52, 0.7, 0.81, 1.1]]),
        0.2,
        np.array([[0, 0, 0.066, 0.393, 0.803, 1, 1], [0, 0, 0.032, 0.468, 0.825, 1, 1]]),
        equals=equals_ndarray,
        by_row=True,
    )


def test_scale_quantile_ndarray_2():
    template_scale_quantile(
        np.array([[0.1, 0.2], [0.25, 0.28], [0.3, 0.3], [0.5, 0.52], [0.75, 0.7], [0.9, 0.81], [1.2, 1.1]]),
        0.2,
        np.array([[0, 0], [0, 0], [0.066, 0.032], [0.393, 0.468], [0.803, 0.825], [1, 1], [1, 1]]),
        equals=equals_ndarray,
    )


def template_scale_quantile_adapted(data, cutoff, exp, equals=equals_iter):
    res = scale_quantile_adapted(data, cutoff)
    assert equals(res, exp), f"the following output is incorrect: {res}"


def test_scale_quantile_adapted_std_0():
    template_scale_quantile_adapted(
        [1, 5, 9, 16, 20, 32, 45, 50, 54, 71], 0, [0.001, 0.058, 0.115, 0.215, 0.272, 0.444, 0.630, 0.701, 0.758, 1.001]
    )


def test_scaling_zscore_tuple():
    # any sequence of floats, not only a list
    assert scaling_zscore((1.0, 2.0, 4.0)) == scaling_zscore([1.0, 2.0, 4.0])
    assert scaling_zscore((3.0,)) == [0]
    with pytest.raises(TypeError):
        scaling_zscore("123")


def test_scale_quantile_all_nan_column():
    # NaN values are ignored for the quantiles and stay NaN: a column of only NaN stays NaN, the other column is scaled
    data = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
    np.testing.assert_array_equal(scale_quantile(data, 0), [[np.nan, 0.0], [np.nan, 0.5], [np.nan, 1.0]])


@pytest.mark.parametrize("container", [list, np.array], ids=["list", "ndarray"])
def test_scaling_zscore_all_nan(container):
    # NaN values stay NaN (also when all values are NaN)
    assert np.isnan(np.asarray(scaling_zscore(container([np.nan, np.nan, np.nan])), dtype=float)).all()


@pytest.mark.parametrize("value", [3.0, np.nan], ids=["number", "nan"])
def test_scaling_zscore_single_value_ndarray(value):
    # a single value gives 0, also if it's NaN
    np.testing.assert_array_equal(scaling_zscore(np.array([value])), [0])
