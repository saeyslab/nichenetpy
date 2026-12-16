# type: ignore

"""
The Wilcoxon rank sum test of nichenetpy.wilcoxon against ground truth.

wilcoxon_rank_sum_test tests each group against all other cells with the two-sided normal approximation, with tie and
continuity correction: the same test as scipy.stats.mannwhitneyu(method="asymptotic", use_continuity=True). Without tie
correction the expected p-values are computed by hand from the textbook formula.
wilcoxon_rank_sum_test_with_correlation is compared with limma::rankSumTestWithCorrelation (data/wilcoxon_limma).
"""

import os
from math import erfc, sqrt

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix
from scipy.stats import mannwhitneyu, rankdata

from nichenetpy.wilcoxon import wilcoxon_rank_sum_test, wilcoxon_rank_sum_test_with_correlation

MATRIX_TYPES = [np.asarray, csr_matrix, csr_array, csc_matrix, csc_array]


def _data(seed=0, n_cells=60, n_genes=12):
    # values with many ties: zeros, negative and positive values rounded to one decimal (or integers)
    rng = np.random.default_rng(seed)
    mat = np.round(rng.normal(size=(n_cells, n_genes)), 1)
    mat[:, ::3] = rng.integers(-2, 3, size=(n_cells, len(range(0, n_genes, 3))))
    mat[rng.uniform(size=mat.shape) < 0.4] = 0
    # a gene with only negative values and zeros, and one with only positive values and zeros
    mat[:, 1] = -np.abs(mat[:, 1])
    mat[:, 2] = np.abs(mat[:, 2])
    groups = np.array(["A", "B", "C"])[rng.integers(0, 3, size=n_cells)]
    return mat, groups


def _ann(mat, groups, matrix_type=np.asarray):
    obs = pd.DataFrame({"group": groups}, index=[f"cell{i}" for i in range(mat.shape[0])])
    var = pd.DataFrame(index=[f"gene{i}" for i in range(mat.shape[1])])
    ann = AnnData(X=np.zeros(mat.shape), obs=obs, var=var)
    ann.layers["data"] = matrix_type(mat)
    return ann


def _scipy_pvals(mat, groups):
    # each group against all other cells
    return {
        group: mannwhitneyu(
            mat[groups == group], mat[groups != group], method="asymptotic", use_continuity=True, axis=0
        ).pvalue.tolist()
        for group in sorted(set(groups.tolist()))
    }


def _assert_same(result, expected):
    assert set(result) == set(expected)
    for group, pvals in expected.items():
        np.testing.assert_allclose(result[group], pvals, rtol=1e-10, atol=1e-300)


@pytest.mark.parametrize("matrix_type", MATRIX_TYPES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_wilcoxon_same_as_scipy(matrix_type, seed):
    mat, groups = _data(seed)
    # every gene has at least two different values, otherwise scipy gives NaN
    assert all(len(set(mat[:, i].tolist())) > 1 for i in range(mat.shape[1]))
    result = wilcoxon_rank_sum_test(_ann(mat, groups, matrix_type), "group")
    _assert_same(result, _scipy_pvals(mat, groups))


@pytest.mark.parametrize("matrix_type", MATRIX_TYPES)
def test_wilcoxon_same_as_scipy_genes(matrix_type):
    mat, groups = _data()
    genes = ["gene5", "gene1", "gene10"]
    result = wilcoxon_rank_sum_test(_ann(mat, groups, matrix_type), "group", as_dataframe=True, genes=genes)
    assert result.index.tolist() == genes
    expected = _scipy_pvals(mat[:, [5, 1, 10]], groups)
    _assert_same({group: result[group].tolist() for group in result.columns}, expected)


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix])
def test_wilcoxon_same_as_scipy_x(matrix_type):
    # layer=None uses ann.X
    mat, groups = _data()
    ann = _ann(mat, groups)
    ann.X = matrix_type(mat)
    del ann.layers["data"]
    _assert_same(wilcoxon_rank_sum_test(ann, "group", layer=None), _scipy_pvals(mat, groups))


def test_wilcoxon_same_as_scipy_two_groups():
    # with two groups both tests are the same test, so both groups get the same p-value
    mat, groups = _data()
    groups = np.where(groups == "A", "A", "B")
    result = wilcoxon_rank_sum_test(_ann(mat, groups), "group")
    _assert_same(result, _scipy_pvals(mat, groups))
    np.testing.assert_allclose(result["A"], result["B"], rtol=1e-12)


def test_wilcoxon_without_zeros_and_ties():
    # no zeros and no ties: the sparse ranking of the zeros isn't used
    rng = np.random.default_rng(3)
    mat = rng.normal(size=(40, 5))
    groups = np.array(["A", "B"])[rng.integers(0, 2, size=40)]
    result = wilcoxon_rank_sum_test(_ann(mat, groups, csc_matrix), "group")
    _assert_same(result, _scipy_pvals(mat, groups))


@pytest.mark.parametrize("matrix_type", [csr_matrix, csr_array, csc_matrix, csc_array])
def test_wilcoxon_explicit_zeros(matrix_type):
    # explicitly stored zeros are ranked as the implicit zeros (with a warning), the caller's matrix is left unchanged
    mat, groups = _data()
    rows, cols = np.nonzero(mat)
    data = mat[rows, cols]
    data[::5] = 0
    sparse = matrix_type((data, (rows, cols)), shape=mat.shape)
    n_stored = sparse.nnz
    dense = sparse.toarray()
    ann = _ann(dense, groups)
    ann.layers["data"] = sparse
    with pytest.warns(UserWarning, match="explicitly stored zeros"):
        result = wilcoxon_rank_sum_test(ann, "group")
    _assert_same(result, _scipy_pvals(dense, groups))
    assert ann.layers["data"].nnz == n_stored
    assert (ann.layers["data"].data == 0).sum() == len(data[::5])


def _pvals_without_tie_correction(x, groups):
    # the normal approximation of the Mann-Whitney U test with continuity correction, without tie correction:
    # U of the group from the average ranks, mean n1 n2 / 2 and variance n1 n2 (n + 1) / 12
    ranks = rankdata(x)
    n = len(x)
    output = {}
    for group in sorted(set(groups.tolist())):
        in_group = groups == group
        n1 = int(in_group.sum())
        n2 = n - n1
        u1 = ranks[in_group].sum() - n1 * (n1 + 1) / 2
        u = max(u1, n1 * n2 - u1)
        mean = n1 * n2 / 2
        sd = sqrt(n1 * n2 * (n + 1) / 12)
        z = (u - (0.5 if u > mean else 0) - mean) / sd
        output[group] = min(erfc(z / sqrt(2)), 1)
    return output


def test_wilcoxon_without_tie_correction_hand_computed():
    # a small case: x has ties among the negative values, the zeros and the positive values
    x = np.array([-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 3.0, 3.0, 5.0, -1.0])
    groups = np.array(["A", "A", "B", "A", "B", "B", "A", "B", "A", "B", "A", "B"])
    expected = _pvals_without_tie_correction(x, groups)
    # by hand: the ranks are 1.5 1.5 3.5 6 6 6 8 10 10 10 12 3.5, the rank sum of A is 1.5 + 1.5 + 6 + 8 + 10 + 12 =
    # 39, so U_A = 39 - 21 = 18 = n1 n2 / 2: no difference between the groups, p = 1
    assert expected == {"A": 1.0, "B": 1.0}
    x2 = np.array([-3.0, -2.0, -2.0, 0.0, 0.0, 1.0, 1.0, 2.0, 4.0, 4.0, 0.0, 5.0])
    groups2 = np.array(["A", "A", "A", "A", "B", "A", "B", "B", "B", "B", "A", "B"])
    expected2 = _pvals_without_tie_correction(x2, groups2)
    # by hand: sorted -3 (rank 1), -2 -2 (2.5), 0 0 0 (5), 1 1 (7.5), 2 (9), 4 4 (10.5), 5 (12); the values of A are
    # -3, -2, -2, 0, 1, 0 -> rank sum 1 + 2.5 + 2.5 + 5 + 7.5 + 5 = 23.5, U_A = 23.5 - 21 = 2.5, U = 36 - 2.5 = 33.5,
    # z = (33.5 - 0.5 - 18) / sqrt(36 * 13 / 12)
    assert expected2["A"] == pytest.approx(erfc((33.5 - 0.5 - 18) / sqrt(39) / sqrt(2)), rel=1e-12)
    for xs, gs, exp in ((x, groups, expected), (x2, groups2, expected2)):
        for matrix_type in MATRIX_TYPES:
            result = wilcoxon_rank_sum_test(_ann(xs.reshape(-1, 1), gs, matrix_type), "group", tie_correction=False)
            assert set(result) == set(exp)
            for group, p in exp.items():
                assert result[group] == pytest.approx([p], rel=1e-12)


def test_wilcoxon_tie_correction_hand_computed():
    # the second small case of the test above with tie correction: the variance is
    # n1 n2 / 12 (n + 1 - sum(t^3 - t) / (n (n - 1))) with tie groups of sizes 2 (-2), 3 (0), 2 (1), 2 (4)
    # -> sum(t^3 - t) = 6 + 24 + 6 + 6 = 42; U = 33.5 as above
    x2 = np.array([-3.0, -2.0, -2.0, 0.0, 0.0, 1.0, 1.0, 2.0, 4.0, 4.0, 0.0, 5.0])
    groups2 = np.array(["A", "A", "A", "A", "B", "A", "B", "B", "B", "B", "A", "B"])
    sd = sqrt(36 / 12 * (13 - 42 / (12 * 11)))
    expected = erfc((33.5 - 0.5 - 18) / sd / sqrt(2))
    result = wilcoxon_rank_sum_test(_ann(x2.reshape(-1, 1), groups2, csc_matrix), "group")
    assert result["A"] == pytest.approx([expected], rel=1e-12)
    assert result["B"] == pytest.approx([expected], rel=1e-12)


root = os.path.join(os.path.dirname(__file__), "data", "wilcoxon_limma")


def _limma_data():
    data = pd.read_csv(os.path.join(root, "data.csv"), index_col=0)  # genes x cells
    meta = pd.read_csv(os.path.join(root, "meta.csv"), index_col=0)
    reference = pd.read_csv(os.path.join(root, "pvals_limma.csv")).set_index(["gene", "group"])["pval"]
    return data, meta, reference


@pytest.mark.parametrize("index_type", ["positions", "mask", "generator"])
def test_wilcoxon_rank_sum_test_with_correlation_same_as_limma(index_type):
    # the reference is min(2 * min(less, greater), 1) of limma::rankSumTestWithCorrelation (correlation 0), see
    # data/wilcoxon_limma/README.md
    data, meta, reference = _limma_data()
    groups = meta["group"].to_numpy()
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        for gene in data.index.tolist():
            statistics = data.loc[gene].to_numpy()
            if index_type == "positions":
                index = np.flatnonzero(mask).tolist()
            elif index_type == "mask":
                index = mask
            else:
                index = (int(i) for i in np.flatnonzero(mask))
            lower, upper = wilcoxon_rank_sum_test_with_correlation(index, statistics)
            assert min(2 * min(lower, upper), 1) == pytest.approx(reference[(gene, group)], rel=1e-6)


def test_wilcoxon_rank_sum_test_with_correlation_sides():
    # the test group has the smallest values: the lower tail p-value is small, the upper one large
    statistics = np.arange(20, dtype=float)
    lower, upper = wilcoxon_rank_sum_test_with_correlation(list(range(5)), statistics)
    assert lower < 0.01
    assert upper > 0.99
    lower, upper = wilcoxon_rank_sum_test_with_correlation(list(range(15, 20)), statistics)
    assert lower > 0.99
    assert upper < 0.01


def _limma_correlation_reference(correlation, df):
    # both tails of limma::rankSumTestWithCorrelation with this correlation and df, see
    # data/wilcoxon_limma/generate_reference_correlation.R
    reference = pd.read_csv(os.path.join(root, "pvals_limma_correlation.csv"))
    reference = reference[(reference["correlation"] == correlation) & (reference["df"] == df)]
    return reference.set_index(["gene", "group"])


def _assert_correlation_same_as_limma(correlation, df, constant):
    data, meta, _ = _limma_data()
    reference = _limma_correlation_reference(correlation, df)
    groups = meta["group"].to_numpy()
    # genes with the same value in every cell (all ranks tied) or the other genes
    genes = [gene for gene in data.index.tolist() if (data.loc[gene].nunique() == 1) == constant]
    assert len(genes) > 0
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        for gene in genes:
            less, greater = wilcoxon_rank_sum_test_with_correlation(
                mask, data.loc[gene].to_numpy(), correlation=correlation, df=df
            )
            np.testing.assert_allclose(
                (less, greater), reference.loc[(gene, group), ["less", "greater"]].to_numpy(dtype=float), rtol=1e-6
            )


@pytest.mark.parametrize("correlation", [0, 0.1, 0.5])
@pytest.mark.parametrize("df", [np.inf, 10])
def test_wilcoxon_rank_sum_test_with_correlation_correlation_same_as_limma(correlation, df):
    _assert_correlation_same_as_limma(correlation, df, constant=False)


@pytest.mark.parametrize("correlation", [0, 0.5])
def test_wilcoxon_rank_sum_test_with_correlation_constant_gene_same_as_limma(correlation):
    # with all values tied (tie adjustment 1) limma's variance is 0, so both tails are 1
    _assert_correlation_same_as_limma(correlation, np.inf, constant=True)


@pytest.mark.parametrize("correlation", [0, 0.5])
@pytest.mark.parametrize("df", [np.inf, 10])
@pytest.mark.parametrize("index", [[True, True, False, False, False], [0, 1], [4]])
def test_wilcoxon_rank_sum_test_with_correlation_all_tied(correlation, df, index):
    # all values tied: both tails are 1 (limma's z-values are +inf and -inf), whatever the group, correlation and df
    less, greater = wilcoxon_rank_sum_test_with_correlation(index, np.full(5, 2.0), correlation=correlation, df=df)
    assert (less, greater) == (1.0, 1.0)
