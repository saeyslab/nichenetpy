# type: ignore

"""
Here we test some functions from nichenetpy.wilcoxon (the comparison with Seurat is in group_metrics_seurat_test.py,
the limma version in wilcoxon_limma_test.py).
"""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csc_matrix, csr_matrix

from nichenetpy.wilcoxon import wilcoxon_rank_sum_test


def _ann(mat, groups):
    obs = pd.DataFrame({"g": groups}, index=[f"c{i}" for i in range(len(groups))])
    ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(mat.shape[1])]))
    ann.layers["data"] = mat.copy()
    return ann


@pytest.mark.parametrize("missing_value", [None, np.nan])
@pytest.mark.parametrize("zero_row", [False, True])
def test_wilcoxon_rank_sum_test_cells_without_group(missing_value, zero_row):
    # a cell without a group is left out (with a warning): the same p-values as without that cell; it gave a KeyError
    # (non-zero values) or wrong p-values (only zeros)
    mat = np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 3.0], [4.0, 0.0], [5.0, 2.0], [0.0, 1.0]])
    if zero_row:
        mat[4] = 0
    groups = ["A", "A", "B", "B", missing_value, "B"]
    expected = wilcoxon_rank_sum_test(_ann(np.delete(mat, 4, axis=0), ["A", "A", "B", "B", "B"]), "g")
    for column in (groups, pd.Categorical(groups)):
        with pytest.warns(UserWarning, match="1 cells without a value in the column 'g' are left out"):
            result = wilcoxon_rank_sum_test(_ann(mat, column), "g")
        assert result == expected


# gene0 differs between the cells, gene1 is 0 in every cell, gene2 is 2 in every cell
CONSTANT_MAT = np.array([[1.0, 0, 2], [2, 0, 2], [0, 0, 2], [4, 0, 2], [5, 0, 2], [3, 0, 2]])


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix, csc_matrix])
@pytest.mark.parametrize("tie_correction", [True, False])
def test_wilcoxon_rank_sum_test_constant_gene(matrix_type, tie_correction):
    # a gene with the same value in every cell has no difference between the groups: the rank sums equal their means,
    # so the p-value is 1 for every group (with tie correction the variance is 0, without it z is 0)
    ann = _ann(CONSTANT_MAT, ["A", "A", "B", "B", "C", "C"])
    ann.layers["data"] = matrix_type(CONSTANT_MAT)
    result = wilcoxon_rank_sum_test(ann, "g", tie_correction=tie_correction)
    for group in ("A", "B", "C"):
        assert result[group][1:] == [1.0, 1.0]
        # the gene that differs between the cells is tested (the test can fail)
        assert result[group][0] < 1


@pytest.mark.parametrize("tie_correction", [True, False])
def test_wilcoxon_rank_sum_test_constant_gene_many_cells(tie_correction):
    # with 330,292 cells n^3 can't be represented exactly as a float, and the variance of a gene with the same value in
    # every cell computed in floats is slightly negative; it is 0, so the p-value is 1
    n = 330_292
    # gene0 is 0 in every cell, gene1 is 2 in every cell
    mat = csc_matrix((np.full(n, 2.0), (np.arange(n), np.ones(n, dtype=int))), shape=(n, 2))
    obs = pd.DataFrame({"g": ["A"] * 10 + ["B"] * (n - 10)}, index=[f"c{i}" for i in range(n)])
    ann = AnnData(X=mat, obs=obs, var=pd.DataFrame(index=["g0", "g1"]))
    assert wilcoxon_rank_sum_test(ann, "g", layer=None, tie_correction=tie_correction) == {
        "A": [1.0, 1.0],
        "B": [1.0, 1.0],
    }


@pytest.mark.parametrize("tie_correction", [True, False])
def test_wilcoxon_rank_sum_test_single_cell(tie_correction):
    # a single cell: its group contains every cell, so the p-value is 1
    result = wilcoxon_rank_sum_test(_ann(CONSTANT_MAT[:1], ["A"]), "g", tie_correction=tie_correction)
    assert result == {"A": [1.0, 1.0, 1.0]}


@pytest.mark.parametrize("tie_correction", [True, False])
def test_wilcoxon_rank_sum_test_single_group(tie_correction):
    # a group that contains every cell has no other cells to compare with: the variance is 0 and the p-value 1
    result = wilcoxon_rank_sum_test(_ann(CONSTANT_MAT, ["A"] * 6), "g", tie_correction=tie_correction)
    assert result == {"A": [1.0, 1.0, 1.0]}


@pytest.mark.parametrize("groups", [["A", "A", "B", "B", "C", "C"], ["A"] * 6], ids=["groups", "single-group"])
def test_wilcoxon_rank_sum_test_pvalues_are_float(groups):
    # every p-value is a float, also a p-value of 1 (variance 0), in the dict and in the dataframe
    result = wilcoxon_rank_sum_test(_ann(CONSTANT_MAT, groups), "g")
    assert all(type(pval) is float for pvals in result.values() for pval in pvals)
    df = wilcoxon_rank_sum_test(_ann(CONSTANT_MAT, groups), "g", as_dataframe=True)
    assert (df.dtypes == np.float64).all()
