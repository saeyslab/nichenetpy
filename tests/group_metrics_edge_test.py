# type: ignore

"""
Edge cases of nichenetpy.metrics.group_metrics, checked against the definition in its docstring: a gene is only tested
and reported in a comparison if it passes the filters (min_pct, min_abs_lfc); the p-values are those of the Wilcoxon
rank sum test of the group against the reference cells (scipy.stats.mannwhitneyu as ground truth, see
wilcoxon_scipy_test.py) and pval_adj is the p-value times the number of genes in the AnnData object, at most 1.
"""

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix
from scipy.stats import mannwhitneyu

from nichenetpy.metrics import group_metrics

COLUMNS = ["gene", "group", "lfc", "pct", "pct_ref", "pval", "pval_adj"]
N_GENES = 6


def _data():
    # 20 cells per group; B is a copy of C, A is C + 2 for genes 0-3 and a copy of C for genes 4 and 5
    rng = np.random.default_rng(0)
    c = np.round(rng.uniform(0, 3, size=(20, N_GENES)), 2)
    c[rng.uniform(size=c.shape) < 0.3] = 0
    a = c.copy()
    a[:, :4] += 2
    mat = np.vstack([a, c.copy(), c])
    groups = ["A"] * 20 + ["B"] * 20 + ["C"] * 20
    return mat, np.array(groups)


def _ann(mat, groups, matrix_type=np.asarray):
    obs = pd.DataFrame({"group": groups}, index=[f"cell{i}" for i in range(mat.shape[0])])
    ann = AnnData(X=np.zeros(mat.shape), obs=obs, var=pd.DataFrame(index=[f"gene{i}" for i in range(mat.shape[1])]))
    ann.layers["data"] = matrix_type(mat)
    return ann


@pytest.mark.parametrize("group_ref", [None, "C"])
@pytest.mark.parametrize("group_oi", [None, "A"])
@pytest.mark.parametrize("kwargs", [{"min_abs_lfc": 100}, {"min_pct": 1.1}])
def test_group_metrics_no_gene_passes_filters(group_ref, group_oi, kwargs):
    # nothing to test: an empty table with all columns, the p-value columns included
    mat, groups = _data()
    ann = _ann(mat, groups)
    group_metrics(ann, "group", group_oi=group_oi, group_ref=group_ref, **kwargs)
    result = ann.uns["group_metrics"]
    assert len(result) == 0
    assert sorted(result.columns.tolist()) == sorted(COLUMNS)


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix])
def test_group_metrics_group_ref_group_without_test_genes(matrix_type):
    # with group_ref C, group B (a copy of C) has a log fold change of 0 for every gene, so it has no genes to test and
    # is left out; group A is only reported for genes 0-3 (genes 4 and 5 are copies of C)
    mat, groups = _data()
    ann = _ann(mat, groups, matrix_type)
    group_metrics(ann, "group", group_ref="C", min_abs_lfc=0.1)
    result = ann.uns["group_metrics"]
    assert sorted(result.columns.tolist()) == sorted(COLUMNS)
    assert set(result["group"].tolist()) == {"A"}
    result = result.set_index("gene").loc[[f"gene{i}" for i in range(4)]]
    assert len(result) == 4
    a = mat[groups == "A"]
    c = mat[groups == "C"]
    expected = mannwhitneyu(a[:, :4], c[:, :4], method="asymptotic", use_continuity=True, axis=0).pvalue
    np.testing.assert_allclose(result["pval"].to_numpy(), expected, rtol=1e-10)
    np.testing.assert_allclose(result["pval_adj"].to_numpy(), np.minimum(expected * N_GENES, 1), rtol=1e-10)
    np.testing.assert_allclose(result["pct"].to_numpy(), (a[:, :4] != 0).mean(axis=0))
    np.testing.assert_allclose(result["pct_ref"].to_numpy(), (c[:, :4] != 0).mean(axis=0))


def test_group_metrics_one_vs_rest_same_as_scipy():
    # without group_ref each group is tested against all other cells
    mat, groups = _data()
    ann = _ann(mat, groups)
    group_metrics(ann, "group")
    result = ann.uns["group_metrics"]
    for group in ("A", "B", "C"):
        rows = result[result["group"] == group].set_index("gene").loc[[f"gene{i}" for i in range(N_GENES)]]
        expected = mannwhitneyu(
            mat[groups == group], mat[groups != group], method="asymptotic", use_continuity=True, axis=0
        ).pvalue
        np.testing.assert_allclose(rows["pval"].to_numpy(), expected, rtol=1e-10)
        np.testing.assert_allclose(rows["pval_adj"].to_numpy(), np.minimum(expected * N_GENES, 1), rtol=1e-10)
