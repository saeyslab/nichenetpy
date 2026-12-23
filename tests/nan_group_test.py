# type: ignore

"""
Cells without a group (NaN in the groupby or celltype column) are left out of the averaged expression: they're in no
group, so there is no NaN group (a column or rows of NaN) and no "Mean of empty slice" warning. The ground truth is
computed by hand from the cells with a group.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nichenetpy.extraction import average_expression
from nichenetpy.prioritization import get_avg_exp

# counts of 5 cells and 2 genes; cell c3 has no celltype
COUNTS = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [7.0, 6.0], [2.0, 2.0]])
CELLTYPES = ["A", "A", "B", np.nan, "B"]


def _ann(dtype):
    obs = pd.DataFrame({"celltype": pd.Series(CELLTYPES, dtype=dtype).to_numpy()}, index=[f"c{i}" for i in range(5)])
    ann = AnnData(X=COUNTS.copy(), obs=obs, var=pd.DataFrame(index=["g1", "g2"]))
    ann.layers["counts"] = COUNTS.copy()
    return ann


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_average_expression_nan_group(dtype):
    ann = _ann(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = average_expression(ann, "celltype")
    # A: cells c0 and c1, B: cells c2 and c4
    assert result.columns.tolist() == ["A", "B"]
    np.testing.assert_allclose(result["A"], [2.0, 1.0])
    np.testing.assert_allclose(result["B"], [3.5, 3.0])
    # a NaN key isn't a value of the column either
    assert average_expression(ann, "celltype", keys=["B", np.nan]).columns.tolist() == ["B"]
    with pytest.raises(ValueError, match="none of the keys"):
        average_expression(ann, "celltype", keys=[np.nan])


@pytest.mark.parametrize("dtype", ["object", "category"])
def test_get_avg_exp_nan_celltype(dtype):
    ann = _ann(dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = get_avg_exp(ann, "celltype")
    assert result["celltype"].tolist() == ["A", "A", "B", "B"]
    assert result["gene"].tolist() == ["g1", "g2", "g1", "g2"]
    # counts divided by the library size of the cell and multiplied by 10000, then averaged per celltype
    relative = COUNTS / COUNTS.sum(axis=1, keepdims=True) * 10000
    expected = np.concatenate([relative[[0, 1]].mean(axis=0), relative[[2, 4]].mean(axis=0)])
    np.testing.assert_allclose(result["avg_exp"], expected)
