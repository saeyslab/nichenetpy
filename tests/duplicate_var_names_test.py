# type: ignore

"""
Duplicate var_names (a gene name that occurs more than once, which AnnData allows with a warning): a gene that occurs
once can be selected, a gene that occurs more than once is ambiguous and raises a ValueError naming it. The ground
truth for a selected gene is the result on the same data with unique var_names.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nichenetpy.ann_utils import subset_ann
from nichenetpy.metrics import group_metrics
from nichenetpy.wilcoxon import wilcoxon_rank_sum_test

MESSAGE = r"the genes \['g1'\] occur more than once in the var_names"


def _ann(var_names):
    rng = np.random.default_rng(0)
    mat = np.log1p(rng.poisson(3, size=(20, 3)).astype(float))
    obs = pd.DataFrame({"group": ["a"] * 10 + ["b"] * 10}, index=[f"c{i}" for i in range(20)])
    with warnings.catch_warnings():
        # AnnData warns about duplicate var_names
        warnings.simplefilter("ignore", UserWarning)
        ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=var_names))
    ann.layers["data"] = mat.copy()
    return ann


DUPLICATE = ["g1", "g2", "g1"]
UNIQUE = ["g1", "g2", "g3"]


def test_subset_ann_duplicate_var_names():
    ann, unique = _ann(DUPLICATE), _ann(UNIQUE)
    result = subset_ann(ann, genes=["g2"])
    assert result.var_names.tolist() == ["g2"]
    np.testing.assert_array_equal(result.layers["data"], subset_ann(unique, genes=["g2"]).layers["data"])
    with pytest.raises(ValueError, match=MESSAGE):
        subset_ann(ann, genes=["g2", "g1"])
    # only cells: the var_names are kept
    assert subset_ann(ann, "a", val_col="group").var_names.tolist() == DUPLICATE


def test_group_metrics_duplicate_var_names():
    ann, unique = _ann(DUPLICATE), _ann(UNIQUE)
    group_metrics(ann, "group", features=["g2"])
    group_metrics(unique, "group", features=["g2"])
    pd.testing.assert_frame_equal(ann.uns["group_metrics"], unique.uns["group_metrics"])
    with pytest.raises(ValueError, match=MESSAGE):
        group_metrics(ann, "group", features=["g1"])
    # without features every gene is used
    with pytest.raises(ValueError, match=MESSAGE):
        group_metrics(ann, "group")
    with pytest.raises(ValueError, match=MESSAGE):
        group_metrics(ann, "group", wilcoxon_limma=True)


def test_wilcoxon_rank_sum_test_duplicate_var_names():
    ann, unique = _ann(DUPLICATE), _ann(UNIQUE)
    pd.testing.assert_frame_equal(
        wilcoxon_rank_sum_test(ann, "group", as_dataframe=True, layer="data", genes=["g2"]),
        wilcoxon_rank_sum_test(unique, "group", as_dataframe=True, layer="data", genes=["g2"]),
    )
    with pytest.raises(ValueError, match=MESSAGE):
        wilcoxon_rank_sum_test(ann, "group", as_dataframe=True, layer="data", genes=["g1"])
