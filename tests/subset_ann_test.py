# type: ignore

"""
Here we test subset_ann.
"""

import os

import anndata
import numpy as np
import pandas as pd

from nichenetpy.ann_utils import subset_ann

root = os.path.dirname(__file__)
ann_2000_50 = anndata.io.read_h5ad(os.path.join(root, "data/AnnData/anndata_2000_50.h5"))


def template_subset_ann_celltype(ann, celltype, layers=None, celltype_col="celltype", empty=False):
    res = subset_ann(ann, val=celltype, layers=layers, val_col=celltype_col)
    if empty:
        assert res is None, "expected None to be returned"
        return
    else:
        assert type(res) is anndata.AnnData, f"wrong return type, expected AnnData, got {type(res)}"
    if type(celltype) is str:
        for ct in res.obs[celltype_col]:
            assert ct == celltype, f"expected celltype to be {celltype}, got {ct}"
    elif type(celltype) is list:
        for ct in res.obs[celltype_col]:
            assert ct in celltype, f"expected celltype to be in {celltype}, got {ct}"
    for layer in res.layers.keys():
        res_shape = res.layers[layer].shape
        exp_shape = (len(res.obs), ann.layers[layer].shape[1])
        assert res_shape == exp_shape, f"expected shape of {layer}-layer to be {exp_shape}, got {res_shape}"


def test_subset_ann_celltype_0():
    template_subset_ann_celltype(ann_2000_50, "B", layers=["data"])


def test_subset_ann_celltype_1():
    template_subset_ann_celltype(ann_2000_50, ["CD4 T", "CD8 T"], layers=["data"])


def test_subset_ann_celltype_2():
    template_subset_ann_celltype(ann_2000_50, "CD4 T")


def _tiny_ann():
    # 3 cells (A, B, A) x 2 genes, the "data" layer is 10 times X
    obs = pd.DataFrame({"celltype": ["A", "B", "A"]}, index=["c0", "c1", "c2"])
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    return anndata.AnnData(X=X, obs=obs, var=pd.DataFrame(index=["g0", "g1"]), layers={"data": 10 * X})


def test_subset_ann_nothing_to_subset():
    # without values and genes nothing is subsetted: None
    assert subset_ann(_tiny_ann()) is None


def test_subset_ann_no_layers():
    # with layers=[] only X is subsetted (layers that aren't subsetted aren't in the output)
    res = subset_ann(_tiny_ann(), val="A", genes=["g1"], layers=[])
    # the named layers (anndata lists X as the layer None)
    assert [key for key in res.layers.keys() if key is not None] == []
    np.testing.assert_array_equal(res.X, [[2.0], [6.0]])
    assert res.obs_names.tolist() == ["c0", "c2"]
    assert res.var_names.tolist() == ["g1"]
