# type: ignore

"""
Arguments documented as int accept a numpy integer (e.g. an element of a numpy array or a DataFrame column) with the
same result as the Python int, and reject a bool and a numpy bool with a TypeError, as before.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from nichenetpy.metrics import average_precision_at_k, dcg_at_k, ndcg_at_k, precision_at_k
from nichenetpy.model_construction import construct_weighted_networks
from nichenetpy.network import LigandReceptorNetwork, WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor, assess_rf_class_probabilities
from nichenetpy.typing import _is_int
from nichenetpy.utils import ncycle
from nichenetpy.visualization import (
    create_barcode_plot,
    create_mushroom_plot,
    get_ligand_signaling_path,
    marker_plot,
    visualize_ligand_signaling_graph,
)
from nichenetpy.wrappers import create_ligand_activity_hist, run_nichenet, run_nichenet_cluster_de


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1, True),
        (-3, True),
        (np.int64(1), True),
        (np.int32(1), True),
        (np.uint8(1), True),
        (True, False),
        (np.True_, False),
        (1.0, False),
        (np.float64(1), False),
        ("1", False),
        (None, False),
    ],
    ids=["int", "negative", "int64", "int32", "uint8", "bool", "numpy-bool", "float", "numpy-float", "str", "None"],
)
def test_is_int(value, expected):
    assert _is_int(value) is expected


# the functions, with valid tiny arguments, and how their result is compared


def _predictor():
    return LigandActivityPredictor(
        np.asfortranarray([[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]), ["g0", "g1", "g2"], ["L1", "L2"]
    )


def _rf_predictor():
    # 6 genes: at least 2 (the number of folds) in the gene set and in the background
    return LigandActivityPredictor(
        np.asfortranarray(np.arange(12.0).reshape(6, 2) / 12), [f"g{i}" for i in range(6)], ["L1", "L2"]
    )


def _source_network(links):
    return pd.DataFrame(links, columns=["from", "to", "source"])


def _activities():
    return {"L1": {"aupr_corrected": 0.5}, "L2": {"aupr_corrected": 0.3}, "L3": {"aupr_corrected": 0.1}}


def _mushroom_df():
    return pd.DataFrame(
        {
            "ligand": ["L1", "L2"],
            "receptor": ["R1", "R2"],
            "sender": ["S2", "S1"],
            "prioritization_rank": [1.0, 2.0],
            "scaled_avg_exprs_ligand": [1.0, 0.25],
            "scaled_avg_exprs_receptor": [0.5, 0.5],
            "scaled_pval_adapted_ligand": [0.2, 0.8],
            "scaled_pval_adapted_receptor": [0.4, 0.6],
        }
    )


def _nichenet_args():
    # receiver R (cells of the conditions case and ctrl; also the clusters R_case and R_ctrl in "cluster") and sender S
    obs = pd.DataFrame(
        {
            "celltype": ["R", "R", "R", "R", "S", "S"],
            "cluster": ["R_case", "R_ctrl", "R_case", "R_ctrl", "S", "S"],
            "condition": ["case", "ctrl", "case", "ctrl", "case", "ctrl"],
        },
        index=[f"cell{i}" for i in range(6)],
    )
    mat = np.array(
        [[1.0, 2.0, 0.0], [1.0, 0.0, 0.0], [2.0, 3.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 1.0]]
    )
    ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=["R1", "t0", "L1"]))
    ann.layers["data"] = mat.copy()
    predictor = LigandActivityPredictor(np.asfortranarray([[0.2], [0.9], [0.1]]), ["R1", "t0", "L1"], ["L1"])
    return {"ann": ann, "predictor": predictor, "lr_network": LigandReceptorNetwork([("L1", "R1")])}


def _pixels(result):
    # a plot as its rendered pixels (the current figure if the function returns None)
    fig = plt.gcf() if result is None else result[0]
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return pixels


def _list(result):
    return list(result)


def _same(result):
    return result


# (function, valid arguments, int argument, how the result is compared)
_CASES = {
    "precision_at_k-k": (precision_at_k, lambda: {"ranking": [1, 0, 2], "response": [1.0, 0.0, 1.0]}, "k", 1, _same),
    "dcg_at_k-k": (dcg_at_k, lambda: {"ranking": [1, 0, 2], "response": [1.0, 0.0, 1.0]}, "k", 1, _same),
    "average_precision_at_k-k": (
        average_precision_at_k,
        lambda: {"response": [1.0, 0.0, 1.0], "prediction": [0.9, 0.2, 0.5]},
        "k",
        1,
        _same,
    ),
    "ndcg_at_k-k": (
        ndcg_at_k,
        lambda: {"response": [1.0, 0.0, 1.0], "prediction": [0.9, 0.2, 0.5]},
        "k",
        1,
        _same,
    ),
    "construct_weighted_networks-n_output_networks": (
        construct_weighted_networks,
        lambda: {
            "lr_network": _source_network([("L1", "R1", "lr_src")]),
            "sig_network": _source_network([("R1", "T1", "sig_src")]),
            "gr_network": _source_network([("T1", "G1", "gr_src")]),
            "source_weights": {"lr_src": 1.0, "sig_src": 1.0, "gr_src": 1.0},
        },
        "n_output_networks",
        3,
        _same,
    ),
    "get_col-index": (lambda **kwargs: _predictor().get_col(**kwargs), lambda: {}, "index", 1, _same),
    "get_col-negative-index": (lambda **kwargs: _predictor().get_col(**kwargs), lambda: {}, "index", -1, _same),
    "get_weighted_ligand_target_links-n": (
        lambda **kwargs: _predictor().get_weighted_ligand_target_links(**kwargs),
        lambda: {"ligand": "L1", "geneset": ["g0", "g2"]},
        "n",
        1,
        _same,
    ),
    "assess_rf_class_probabilities-folds": (
        assess_rf_class_probabilities,
        lambda: {
            "geneset": {"g0", "g1"},
            "background_expressed_genes": {"g2", "g3", "g4", "g5"},
            "ligands_oi": ["L1", "L2"],
            "predictor": _rf_predictor(),
            "ntrees": 10,
            "random_state": 0,
        },
        "folds",
        2,
        _same,
    ),
    "assess_rf_class_probabilities-ntrees": (
        assess_rf_class_probabilities,
        lambda: {
            "folds": 2,
            "geneset": {"g0", "g1"},
            "background_expressed_genes": {"g2", "g3", "g4", "g5"},
            "ligands_oi": ["L1", "L2"],
            "predictor": _rf_predictor(),
            "random_state": 0,
        },
        "ntrees",
        10,
        _same,
    ),
    "assess_rf_class_probabilities-random_state": (
        assess_rf_class_probabilities,
        lambda: {
            "folds": 2,
            "geneset": {"g0", "g1"},
            "background_expressed_genes": {"g2", "g3", "g4", "g5"},
            "ligands_oi": ["L1", "L2"],
            "predictor": _rf_predictor(),
            "ntrees": 10,
        },
        "random_state",
        3,
        _same,
    ),
    "ncycle-n": (ncycle, lambda: {"it": [1, 2]}, "n", 2, _list),
    "get_ligand_signaling_path-top_n_regulators": (
        get_ligand_signaling_path,
        lambda: {
            # the regulators (rows, all_ligands) x the ligands (columns, all_targets), as the transposed ligand-tf matrix
            "ltf_matrix": csr_matrix(np.array([[1.0], [0.5]])),
            "ligands_oi": ["L1"],
            "targets_oi": ["T1"],
            "all_ligands": ["TF1", "TF2"],
            "all_targets": ["L1"],
            "lr_sig": pd.DataFrame({"from": ["L1", "L1"], "to": ["TF1", "TF2"], "weight": [1.0, 0.5]}),
            "gr": pd.DataFrame({"from": ["TF1", "TF2"], "to": ["T1", "T1"], "weight": [1.0, 0.5]}),
        },
        "top_n_regulators",
        1,
        _same,
    ),
}
_SIGNALING_GRAPH = {
    "tf_signaling": pd.DataFrame({"from": ["L1", "R1"], "to": ["R1", "TF1"], "weight": [1.0, 0.5]}),
    "tf_regulatory": pd.DataFrame({"from": ["TF1"], "to": ["T1"], "weight": [1.0]}),
    "ligands_oi": ["L1"],
    "targets_oi": ["T1"],
}
for _arg, _value in (("node_size", 1000), ("arrow_size", 12), ("label_size", 9), ("seed", 3)):
    _CASES[f"visualize_ligand_signaling_graph-{_arg}"] = (
        visualize_ligand_signaling_graph,
        lambda: dict(_SIGNALING_GRAPH),
        _arg,
        _value,
        _pixels,
    )
_CASES["create_barcode_plot-max_ligands"] = (
    create_barcode_plot,
    lambda: {"ligand_activities_agnostic": _activities(), "ligand_activities_focused": _activities()},
    "max_ligands",
    2,
    _pixels,
)
for _arg, _value in (("top_n", 1), ("max_rows", 2)):
    _CASES[f"create_mushroom_plot-{_arg}"] = (
        create_mushroom_plot,
        lambda: {"df": _mushroom_df()},
        _arg,
        _value,
        _pixels,
    )
for _arg in ("num_ticks_x", "num_ticks_y"):
    _CASES[f"marker_plot-{_arg}"] = (
        marker_plot,
        lambda: {
            "x": [1.0, 2.0],
            "y": [1.0, 2.0],
            "a": [1.0, 2.0],
            "labels": ["A", "B"],
            "xlabel": "x",
            "ylabel": "y",
            "alabel": "a",
        },
        _arg,
        4,
        _pixels,
    )
_CASES["create_ligand_activity_hist-top_n"] = (
    create_ligand_activity_hist,
    lambda: {"ligand_activities_sorted": list(_activities().items())},
    "top_n",
    2,
    _pixels,
)
# run_nichenet and run_nichenet_cluster_de: a numpy integer gives the same result in input_variants_test.py (with
# inputs that give a result); the type checks come before the analysis, so tiny arguments suffice for a bool
_BOOL_ONLY_CASES = {}
for _arg in ("ligands_top_n", "targets_top_n"):
    _BOOL_ONLY_CASES[f"run_nichenet-{_arg}"] = (
        run_nichenet,
        lambda: {
            **_nichenet_args(),
            "receiver": "R",
            "condition_col": "condition",
            "condition_oi": "case",
            "condition_ref": "ctrl",
            "sender_celltypes": ["S"],
            "lr_sig": WeightedNetwork([("L1", "R1", 1.0)]),
        },
        _arg,
    )
    _BOOL_ONLY_CASES[f"run_nichenet_cluster_de-{_arg}"] = (
        run_nichenet_cluster_de,
        lambda: {
            **_nichenet_args(),
            "receiver_affected": "R_case",
            "receiver_reference": "R_ctrl",
            "sender_celltypes": ["S"],
            "celltype_col": "cluster",
        },
        _arg,
    )


def _assert_equal(result, expected):
    # equal results: values, numpy arrays, DataFrames and (nested) dicts, lists and tuples of them
    if isinstance(expected, dict):
        assert isinstance(result, dict)
        assert list(result) == list(expected)
        for key in expected:
            _assert_equal(result[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(result) is type(expected)
        assert len(result) == len(expected)
        for r, e in zip(result, expected, strict=True):
            _assert_equal(r, e)
    elif isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(result, expected)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(result, expected)
    elif isinstance(expected, float) and np.isnan(expected):
        assert np.isnan(result)
    else:
        assert result == expected
        # a Python int stays a Python int in the result
        assert type(result) is type(expected)


@pytest.mark.parametrize("case", list(_CASES))
def test_numpy_integer_same_as_int(case):
    func, valid, arg, value, compare = _CASES[case]
    expected = compare(func(**valid(), **{arg: value}))
    result = compare(func(**valid(), **{arg: np.int64(value)}))
    _assert_equal(result, expected)


@pytest.mark.parametrize("bool_value", [True, np.True_], ids=["bool", "numpy-bool"])
@pytest.mark.parametrize("case", list(_CASES) + list(_BOOL_ONLY_CASES))
def test_bool_rejected(case, bool_value):
    func, valid, arg = _CASES[case][:3] if case in _CASES else _BOOL_ONLY_CASES[case]
    with pytest.raises(TypeError, match=rf"^{arg} should"):
        func(**valid(), **{arg: bool_value})
