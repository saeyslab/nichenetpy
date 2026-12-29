# type: ignore

"""
Argument type checks of the public functions in nichenetpy.visualization and nichenetpy.wrappers.

Each case calls a function with valid tiny arguments, except for one argument that gets a value of a wrong type. The
expected outcome is the documented TypeError, with a message that names that argument ("<arg> should ...").
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csr_matrix

from nichenetpy.network import LigandReceptorNetwork, WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.visualization import (
    assign_ligands_to_celltype,
    create_barcode_plot,
    create_mushroom_plot,
    create_radar_plot,
    get_ligand_signaling_path,
    heatmap_1d,
    heatmap_2d,
    marker_plot,
    prepare_ligand_target_visualization,
    visualize_ligand_signaling_graph,
)
from nichenetpy.wrappers import (
    calculate_fraction_top_predicted,
    calculate_fraction_top_predicted_fisher,
    create_ligand_activity_hist,
    create_ligand_links_circos_plot,
    create_ligand_receptor_links_prioritization_circos_plot,
    get_top_predicted_genes,
    normalize_single_cell_ligand_activities,
    run_nichenet,
    run_nichenet_cluster_de,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _check(func, valid, arg, value):
    # the valid arguments with one argument replaced by a wrongly typed value
    kwargs = dict(valid)
    kwargs[arg] = value
    with pytest.raises(TypeError, match=rf"^{arg} should"):
        func(**kwargs)


# valid tiny arguments per function


def _predictor():
    return LigandActivityPredictor(
        np.asfortranarray([[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]), ["g0", "g1", "g2"], ["L1", "L2"]
    )


def _ann():
    obs = pd.DataFrame({"celltype": ["A", "A", "B", "B"], "condition": ["c", "c", "d", "d"]})
    obs.index = [f"cell{i}" for i in range(4)]
    mat = np.array([[1.0, 0.0], [0.0, 1.0], [3.0, 1.0], [2.0, 0.0]])
    ann = AnnData(X=mat, obs=obs, var=pd.DataFrame(index=["L1", "L2"]))
    ann.layers["data"] = mat
    return ann


def _links_df():
    return pd.DataFrame({"from": ["L1"], "to": ["TF1"], "weight": [1.0]})


def _activities():
    return {"L1": {"aupr_corrected": 0.5}, "L2": {"aupr_corrected": 0.3}}


def _predictions():
    return pd.DataFrame({"gene": ["g0", "g1"], "response": [1, 0], "prediction": [0.9, 0.1]})


# visualization


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("predictor", "predictor", id="predictor"),
        pytest.param("ligand_target_links", 5, id="ligand_target_links"),
        pytest.param("cutoff", "0.25", id="cutoff"),
        pytest.param("cutoff", True, id="cutoff-bool"),
        pytest.param("cutoff", 1j, id="cutoff-complex"),
    ],
)
def test_prepare_ligand_target_visualization(arg, value):
    valid = {"predictor": _predictor(), "ligand_target_links": [("L1", "g0", 0.1)], "cutoff": 0.25}
    _check(prepare_ligand_target_visualization, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("vals", 5, id="vals"),
        pytest.param("labels", 5, id="labels"),
        pytest.param("cmap", 5, id="cmap"),
        pytest.param("figsize", [8, 8], id="figsize"),
        pytest.param("title", 5, id="title"),
        pytest.param("cbar_label", 5, id="cbar_label"),
    ],
)
def test_heatmap_1d(arg, value):
    valid = {"vals": [0.1, 0.2], "labels": ["a", "b"]}
    _check(heatmap_1d, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("xlabels", 5, id="xlabels"),
        pytest.param("ylabels", 5, id="ylabels"),
        pytest.param("cmap", 5, id="cmap"),
        pytest.param("figsize", [5, 5], id="figsize"),
        pytest.param("cbar_position", 5, id="cbar_position"),
        pytest.param("cbar_orientation", 5, id="cbar_orientation"),
        pytest.param("cbar_label", 5, id="cbar_label"),
        pytest.param("xtitle", 5, id="xtitle"),
        pytest.param("ytitle", 5, id="ytitle"),
        pytest.param("mat", np.array([[0.1, 0.2], [0.3, 0.4]], dtype=object), id="mat-object"),
        pytest.param("mat", np.array([["0.1", "0.2"], ["0.3", "0.4"]]), id="mat-str"),
        pytest.param("mat", np.array([[0.1, 0.2], [0.3, 0.4j]]), id="mat-complex"),
    ],
)
def test_heatmap_2d(arg, value):
    # two columns: a matrix with one column is drawn by heatmap_1d
    valid = {"mat": np.array([[0.1, 0.2], [0.3, 0.4]]), "xlabels": ["a", "b"], "ylabels": ["c", "d"]}
    _check(heatmap_2d, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("ltf_matrix", np.ones((1, 2)), id="ltf_matrix"),
        pytest.param("ligands_oi", 5, id="ligands_oi"),
        pytest.param("targets_oi", 5, id="targets_oi"),
        pytest.param("all_ligands", 5, id="all_ligands"),
        pytest.param("all_targets", 5, id="all_targets"),
        pytest.param("lr_sig", {"from": ["L1"], "to": ["TF1"], "weight": [1.0]}, id="lr_sig"),
        pytest.param("gr", {"from": ["TF1"], "to": ["T1"], "weight": [1.0]}, id="gr"),
        pytest.param("top_n_regulators", 4.0, id="top_n_regulators"),
        pytest.param("minmax_scaling", 0, id="minmax_scaling"),
    ],
)
def test_get_ligand_signaling_path(arg, value):
    valid = {
        "ltf_matrix": csr_matrix(np.ones((1, 2))),
        "ligands_oi": ["L1"],
        "targets_oi": ["T1"],
        "all_ligands": ["L1"],
        "all_targets": ["TF1", "T1"],
        "lr_sig": _links_df(),
        "gr": pd.DataFrame({"from": ["TF1"], "to": ["T1"], "weight": [1.0]}),
    }
    _check(get_ligand_signaling_path, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("tf_signaling", {"from": ["L1"], "to": ["TF1"], "weight": [1.0]}, id="tf_signaling"),
        pytest.param("tf_regulatory", {"from": ["TF1"], "to": ["T1"], "weight": [1.0]}, id="tf_regulatory"),
        pytest.param("ligands_oi", 5, id="ligands_oi"),
        pytest.param("targets_oi", 5, id="targets_oi"),
        pytest.param("node_size", 1300.0, id="node_size"),
        pytest.param("arrow_size", 10.0, id="arrow_size"),
        pytest.param("label_size", 12.0, id="label_size"),
        pytest.param("seed", 0.5, id="seed"),
    ],
)
def test_visualize_ligand_signaling_graph(arg, value):
    valid = {
        "tf_signaling": _links_df(),
        "tf_regulatory": pd.DataFrame({"from": ["TF1"], "to": ["T1"], "weight": [1.0]}),
        "ligands_oi": ["L1"],
        "targets_oi": ["T1"],
    }
    _check(visualize_ligand_signaling_graph, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("ann", np.ones((4, 2)), id="ann"),
        pytest.param("ligands", 5, id="ligands"),
        pytest.param("celltype_col", 5, id="celltype_col"),
        pytest.param("condition_oi", 5, id="condition_oi"),
        pytest.param("condition_col", 5, id="condition_col"),
        pytest.param("layer", 5, id="layer"),
        pytest.param("denormalize", 5, id="denormalize"),
    ],
)
def test_assign_ligands_to_celltype(arg, value):
    valid = {"ann": _ann(), "ligands": ["L1", "L2"], "condition_oi": "c", "condition_col": "condition"}
    _check(assign_ligands_to_celltype, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("ligand_activities_agnostic", 5, id="ligand_activities_agnostic"),
        pytest.param("ligand_activities_focused", 5, id="ligand_activities_focused"),
        pytest.param("x_col_barcode", "0.1", id="x_col_barcode"),
        pytest.param("x_col_barcode", True, id="x_col_barcode-bool"),
        pytest.param("x_col_barcode", 1j, id="x_col_barcode-complex"),
        pytest.param("x_col_rank", "0.4", id="x_col_rank"),
        pytest.param("x_col_rank", True, id="x_col_rank-bool"),
        pytest.param("x_col_rank", 1j, id="x_col_rank-complex"),
        pytest.param("x_col_agnostic", "0.6", id="x_col_agnostic"),
        pytest.param("x_col_agnostic", True, id="x_col_agnostic-bool"),
        pytest.param("x_col_agnostic", 1j, id="x_col_agnostic-complex"),
        pytest.param("x_col_focused", "0.9", id="x_col_focused"),
        pytest.param("x_col_focused", True, id="x_col_focused-bool"),
        pytest.param("x_col_focused", 1j, id="x_col_focused-complex"),
        pytest.param("r", "0.005", id="r"),
        pytest.param("r", True, id="r-bool"),
        pytest.param("r", 1j, id="r-complex"),
        pytest.param("max_ligands", 20.0, id="max_ligands"),
    ],
)
def test_create_barcode_plot(arg, value):
    valid = {"ligand_activities_agnostic": _activities(), "ligand_activities_focused": _activities()}
    _check(create_barcode_plot, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("df", {"prioritization_rank": [1]}, id="df"),
        pytest.param("figsize_scale", "4", id="figsize_scale"),
        pytest.param("figsize_scale", True, id="figsize_scale-bool"),
        pytest.param("figsize_scale", 1j, id="figsize_scale-complex"),
        pytest.param("top_n", 30.0, id="top_n"),
        pytest.param("use_absolute_rank", 0, id="use_absolute_rank"),
        pytest.param("size_prefix", 5, id="size_prefix"),
        pytest.param("color_prefix", 5, id="color_prefix"),
        pytest.param("max_rows", 20.0, id="max_rows"),
    ],
)
def test_create_mushroom_plot(arg, value):
    # the type checks come before the dataframe is used, so its columns don't matter
    valid = {"df": pd.DataFrame({"prioritization_rank": [1]})}
    _check(create_mushroom_plot, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("x", 5, id="x"),
        pytest.param("y", 5, id="y"),
        pytest.param("a", 5, id="a"),
        pytest.param("xlabel", 5, id="xlabel"),
        pytest.param("ylabel", 5, id="ylabel"),
        pytest.param("alabel", 5, id="alabel"),
        pytest.param("clabel", 5, id="clabel"),
        # a bool is a Number, but isn't accepted as a marker size
        pytest.param("max_marker_size", True, id="max_marker_size"),
        pytest.param("max_marker_size", 1j, id="max_marker_size-complex"),
        pytest.param("num_ticks_x", 10.0, id="num_ticks_x"),
        pytest.param("num_ticks_y", 10.0, id="num_ticks_y"),
        pytest.param("c", 5, id="c"),
        pytest.param("val2color", 5, id="val2color"),
    ],
)
def test_marker_plot(arg, value):
    valid = {
        "x": [1.0, 2.0],
        "y": [1.0, 2.0],
        "a": [1.0, 2.0],
        "labels": ["A", "B"],
        "xlabel": "x",
        "ylabel": "y",
        "alabel": "a",
    }
    _check(marker_plot, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("data", 5, id="data"),
        pytest.param("cmap", 5, id="cmap"),
        pytest.param("figsize", 9, id="figsize"),
        pytest.param("max_val", "1", id="max_val"),
        pytest.param("max_val", True, id="max_val-bool"),
        pytest.param("max_val", 1j, id="max_val-complex"),
    ],
)
def test_create_radar_plot(arg, value):
    valid = {"data": [[1.0, 2.0, 3.0]], "value_labels": ["a", "b", "c"]}
    _check(create_radar_plot, valid, arg, value)


# wrappers


@pytest.mark.parametrize(("arg", "value"), [pytest.param("top_n", 30.0, id="top_n")])
def test_create_ligand_activity_hist(arg, value):
    valid = {"ligand_activities_sorted": list(_activities().items())}
    _check(create_ligand_activity_hist, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("colors", ["red", "blue"], id="colors"),
        pytest.param("inter_space", "5", id="inter_space"),
        pytest.param("inter_space", True, id="inter_space-bool"),
        pytest.param("inter_space", 1j, id="inter_space-complex"),
        pytest.param("intra_space", "1", id="intra_space"),
        pytest.param("intra_space", True, id="intra_space-bool"),
        pytest.param("intra_space", 1j, id="intra_space-complex"),
        pytest.param("opacity", 0.5, id="opacity"),
    ],
)
def test_create_ligand_receptor_links_prioritization_circos_plot(arg, value):
    valid = {
        "senders": ["A"],
        "receivers": ["B"],
        "ligands": ["L1"],
        "receptors": ["R1"],
        "colors": {"A": "red", "B": "blue"},
    }
    _check(create_ligand_receptor_links_prioritization_circos_plot, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("circos_links", {"ligand": ["L1"], "ligand_type": ["A"], "target": ["T1"]}, id="circos_links"),
        pytest.param("colors", ["red", "blue"], id="colors"),
        pytest.param("dest_name", 5, id="dest_name"),
        pytest.param("inter_space", "5", id="inter_space"),
        pytest.param("inter_space", True, id="inter_space-bool"),
        pytest.param("inter_space", 1j, id="inter_space-complex"),
        pytest.param("intra_space", "1", id="intra_space"),
        pytest.param("intra_space", True, id="intra_space-bool"),
        pytest.param("intra_space", 1j, id="intra_space-complex"),
        pytest.param("opacity", 0.5, id="opacity"),
    ],
)
def test_create_ligand_links_circos_plot(arg, value):
    valid = {
        "circos_links": pd.DataFrame({"ligand": ["L1"], "ligand_type": ["A"], "target": ["T1"]}),
        "colors": {"A": "red", "target": "blue"},
        "dest_name": "target",
    }
    _check(create_ligand_links_circos_plot, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("affected_gene_predictions", {"response": [1, 0]}, id="affected_gene_predictions"),
        pytest.param("quantile_cutoff", "0.95", id="quantile_cutoff"),
        pytest.param("quantile_cutoff", True, id="quantile_cutoff-bool"),
        pytest.param("quantile_cutoff", 1j, id="quantile_cutoff-complex"),
    ],
)
def test_calculate_fraction_top_predicted(arg, value):
    _check(calculate_fraction_top_predicted, {"affected_gene_predictions": _predictions()}, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("affected_gene_predictions", {"response": [1, 0]}, id="affected_gene_predictions"),
        pytest.param("quantile_cutoff", "0.95", id="quantile_cutoff"),
        pytest.param("quantile_cutoff", True, id="quantile_cutoff-bool"),
        pytest.param("quantile_cutoff", 1j, id="quantile_cutoff-complex"),
    ],
)
def test_calculate_fraction_top_predicted_fisher(arg, value):
    _check(calculate_fraction_top_predicted_fisher, {"affected_gene_predictions": _predictions()}, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("quantile_cutoff", "0.95", id="quantile_cutoff"),
        pytest.param("quantile_cutoff", True, id="quantile_cutoff-bool"),
        pytest.param("quantile_cutoff", 1j, id="quantile_cutoff-complex"),
    ],
)
def test_get_top_predicted_genes(arg, value):
    _check(get_top_predicted_genes, {"affected_gene_predictions": _predictions()}, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [pytest.param("ligand_activities", {"cell": ["c1"], "ligand": ["L1"], "aupr": [0.5]}, id="ligand_activities")],
)
def test_normalize_single_cell_ligand_activities(arg, value):
    _check(normalize_single_cell_ligand_activities, {}, arg, value)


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


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("ann", np.zeros((6, 3)), id="ann"),
        pytest.param("predictor", np.zeros((3, 1)), id="predictor"),
        pytest.param("lr_network", [("L1", "R1")], id="lr_network"),
        pytest.param("receiver", 5, id="receiver"),
        pytest.param("condition_col", 5, id="condition_col"),
        pytest.param("condition_oi", 5, id="condition_oi"),
        pytest.param("condition_ref", 5, id="condition_ref"),
        pytest.param("sender_celltypes", 5, id="sender_celltypes"),
        pytest.param("layer", 5, id="layer"),
        pytest.param("celltype_col", 5, id="celltype_col"),
        pytest.param("max_pval_adj", "0.05", id="max_pval_adj"),
        pytest.param("max_pval_adj", True, id="max_pval_adj-bool"),
        pytest.param("max_pval_adj", 1j, id="max_pval_adj-complex"),
        pytest.param("min_abs_lfc", "0.25", id="min_abs_lfc"),
        pytest.param("min_abs_lfc", True, id="min_abs_lfc-bool"),
        pytest.param("min_abs_lfc", 1j, id="min_abs_lfc-complex"),
        pytest.param("expression_pct", "0.1", id="expression_pct"),
        pytest.param("expression_pct", True, id="expression_pct-bool"),
        pytest.param("expression_pct", 1j, id="expression_pct-complex"),
        pytest.param("ligands_top_n", 1.5, id="ligands_top_n"),
        pytest.param("targets_top_n", 1.5, id="targets_top_n"),
        pytest.param("lr_sig", [("L1", "R1", 1.0)], id="lr_sig"),
        pytest.param("get_ltl", 1, id="get_ltl"),
        pytest.param("get_lfc", 1, id="get_lfc"),
        pytest.param("get_prioritization_table", 1, id="get_prioritization_table"),
        pytest.param("case_control", 1, id="case_control"),
        pytest.param("use_scanpy", 1, id="use_scanpy"),
        pytest.param("lfc_denormalize", 5, id="lfc_denormalize"),
        pytest.param("target_evaluation_metric", 5, id="target_evaluation_metric"),
    ],
)
def test_run_nichenet(arg, value):
    valid = {
        **_nichenet_args(),
        "receiver": "R",
        "condition_col": "condition",
        "condition_oi": "case",
        "condition_ref": "ctrl",
        "sender_celltypes": ["S"],
        "lr_sig": WeightedNetwork([("L1", "R1", 1.0)]),
    }
    _check(run_nichenet, valid, arg, value)


@pytest.mark.parametrize(
    ("arg", "value"),
    [
        pytest.param("ann", np.zeros((6, 3)), id="ann"),
        pytest.param("predictor", np.zeros((3, 1)), id="predictor"),
        pytest.param("lr_network", [("L1", "R1")], id="lr_network"),
        pytest.param("receiver_affected", 5, id="receiver_affected"),
        pytest.param("receiver_reference", 5, id="receiver_reference"),
        pytest.param("sender_celltypes", 5, id="sender_celltypes"),
        pytest.param("layer", 5, id="layer"),
        pytest.param("celltype_col", 5, id="celltype_col"),
        pytest.param("max_pval_adj", "0.05", id="max_pval_adj"),
        pytest.param("max_pval_adj", True, id="max_pval_adj-bool"),
        pytest.param("max_pval_adj", 1j, id="max_pval_adj-complex"),
        pytest.param("lfc_cutoff", "0.25", id="lfc_cutoff"),
        pytest.param("lfc_cutoff", True, id="lfc_cutoff-bool"),
        pytest.param("lfc_cutoff", 1j, id="lfc_cutoff-complex"),
        pytest.param("expression_pct", "0.1", id="expression_pct"),
        pytest.param("expression_pct", True, id="expression_pct-bool"),
        pytest.param("expression_pct", 1j, id="expression_pct-complex"),
        pytest.param("ligands_top_n", 1.5, id="ligands_top_n"),
        pytest.param("targets_top_n", 1.5, id="targets_top_n"),
        pytest.param("lfc_denormalize", 5, id="lfc_denormalize"),
        pytest.param("geneset", 5, id="geneset"),
        pytest.param("target_evaluation_metric", 5, id="target_evaluation_metric"),
    ],
)
def test_run_nichenet_cluster_de(arg, value):
    valid = {
        **_nichenet_args(),
        "receiver_affected": "R_case",
        "receiver_reference": "R_ctrl",
        "sender_celltypes": ["S"],
        "celltype_col": "cluster",
    }
    _check(run_nichenet_cluster_de, valid, arg, value)
