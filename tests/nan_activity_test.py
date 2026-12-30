# type: ignore

"""
A ligand with a NaN activity is ranked last. The pearson correlation of a ligand whose ligand-target column is constant
on the background genes (e.g. a ligand without targets) is NaN; the rankings must put it after every ligand with an
activity (as NicheNetR's arrange(-activity)) and keep the other ligands in the order of their activity.
"""

import math

import matplotlib
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData

from nichenetpy.network import LigandReceptorNetwork
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.utils import _descending_nan_last
from nichenetpy.visualization import create_barcode_plot
from nichenetpy.wrappers import create_lfc_heatmap, run_nichenet, run_nichenet_cluster_de

matplotlib.use("Agg")

GENES = [f"g{i}" for i in range(30)] + ["R1", "R2", "R3", "R4"]
LIGANDS = ["L1", "L2", "L3", "L4"]


def _data():
    # 40 receiver cells (clusters RecA and RecB) with g0 ... g4 up in condition "oi" (= cluster RecA), and 10 sender
    # cells that express the ligands; L2 has no targets in the model, so its pearson correlation is NaN
    rng = np.random.default_rng(1)
    counts = rng.poisson(2, (50, len(GENES) + len(LIGANDS))).astype(float)
    counts[:20, :5] += 8
    obs = pd.DataFrame(
        {
            "celltype": ["Rec"] * 40 + ["Send"] * 10,
            "cluster": ["RecA"] * 20 + ["RecB"] * 20 + ["Send"] * 10,
            "cond": ["oi"] * 20 + ["ref"] * 20 + ["oi"] * 10,
        },
        index=[f"c{i}" for i in range(50)],
    )
    ann = AnnData(np.log1p(counts), obs=obs, var=pd.DataFrame(index=GENES + LIGANDS))
    ann.layers["data"] = ann.X.copy()
    mat = rng.random((len(GENES), len(LIGANDS)))
    mat[:, 1] = 0.0
    predictor = LigandActivityPredictor(mat, GENES, LIGANDS)
    lr_network = LigandReceptorNetwork([("L1", "R1"), ("L2", "R2"), ("L3", "R3"), ("L4", "R4")])
    return ann, predictor, lr_network


def _assert_ranked(ranking):
    # the activities from the highest to the lowest, the NaN activity of L2 last
    activities = [activity["pearson"] for _, activity in ranking]
    assert [ligand for ligand, _ in ranking][-1] == "L2"
    assert math.isnan(activities[-1])
    assert activities[:-1] == sorted(activities[:-1], reverse=True)


def test_descending_nan_last():
    values = [0.1, math.nan, -0.3, 0.5, math.nan, -0.1]
    ranked = sorted(values, key=_descending_nan_last)
    assert ranked[:4] == [0.5, 0.1, -0.1, -0.3]
    assert all(math.isnan(v) for v in ranked[4:])
    # ties (and NaN values) are broken by the ligand
    items = [("B", math.nan), ("A", math.nan), ("D", 0.2), ("C", 0.2)]
    assert [k for k, _ in sorted(items, key=lambda x: (_descending_nan_last(x[1]), x[0]))] == ["C", "D", "A", "B"]


def test_run_nichenet_nan_activity_last():
    ann, predictor, lr_network = _data()
    res = run_nichenet(
        ann,
        predictor,
        lr_network,
        "Rec",
        "cond",
        "oi",
        "ref",
        sender_celltypes=["Send"],
        ligands_top_n=3,
        target_evaluation_metric="pearson",
    )
    _assert_ranked(res["ligand_activities_sorted"])
    assert res["best_upstream_ligands"] == [ligand for ligand, _ in res["ligand_activities_sorted"][:3]]
    assert "L2" not in res["best_upstream_ligands"]
    _assert_ranked(res["ligand_activities_sorted_focused"])
    assert "L2" not in res["best_upstream_ligands_focused"]


def test_run_nichenet_cluster_de_nan_activity_last():
    ann, predictor, lr_network = _data()
    res = run_nichenet_cluster_de(
        ann,
        predictor,
        lr_network,
        "RecA",
        "RecB",
        sender_celltypes=["Send"],
        celltype_col="cluster",
        ligands_top_n=None,
        target_evaluation_metric="pearson",
    )
    # the ligands in the order of their activity (the activities themselves aren't sorted)
    _assert_ranked([(ligand, res["ligand_activities"][ligand]) for ligand in res["best_upstream_ligands"]])


def test_create_lfc_heatmap_nan_activity_last():
    ligand_activities = {"L1": {"pearson": 0.2}, "L2": {"pearson": math.nan}, "L3": {"pearson": 0.1}}
    lfcs = [(["L1", "L2", "L3"], [1.0, 2.0, 3.0])]
    fig, ax = create_lfc_heatmap(["S1"], ligand_activities, lfcs, target_evaluation_metric="pearson")
    assert [label.get_text() for label in ax.get_yticklabels()] == ["L1", "L3", "L2"]


def test_create_barcode_plot_nan_activity_last():
    agnostic = {"A": {"pearson": 0.2}, "B": {"pearson": math.nan}, "C": {"pearson": 0.1}}
    focused = {"B": {"pearson": math.nan}, "A": {"pearson": 0.3}}
    fig, ax = create_barcode_plot(agnostic, focused, max_ligands=3, target_evaluation_metric="pearson")
    # the agnostic labels from the top (the y-axis is inverted): A, C, then B with its NaN activity
    y = {text.get_text(): text.get_position()[1] for text in ax.texts if text.get_position()[0] == pytest.approx(0.59)}
    assert sorted(y, key=y.get) == ["A", "C", "B"]
