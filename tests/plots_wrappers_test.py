# type: ignore

"""
Tests of the plot functions in nichenetpy.wrappers.

The expected content of a plot is its input: the values, labels and colors the figure shows are compared to the input
data (after the transformation the docstring documents), not to an earlier image of the plot.
"""

import matplotlib

matplotlib.use("Agg")

from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PatchCollection, QuadMesh
from matplotlib.colors import to_rgba

from nichenetpy.network import WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.visualization import prepare_ligand_receptor_visualization
from nichenetpy.wrappers import (
    create_lfc_heatmap,
    create_ligand_activity_heatmap,
    create_ligand_activity_hist,
    create_ligand_links_circos_plot,
    create_ligand_receptor_links_prioritization_circos_plot,
    create_prior_interaction_potential_heatmap,
    create_regulatory_potential_heatmap,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _tick_labels(labels):
    return [label.get_text() for label in labels]


def _mesh(ax):
    return [c for c in ax.collections if isinstance(c, QuadMesh)][0]


def _cells(ax):
    # the values of a 2d heatmap by (y label, x label)
    values = np.asarray(_mesh(ax).get_array())
    rows = _tick_labels(ax.get_yticklabels())
    cols = _tick_labels(ax.get_xticklabels())
    return {(r, c): values[i, j] for i, r in enumerate(rows) for j, c in enumerate(cols)}


ACTIVITIES = [
    ("L2", {"aupr_corrected": 0.5, "auroc": 0.9}),
    ("L1", {"aupr_corrected": 0.3, "auroc": 0.6}),
    ("L4", {"aupr_corrected": 0.3, "auroc": 0.8}),
    ("L3", {"aupr_corrected": 0.1, "auroc": 0.7}),
]


# create_ligand_activity_hist


@pytest.mark.parametrize(("top_n", "line_x"), [(1, 0.5), (2, 0.3), (4, 0.1), (100, 0.1)])
def test_create_ligand_activity_hist(top_n, line_x):
    fig, ax = create_ligand_activity_hist(ACTIVITIES, xtitle="X", ytitle="Y", top_n=top_n)
    # a histogram of all activities in 40 bins between the smallest and the largest activity
    bars = ax.patches
    assert len(bars) == 40
    assert sum(bar.get_height() for bar in bars) == len(ACTIVITIES)
    assert bars[0].get_x() == pytest.approx(0.1)
    assert bars[-1].get_x() + bars[-1].get_width() == pytest.approx(0.5)
    # the dashed line at the activity of the top_n-th ligand (the last one if there are fewer ligands)
    assert len(ax.lines) == 1
    assert ax.lines[0].get_xdata()[0] == pytest.approx(line_x)
    assert ax.lines[0].get_linestyle() == "--"
    assert ax.get_xlabel() == "X"
    assert ax.get_ylabel() == "Y"


def test_create_ligand_activity_hist_metric():
    fig, ax = create_ligand_activity_hist(iter(ACTIVITIES), target_evaluation_metric="auroc", top_n=2)
    assert ax.patches[0].get_x() == pytest.approx(0.6)
    assert ax.lines[0].get_xdata()[0] == pytest.approx(0.6)


@pytest.mark.parametrize(("activities", "top_n"), [([], 30), (ACTIVITIES, 0)])
def test_create_ligand_activity_hist_invalid(activities, top_n):
    with pytest.raises(ValueError):
        create_ligand_activity_hist(activities, top_n=top_n)


# create_ligand_activity_heatmap


def test_create_ligand_activity_heatmap():
    fig, ax = create_ligand_activity_heatmap((e for e in ACTIVITIES), title="T", cbar_label="CB")
    # one cell per ligand, in the input order from the top (the y-axis is inverted)
    np.testing.assert_array_equal(np.asarray(_mesh(ax).get_array()).ravel(), [0.5, 0.3, 0.3, 0.1])
    assert _tick_labels(ax.get_yticklabels()) == ["L2", "L1", "L4", "L3"]
    assert ax.yaxis_inverted()
    assert ax.get_title() == "T"
    assert fig.axes[1].get_ylabel() == "CB"
    assert _mesh(ax).get_cmap().name == "YlOrRd"


def test_create_ligand_activity_heatmap_metric():
    fig, ax = create_ligand_activity_heatmap(ACTIVITIES, target_evaluation_metric="auroc")
    np.testing.assert_array_equal(np.asarray(_mesh(ax).get_array()).ravel(), [0.9, 0.6, 0.8, 0.7])


def test_create_ligand_activity_heatmap_empty():
    with pytest.raises(ValueError):
        create_ligand_activity_heatmap(e for e in [])


# create_regulatory_potential_heatmap


def test_create_regulatory_potential_heatmap():
    targets = ["T1", "T2", "T3", "T4"]
    ligands = ["L1", "L2", "L3"]
    # regulatory potential of ligand j (column) on target i (row)
    mat = np.asfortranarray(
        [
            [0.9, 0.1, 0.0],
            [0.4, 0.8, 0.05],
            [0.2, 0.7, 0.02],
            [0.6, 0.3, 0.01],
        ]
    )
    predictor = LigandActivityPredictor(mat, targets, ligands)
    links = [("L1", "T1", 0.9), ("L1", "T4", 0.6), ("L2", "T2", 0.8), ("L2", "T3", 0.7), ("L3", "T2", 0.05)]
    fig, ax = create_regulatory_potential_heatmap(predictor, links, xtitle="X", ytitle="Y", cbar_label="CB")
    # the scores of the linked ligands and targets in the model, scores under the 0.33 quantile of the link weights are
    # set to 0, and ligands and targets without a score left are left out
    cutoff = np.quantile([w for _, _, w in links], 0.33)
    expected = {}
    for j, ligand in enumerate(ligands):
        for i, target in enumerate(targets):
            expected[(ligand, target)] = mat[i, j] if mat[i, j] >= cutoff else 0.0
    kept_ligands = sorted(ligand for ligand in ligands if any(expected[(ligand, t)] for t in targets))
    kept_targets = sorted(target for target in targets if any(expected[(lig, target)] for lig in ligands))
    assert kept_ligands == ["L1", "L2"]
    # the ligands are the rows (y), the targets the columns (x)
    assert sorted(_tick_labels(ax.get_yticklabels())) == kept_ligands
    assert sorted(_tick_labels(ax.get_xticklabels())) == kept_targets
    cells = _cells(ax)
    assert cells == pytest.approx({(lig, t): expected[(lig, t)] for lig in kept_ligands for t in kept_targets})
    assert ax.get_xlabel() == "X"
    assert ax.get_ylabel() == "Y"
    assert fig.axes[1].get_xlabel() == "CB"
    assert _mesh(ax).get_cmap().name == "Blues"


# create_prior_interaction_potential_heatmap


def test_create_prior_interaction_potential_heatmap():
    links = [("L1", "R1", 0.5), ("L1", "R2", 0.2), ("L2", "R2", 0.9), ("L3", "R3", 0.4)]
    fig, ax = create_prior_interaction_potential_heatmap(WeightedNetwork(links), cbar_label="CB")
    # the ligands are the rows (y), the receptors the columns (x); a ligand-receptor pair without a link is 0
    assert sorted(_tick_labels(ax.get_yticklabels())) == ["L1", "L2", "L3"]
    assert sorted(_tick_labels(ax.get_xticklabels())) == ["R1", "R2", "R3"]
    weights = {(lig, rec): w for lig, rec, w in links}
    cells = _cells(ax)
    assert cells == pytest.approx(
        {(lig, rec): weights.get((lig, rec), 0.0) for lig in ["L1", "L2", "L3"] for rec in ["R1", "R2", "R3"]}
    )
    assert ax.get_xlabel() == "receptors"
    assert ax.get_ylabel() == "ligands"
    assert _mesh(ax).get_cmap().name == "Oranges"


@pytest.mark.parametrize("clustering", ["correlation", "binary"])
def test_create_prior_interaction_potential_heatmap_clustering(clustering):
    # the rows and columns of the heatmap are in the order of prepare_ligand_receptor_visualization with clustering
    links = [("L1", "R1", 0.9), ("L1", "R2", 0.1), ("L2", "R3", 0.5), ("L3", "R1", 0.1), ("L3", "R2", 0.9)]
    _, ligands, receptors = prepare_ligand_receptor_visualization(WeightedNetwork(links), clustering=clustering)
    fig, ax = create_prior_interaction_potential_heatmap(WeightedNetwork(links), clustering=clustering)
    assert _tick_labels(ax.get_yticklabels()) == ligands
    assert _tick_labels(ax.get_xticklabels()) == receptors


@pytest.mark.parametrize("order_hclust", ["both", "ligands", "receptors", "none"])
def test_create_prior_interaction_potential_heatmap_order_hclust(order_hclust):
    # order_hclust and ligand_ranking are passed on: the heatmap is in the order of prepare_ligand_receptor_visualization
    links = [("L1", "R1", 0.9), ("L1", "R2", 0.1), ("L2", "R3", 0.5), ("L3", "R1", 0.1), ("L3", "R2", 0.9)]
    ranking = ["L2", "L3", "L1"]
    _, ligands, receptors = prepare_ligand_receptor_visualization(
        WeightedNetwork(links), order_hclust=order_hclust, ligand_ranking=ranking
    )
    fig, ax = create_prior_interaction_potential_heatmap(
        WeightedNetwork(links), order_hclust=order_hclust, ligand_ranking=ranking
    )
    assert _tick_labels(ax.get_yticklabels()) == ligands
    assert _tick_labels(ax.get_xticklabels()) == receptors
    if order_hclust in ("none", "receptors"):
        # the best ligand at the top (the last row)
        assert ligands == ["L1", "L3", "L2"]


# create_lfc_heatmap


def test_create_lfc_heatmap():
    ligand_activities = {
        "L1": {"aupr_corrected": 0.2},
        "L2": {"aupr_corrected": 0.5},
        "L3": {"aupr_corrected": 0.1},
    }
    # the log fold changes in each sender cell type (L4 has no activity, so it isn't shown)
    lfcs = [(["L1", "L2", "L3", "L4"], [1.0, 2.0, 3.0, 4.0]), (["L3", "L2", "L1", "L4"], [-3.0, -2.0, -1.0, -4.0])]
    fig, ax = create_lfc_heatmap(["S1", "S2"], ligand_activities, lfcs)
    # rows: the ligands from the most to the least active (from the top, the y-axis is inverted); columns: the senders
    assert _tick_labels(ax.get_yticklabels()) == ["L2", "L1", "L3"]
    assert ax.yaxis_inverted()
    assert _tick_labels(ax.get_xticklabels()) == ["S1", "S2"]
    np.testing.assert_array_equal(np.asarray(_mesh(ax).get_array()), [[2.0, -2.0], [1.0, -1.0], [3.0, -3.0]])
    # the x-axis at the top, the color bar on the right
    assert ax.xaxis.get_label_position() == "top"
    assert ax.get_xlabel() == "cell types"
    assert fig.axes[1].get_ylabel() == "LFC"


def test_create_lfc_heatmap_single_sender_and_metric():
    ligand_activities = {"L1": {"auroc": 0.2}, "L2": {"auroc": 0.5}}
    fig, ax = create_lfc_heatmap(
        ["S1"], ligand_activities, [(["L1", "L2"], [1.0, 2.0])], target_evaluation_metric="auroc"
    )
    assert _tick_labels(ax.get_yticklabels()) == ["L2", "L1"]
    np.testing.assert_array_equal(np.asarray(_mesh(ax).get_array()).ravel(), [2.0, 1.0])
    assert _tick_labels(ax.get_xticklabels()) == ["S1"]


# circos plots


def _circos_paths(ax):
    # pycirclize draws the gene rectangles and the links in one PatchCollection
    collections = [c for c in ax.collections if isinstance(c, PatchCollection)]
    assert len(collections) == 1
    return collections[0]


def _expected_circos_colors(links, colors, opacity):
    # one rectangle per (sender/receiver side, group, gene) in the color of its group, and one link per input link in
    # the color of the sender group with alpha = opacity / max(opacity)
    max_opacity = max(opacity)
    rects = {("send", sg, s) for (sg, s), _ in links} | {("rec", rg, r) for _, (rg, r) in links}
    expected = [to_rgba(colors[group]) for _, group, _ in rects]
    expected += [to_rgba(colors[sg], w / max_opacity) for ((sg, _), _), w in zip(links, opacity, strict=True)]
    # a gene label per rectangle (a gene in two sectors has two rectangles)
    return Counter(tuple(np.round(color, 6)) for color in expected), sorted(gene for _, _, gene in rects)


def _circos_colors(ax):
    return Counter(tuple(np.round(color, 6)) for color in _circos_paths(ax).get_facecolors())


def _circos_gene_labels(ax):
    return sorted(text.get_text() for text in ax.texts)


@pytest.mark.parametrize("opacity", [None, [1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 2.0, 1.0]])
@pytest.mark.parametrize("sender_receiver_space", [0, 3])
def test_create_ligand_links_circos_plot(opacity, sender_receiver_space):
    df = pd.DataFrame(
        {
            "ligand": ["A", "A", "B", "C"],
            "ligand_type": ["S1", "S1", "S2", "General"],
            "target": ["T1", "T2", "T1", "T3"],
        }
    )
    colors = {"S1": "red", "S2": "blue", "General": "gray", "target": "green"}
    fig, ax = create_ligand_links_circos_plot(
        df,
        colors,
        "target",
        # a generator: the opacity is read twice (its maximum and the value of each link)
        opacity=None if opacity is None else (w for w in opacity),
        sender_receiver_space=sender_receiver_space,
    )
    links = [
        ((group, ligand), ("target", target))
        for group, ligand, target in zip(
            df["ligand_type"].tolist(), df["ligand"].tolist(), df["target"].tolist(), strict=True
        )
    ]
    expected_colors, genes = _expected_circos_colors(links, colors, [1.0] * len(links) if opacity is None else opacity)
    assert _circos_colors(ax) == expected_colors
    assert _circos_gene_labels(ax) == genes
    assert _tick_labels(ax.get_legend().get_texts()) == list(colors)


def test_create_ligand_receptor_links_prioritization_circos_plot():
    senders = ["S1", "S1", "S2"]
    receivers = ["R1", "R2", "R1"]
    ligands = ["A", "B", "A"]
    receptors = ["X", "Y", "X"]
    colors = {"S1": "red", "S2": "blue", "R1": "green", "R2": "orange"}
    opacity = [0.5, 1.0, 0.25]
    fig, ax = create_ligand_receptor_links_prioritization_circos_plot(
        senders, receivers, ligands, receptors, colors, opacity=opacity, sender_receiver_space=2
    )
    links = list(zip(zip(senders, ligands, strict=True), zip(receivers, receptors, strict=True), strict=True))
    expected_colors, genes = _expected_circos_colors(links, colors, opacity)
    assert _circos_colors(ax) == expected_colors
    assert _circos_gene_labels(ax) == genes
    assert _tick_labels(ax.get_legend().get_texts()) == list(colors)


def test_circos_plot_opacity_length():
    df = pd.DataFrame({"ligand": ["A", "B"], "ligand_type": ["S1", "S1"], "target": ["T1", "T2"]})
    with pytest.raises(ValueError):
        create_ligand_links_circos_plot(df, {"S1": "red", "target": "green"}, "target", opacity=[1.0])
