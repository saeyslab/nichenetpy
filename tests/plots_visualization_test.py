# type: ignore

"""
Tests of the plot functions in nichenetpy.visualization.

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
from anndata import AnnData
from matplotlib import colormaps
from matplotlib.collections import PatchCollection, PathCollection, QuadMesh
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Rectangle, Wedge
from scipy.sparse import csc_matrix, csr_array

from nichenetpy.visualization import (
    assign_ligands_to_celltype,
    create_barcode_plot,
    create_mushroom_plot,
    create_radar_plot,
    gradient_image,
    heatmap_1d,
    heatmap_2d,
    marker_plot,
    visualize_ligand_signaling_graph,
)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def _texts(ax):
    return [text.get_text() for text in ax.texts]


def _tick_labels(labels):
    return [label.get_text() for label in labels]


# heatmap_1d


def test_heatmap_1d_shows_values_and_labels():
    vals = [3.0, 1.0, 2.0]
    labels = ["a", "b", "c"]
    fig, ax = heatmap_1d(vals, labels, title="title", cbar_label="cbar", cmap="Blues")
    mesh = ax.collections[0]
    assert isinstance(mesh, QuadMesh)
    # one cell per value, in the order of the labels (bottom to top)
    np.testing.assert_array_equal(np.asarray(mesh.get_array()).ravel(), vals)
    assert _tick_labels(ax.get_yticklabels()) == labels
    np.testing.assert_array_equal(ax.get_yticks(), [0.5, 1.5, 2.5])
    # the color scale covers the values
    assert mesh.get_clim() == (1.0, 3.0)
    assert mesh.get_cmap().name == "Blues"
    assert ax.get_title() == "title"
    # the color bar is an extra axes with the label
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == "cbar"
    assert not ax.get_xaxis().get_visible()


def test_heatmap_1d_generator_and_no_colorbar():
    fig, ax = heatmap_1d((v for v in [0.5, 0.25]), ("x", "y"))
    np.testing.assert_array_equal(np.asarray(ax.collections[0].get_array()).ravel(), [0.5, 0.25])
    # no color bar without cbar_label
    assert len(fig.axes) == 1
    assert ax.get_title() == ""


# heatmap_2d


@pytest.mark.parametrize(
    "mat",
    [
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        csc_matrix(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
        csr_array(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])),
    ],
)
def test_heatmap_2d_shows_matrix_and_labels(mat):
    fig, ax = heatmap_2d(mat, ["x1", "x2", "x3"], ["y1", "y2"], xtitle="X", ytitle="Y", cbar_label="cbar")
    mesh = ax.collections[0]
    assert isinstance(mesh, QuadMesh)
    # a list of rows: row i is drawn at y = i, column j at x = j
    np.testing.assert_array_equal(np.asarray(mesh.get_array()), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    coordinates = mesh.get_coordinates()
    np.testing.assert_array_equal(coordinates[0, :, 0], [-0.5, 0.5, 1.5, 2.5])
    np.testing.assert_array_equal(coordinates[:, 0, 1], [-0.5, 0.5, 1.5])
    assert _tick_labels(ax.get_xticklabels()) == ["x1", "x2", "x3"]
    np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2])
    assert _tick_labels(ax.get_yticklabels()) == ["y1", "y2"]
    np.testing.assert_array_equal(ax.get_yticks(), [0, 1])
    assert ax.get_xlabel() == "X"
    assert ax.get_ylabel() == "Y"
    assert mesh.get_clim() == (1.0, 6.0)
    # the color bar (an extra axes) has the label
    assert len(fig.axes) == 2
    assert fig.axes[1].get_xlabel() == "cbar"


def test_heatmap_2d_single_row():
    # one row has cells of height 1 around y = 0, with the colors it has in a heatmap with more rows
    _, ax = heatmap_2d([[1.0, 2.0, 3.0]], ["x1", "x2", "x3"], ["y1"])
    mesh = ax.collections[0]
    np.testing.assert_array_equal(np.asarray(mesh.get_array()), [[1.0, 2.0, 3.0]])
    coordinates = mesh.get_coordinates()
    np.testing.assert_array_equal(coordinates[0, :, 0], [-0.5, 0.5, 1.5, 2.5])
    np.testing.assert_array_equal(coordinates[:, 0, 1], [-0.5, 0.5])
    np.testing.assert_array_equal(ax.get_yticks(), [0])
    assert ax.get_ylim() == (-0.5, 0.5)
    _, ax2 = heatmap_2d([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], ["x1", "x2", "x3"], ["y1", "y2"])
    np.testing.assert_array_equal(mesh.get_facecolors(), ax2.collections[0].get_facecolors()[:3])


def test_heatmap_2d_single_column():
    # a matrix with one column is drawn as a 1d heatmap with the x label
    fig, ax = heatmap_2d([[1.0], [4.0]], ["x1"], ["y1", "y2"], xtitle="X", ytitle="Y")
    np.testing.assert_array_equal(np.asarray(ax.collections[0].get_array()).ravel(), [1.0, 4.0])
    assert _tick_labels(ax.get_xticklabels()) == ["x1"]
    assert _tick_labels(ax.get_yticklabels()) == ["y1", "y2"]
    assert ax.get_xaxis().get_visible()
    assert ax.get_xlabel() == "X"
    assert ax.get_ylabel() == "Y"


@pytest.mark.parametrize(
    ("xlabels", "ylabels"),
    [(["x1", "x2"], ["y1", "y2"]), (["x1", "x2", "x3"], ["y1"])],
)
def test_heatmap_2d_label_count_mismatch(xlabels, ylabels):
    with pytest.raises(ValueError):
        heatmap_2d([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], xlabels, ylabels)


def test_heatmap_2d_not_2d():
    with pytest.raises(ValueError):
        heatmap_2d(np.zeros((2, 2, 2)), ["x1", "x2"], ["y1", "y2"])


# create_radar_plot


def test_create_radar_plot_shows_data():
    data = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    labels = ["a", "b", "c"]
    fig, ax = create_radar_plot(data, labels, max_val=5)
    theta = np.linspace(0, 2 * np.pi, 3, endpoint=False)
    # one closed line per data row: the angles of the variables and the values, with the first point repeated
    assert len(ax.lines) == 2
    for line, row in zip(ax.lines, data, strict=True):
        x, y = line.get_data()
        np.testing.assert_allclose(x, [*theta, theta[0]])
        np.testing.assert_allclose(y, [*row, row[0]])
    # one filled polygon per row, in the color of its line
    fills = [patch for patch in ax.patches if patch.get_label() == "_nolegend_"]
    assert len(fills) == 2
    for line, fill in zip(ax.lines, fills, strict=True):
        np.testing.assert_allclose(fill.get_facecolor()[:3], to_rgba(line.get_color())[:3])
    # the variable labels at the angles of the variables, the grid at 1/5 ... 4/5 of max_val
    assert _tick_labels(ax.get_xticklabels()) == labels
    np.testing.assert_allclose(ax.get_xticks(), theta)
    np.testing.assert_allclose(ax.get_yticks(), [1.0, 2.0, 3.0, 4.0])
    # drawing the figure draws the polygon grid lines through the radar transform
    fig.canvas.draw()


def test_create_radar_plot_default_max_and_generators():
    # max_val defaults to the largest value; rows and labels can be generators
    fig, ax = create_radar_plot((np.array(row) for row in [[1.0, 10.0], [2.0, 4.0]]), (label for label in ["a", "b"]))
    np.testing.assert_allclose(ax.get_yticks(), [2.0, 4.0, 6.0, 8.0])
    assert _tick_labels(ax.get_xticklabels()) == ["a", "b"]
    np.testing.assert_allclose(ax.lines[1].get_data()[1], [2.0, 4.0, 2.0])


# create_barcode_plot


def _barcode_input():
    # agnostic ranking: A (0.5), B and C tied (0.4, by name), D, E; focused ranking: B, D, A
    agnostic = {
        "A": {"aupr_corrected": 0.5},
        "B": {"aupr_corrected": 0.4},
        "C": {"aupr_corrected": 0.4},
        "D": {"aupr_corrected": 0.1},
        "E": {"aupr_corrected": 0.05},
    }
    focused = {"B": {"aupr_corrected": 0.4}, "D": {"aupr_corrected": 0.3}, "A": {"aupr_corrected": 0.2}}
    return agnostic, focused


def test_create_barcode_plot_slope_graph():
    agnostic, focused = _barcode_input()
    x_col_rank, x_col_agnostic, x_col_focused = 0.4, 0.6, 0.9
    fig, ax = create_barcode_plot(agnostic, focused, max_ligands=4)
    texts = [(text.get_text(), to_rgba(text.get_color()), text.get_position()[0]) for text in ax.texts]
    # the column title and the ranks 1 ... max_ligands
    assert [t for t, _, x in texts if x == x_col_rank] == ["Rank", "1", "2", "3", "4"]
    # the top max_ligands of the agnostic ranking, red if the ligand isn't in the focused ranking
    agnostic_labels = [(t, c) for t, c, x in texts if x == pytest.approx(x_col_agnostic - 0.01)]
    assert agnostic_labels == [
        ("A", to_rgba("black")),
        ("B", to_rgba("black")),
        ("C", to_rgba("red")),
        ("D", to_rgba("black")),
    ]
    # the focused labels of the ligands with a focused rank <= max_ligands
    assert sorted(t for t, _, x in texts if x == pytest.approx(x_col_focused + 0.01)) == ["A", "B", "D"]
    # a line from the agnostic to the focused rank of each ligand in both top lists
    assert len(ax.lines) == 3
    circles = [patch for patch in ax.patches if isinstance(patch, Circle)]
    # 4 agnostic dots, 3 focused dots and the red dot of the legend
    assert len(circles) == 8
    assert Counter(patch.get_facecolor() for patch in circles) == {to_rgba("black"): 6, to_rgba("red"): 2}
    # one tie marker: B and C are tied in the agnostic ranking, the focused ranking has no ties
    assert sum(isinstance(c, PatchCollection) for c in ax.collections) == 1


def test_create_barcode_plot_barcode():
    agnostic, focused = _barcode_input()
    fig, ax = create_barcode_plot(agnostic, focused, max_ligands=4)
    # all ligands of the agnostic ranking in rank order: A, B black, C red (only agnostic), D black, E red;
    # consecutive ligands of the same kind are one segment, with a height proportional to their number
    segments = [
        patch
        for patch in ax.patches
        if isinstance(patch, Rectangle) and patch.get_facecolor()[3] == 1 and patch.get_x() == 0.1
    ]
    assert [patch.get_facecolor() for patch in segments] == [
        to_rgba("black"),
        to_rgba("red"),
        to_rgba("black"),
        to_rgba("red"),
    ]
    heights = np.array([patch.get_height() for patch in segments])
    np.testing.assert_allclose(heights / heights.sum(), np.array([2, 1, 1, 1]) / 5)
    # the segments follow each other without gaps
    ys = np.array([patch.get_y() for patch in segments])
    np.testing.assert_allclose(ys[1:], ys[:-1] + heights[:-1])


def test_create_barcode_plot_items_and_metric():
    # iterables of (ligand, metrics) tuples and another metric
    agnostic = [("A", {"auroc": 0.9}), ("B", {"auroc": 0.8})]
    focused = [("B", {"auroc": 0.95}), ("A", {"auroc": 0.7})]
    fig, ax = create_barcode_plot(agnostic, focused, max_ligands=2, target_evaluation_metric="auroc")
    focused_labels = [text for text in ax.texts if text.get_position()[0] == pytest.approx(0.91)]
    # B is first in the focused ranking: drawn higher (smaller y, the y-axis is inverted) than A
    y = {text.get_text(): text.get_position()[1] for text in focused_labels}
    assert y["B"] < y["A"]
    assert ax.yaxis_inverted()


def test_create_barcode_plot_ligand_only_focused():
    # X and Y are only in the focused ranking
    agnostic, focused = _barcode_input()
    focused |= {"Y": {"aupr_corrected": 0.9}, "X": {"aupr_corrected": 0.1}}
    with pytest.raises(ValueError, match=r"aren't in ligand_activities_agnostic: \['X', 'Y'\]"):
        create_barcode_plot(agnostic, focused)


# gradient_image


@pytest.mark.parametrize("cmap_range", [(0, 1), (0.2, 0.7)])
def test_gradient_image_range_and_direction(cmap_range):
    fig, ax = plt.subplots()
    # direction 0: vertical gradient (the values change between the rows only)
    im = gradient_image(ax, extent=(0, 1, 0, 1), direction=0, cmap_range=cmap_range)
    arr = np.asarray(im.get_array())
    np.testing.assert_allclose(arr[0, 0], arr[0, 1], atol=1e-12)
    np.testing.assert_allclose(arr[1, 0], arr[1, 1], atol=1e-12)
    # the gradient spans the fraction cmap_range of the color map
    np.testing.assert_allclose((arr.min(), arr.max()), cmap_range)
    # direction 1: horizontal gradient (the values change between the columns only)
    im = gradient_image(ax, extent=(0, 1, 0, 1), direction=1, cmap_range=cmap_range)
    arr = np.asarray(im.get_array())
    np.testing.assert_allclose(arr[0, 0], arr[1, 0], atol=1e-12)
    np.testing.assert_allclose(arr[0, 1], arr[1, 1], atol=1e-12)
    np.testing.assert_allclose((arr.min(), arr.max()), cmap_range)
    assert im.get_extent() == [0, 1, 0, 1]


# visualize_ligand_signaling_graph


def test_visualize_ligand_signaling_graph():
    tf_signaling = pd.DataFrame({"from": ["L", "R"], "to": ["R", "TF"], "weight": [1.0, 2.0]})
    tf_regulatory = pd.DataFrame({"from": ["TF"], "to": ["T"], "weight": [0.5]})
    plt.figure()
    assert visualize_ligand_signaling_graph(tf_signaling, tf_regulatory, ["L"], ["T"]) is None
    ax = plt.gca()
    # a label per node
    assert sorted(_texts(ax)) == ["L", "R", "T", "TF"]
    # node colors: the ligand in the ligand-signaling color, the target in the gene regulatory color, others neutral
    nodes = [c for c in ax.collections if isinstance(c, PathCollection)][0]
    node_colors = dict(zip(_texts(ax), map(tuple, nodes.get_facecolors()), strict=True))
    assert node_colors == {
        "L": to_rgba("red"),
        "R": to_rgba("gray"),
        "TF": to_rgba("gray"),
        "T": to_rgba("blue"),
    }
    # an arrow per link: the signaling links in red, the regulatory link in blue, the width is the weight
    arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    assert sorted((patch.get_edgecolor(), patch.get_linewidth()) for patch in arrows) == sorted(
        [(to_rgba("red"), 1.0), (to_rgba("red"), 2.0), (to_rgba("blue"), 0.5)]
    )
    assert _tick_labels(ax.get_legend().get_texts()) == ["ligand-signaling", "gene regulatory"]


def test_visualize_ligand_signaling_graph_colors():
    tf_signaling = pd.DataFrame({"from": ["L"], "to": ["T"], "weight": [1.0]})
    tf_regulatory = pd.DataFrame({"from": [], "to": [], "weight": []})
    plt.figure()
    visualize_ligand_signaling_graph(
        tf_signaling,
        tf_regulatory,
        {"L"},
        {"T"},
        sig_color="green",
        gr_color="orange",
        neutral_color="black",
        seed=None,
    )
    ax = plt.gca()
    nodes = [c for c in ax.collections if isinstance(c, PathCollection)][0]
    node_colors = dict(zip(_texts(ax), map(tuple, nodes.get_facecolors()), strict=True))
    assert node_colors == {"L": to_rgba("green"), "T": to_rgba("orange")}
    arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    assert [patch.get_edgecolor() for patch in arrows] == [to_rgba("green")]


def test_visualize_ligand_signaling_graph_duplicate_links():
    # TF -> T twice in each dataframe: the weights within a dataframe are summed, the link in both dataframes gets an
    # edge in each color
    tf_signaling = pd.DataFrame({"from": ["L", "TF", "TF"], "to": ["TF", "T", "T"], "weight": [1.0, 2.0, 5.0]})
    tf_regulatory = pd.DataFrame({"from": ["TF", "TF"], "to": ["T", "T"], "weight": [3.0, 4.0]})
    plt.figure()
    visualize_ligand_signaling_graph(tf_signaling, tf_regulatory, ["L"], ["T"])
    ax = plt.gca()
    assert sorted(_texts(ax)) == ["L", "T", "TF"]
    arrows = [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    assert sorted((patch.get_edgecolor(), patch.get_linewidth()) for patch in arrows) == sorted(
        [(to_rgba("red"), 1.0), (to_rgba("red"), 7.0), (to_rgba("blue"), 7.0)]
    )
    # the two edges between TF and T don't overlap: one of them is curved
    tf_t = [patch for patch in arrows if patch.get_linewidth() == 7.0]
    assert sorted(patch.get_connectionstyle().rad for patch in tf_t) == [0.0, 0.2]


# marker_plot


def test_marker_plot_colors_and_color_legend():
    x = [0.1, 0.5, 0.9]
    y = [0.2, 0.4, 0.6]
    a = [1.0, -4.0, 2.0]
    c = ["g1", "g2", "g1"]
    val2color = {"g1": 0.0, "g2": 0.5}
    fig, ax = marker_plot(x, y, a, ["p", "q", "r"], "X", "Y", "A", c=c, clabel="C", val2color=val2color)
    cmap = colormaps["gist_rainbow"]
    ellipses = [patch for patch in ax.patches if isinstance(patch, Ellipse)]
    markers = [patch for patch in ellipses if patch.get_center() in set(zip(x, y, strict=True))]
    assert len(markers) == 3
    # each marker in the color of its value in c (via val2color)
    for patch, value in zip(markers, c, strict=True):
        assert patch.get_facecolor() == cmap(val2color[value])
    # the marker area is proportional to |a|: the largest |a| gets max_marker_size of the axis range
    xmin, xmax = ax.get_xlim()
    widths = np.abs([patch.get_width() for patch in markers])
    np.testing.assert_allclose(widths, 3e-2 * (xmax - xmin) * np.sqrt(np.abs(a) / 4.0))
    # the color legend: one marker and label per unique value of c, in order of appearance
    texts = _texts(ax)
    assert texts[:3] == ["p", "q", "r"]
    assert texts[-3:] == ["g1", "g2", "C"]
    legend_colors = [patch.get_facecolor() for patch in ellipses if patch.get_facecolor() != to_rgba("black")][3:]
    assert legend_colors == [cmap(0.0), cmap(0.5)]
    # the size legend: the values 0.2, 0.4, ..., 1.0 times the largest |a|
    assert texts[3:9] == ["0.80", "1.60", "2.40", "3.20", "4.00", "A"]
    assert ax.get_xlabel() == "X"
    assert ax.get_ylabel() == "Y"


def test_marker_plot_numeric_c_and_callable():
    x = np.array([0.1, 0.5, 0.9])
    y = np.array([0.2, 0.4, 0.6])
    a = np.array([1.0, 1.0, 1.0])
    c = np.array([0.25, 0.75, 0.25])
    fig, ax = marker_plot(x, y, a, ["p", "q", "r"], "X", "Y", "A", c=c, clabel="C", val2color=lambda v: (v, 0, 0, 1))
    markers = [patch for patch in ax.patches if isinstance(patch, Ellipse)][:3]
    # a callable val2color is called on the values of c
    assert [patch.get_facecolor() for patch in markers] == [(0.25, 0, 0, 1), (0.75, 0, 0, 1), (0.25, 0, 0, 1)]
    # after the 3 markers and the 5 markers of the size legend: one color legend entry per unique value of c
    legend = [patch for patch in ax.patches if isinstance(patch, Ellipse)][8:]
    assert [patch.get_facecolor() for patch in legend] == [(0.25, 0, 0, 1), (0.75, 0, 0, 1)]
    assert _texts(ax)[-1] == "C"


@pytest.mark.parametrize(
    "to_c", [list, lambda v: np.array(v, dtype=np.float64), lambda v: np.array(v, dtype=np.float32)]
)
def test_marker_plot_float_c_legend_labels(to_c):
    # the color legend labels of float values have 2 decimals, for a list and for a numpy array
    c = to_c([0.123456789, 0.987654321])
    fig, ax = marker_plot(
        [0.1, 0.9], [0.1, 0.9], [1.0, 2.0], ["p", "q"], "X", "Y", "A", c=c, clabel="C", val2color=lambda v: "black"
    )
    assert _texts(ax)[-3:] == ["0.12", "0.99", "C"]


def test_marker_plot_large_markers_color_legend():
    # a marker size so large that no row of the color legend fits: still one row with all values
    fig, ax = marker_plot(
        [0.1, 0.9], [0.1, 0.9], [1.0, 2.0], ["p", "q"], "X", "Y", "A", c=["u", "v"], clabel="C", max_marker_size=1.0
    )
    assert _texts(ax)[-3:] == ["u", "v", "C"]


# create_mushroom_plot


def test_create_mushroom_plot_fewer_rows_than_max_rows():
    df = pd.DataFrame(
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
    fig, ax = create_mushroom_plot(df, top_n=1, max_rows=10)
    # max_rows larger than the number of interactions: one row per interaction
    assert _tick_labels(ax.get_yticklabels()) == ["L1 - R1", "L2 - R2"]
    # the senders sorted
    assert _tick_labels(ax.get_xticklabels()) == ["S1", "S2"]
    # top_n = 1: the first interaction is shown in color with its rank, the second in the left-out color
    wedges = [patch for patch in ax.patches if isinstance(patch, Wedge) and patch.center[0] <= 2]
    assert len(wedges) == 4
    shown = [patch for patch in wedges if patch.center == (2, 1)]
    assert [patch.get_facecolor() for patch in shown] == [colormaps["Blues"](0.2), colormaps["Reds"](0.4)]
    left_out = [patch for patch in wedges if patch.center == (1, 2)]
    assert [patch.get_facecolor() for patch in left_out] == [to_rgba("0.9"), to_rgba("0.9")]
    assert "1" in _texts(ax)
    assert "2" not in [text.get_text() for text in ax.texts if text.get_position() == (1, 2)]


def _mushroom_df(senders, receivers, ligands, receptors):
    n = len(senders)
    return pd.DataFrame(
        {
            "sender": senders,
            "receiver": receivers,
            "ligand": ligands,
            "receptor": receptors,
            "prioritization_rank": np.arange(1.0, n + 1),
            "scaled_avg_exprs_ligand": [0.5] * n,
            "scaled_avg_exprs_receptor": [0.5] * n,
            "scaled_pval_adapted_ligand": [0.5] * n,
            "scaled_pval_adapted_receptor": [0.5] * n,
        }
    )


def test_create_mushroom_plot_several_receivers():
    # a glyph per sender and ligand-receptor pair: the rows of several receivers can't be shown
    df = _mushroom_df(["S1", "S1", "S1"], ["RA", "RB", "RA"], ["L1", "L1", "L2"], ["R1", "R1", "R2"])
    with pytest.raises(ValueError, match=r"df has 2 receivers \(RA, RB\).*df\[df\['receiver'\] == 'RA'\]"):
        create_mushroom_plot(df)
    # also when the receivers have no pair in common
    with pytest.raises(ValueError, match="df has 2 receivers"):
        create_mushroom_plot(df.iloc[1:])
    # the rows of one receiver
    _, ax = create_mushroom_plot(df[df["receiver"] == "RA"])
    assert _tick_labels(ax.get_yticklabels()) == ["L1 - R1", "L2 - R2"]


def test_create_mushroom_plot_repeated_pair():
    # without a receiver column: a sender and ligand-receptor pair that occurs twice
    df = _mushroom_df(["S1", "S2", "S1"], ["RA"] * 3, ["L1", "L1", "L1"], ["R1", "R1", "R1"]).drop(columns="receiver")
    with pytest.raises(
        ValueError, match=r"one row per sender and ligand-receptor pair, these have more: S1 \(L1 - R1\)$"
    ):
        create_mushroom_plot(df)


# assign_ligands_to_celltype


def _assign_ann(include_ctrl):
    # mean counts per cell type (2 equal cells each):
    #   L1: A 10, B 0, C 0 -> only A above mean + sd -> A
    #   L2: A 5,  B 5, C 0 -> no cell type above mean + sd -> General
    #   L3: A 0,  B 0, C 4 -> only C above mean + sd -> C
    counts = [[10, 5, 0]] * 2 + [[0, 5, 0]] * 2 + [[0, 0, 4]] * 2
    celltypes = ["A"] * 2 + ["B"] * 2 + ["C"] * 2
    conditions = ["stim"] * 6
    if include_ctrl:
        # control cells in which B expresses L2 strongly: only ignored with condition_oi="stim"
        counts += [[0, 1000, 0]] * 2
        celltypes += ["B"] * 2
        conditions += ["ctrl"] * 2
    counts = np.array(counts, dtype=float)
    ann = AnnData(
        X=counts,
        obs=pd.DataFrame(
            {"celltype": celltypes, "condition": conditions}, index=[f"cell{i}" for i in range(len(celltypes))]
        ),
        var=pd.DataFrame(index=["L1", "L2", "L3"]),
    )
    # the "data" layer is log-normalized, the averages are computed on expm1 of it
    ann.layers["data"] = np.log1p(counts)
    return ann


def test_assign_ligands_to_celltype_condition():
    ann = _assign_ann(include_ctrl=True)
    out = assign_ligands_to_celltype(ann, ["L1", "L2", "L3"], condition_oi="stim", condition_col="condition")
    assert out["ligand_type"].tolist() == ["A", "C", "General"]
    assert out["ligand"].tolist() == ["L1", "L3", "L2"]
    # without the condition, B's control cells make L2 specific for B
    out = assign_ligands_to_celltype(ann, ["L1", "L2", "L3"])
    assert dict(zip(out["ligand"].tolist(), out["ligand_type"].tolist(), strict=True)) == {
        "L1": "A",
        "L2": "B",
        "L3": "C",
    }


def test_assign_ligands_to_celltype_single_celltype():
    # with a single cell type the standard deviation is undefined: all ligands are general, in the order of ligands
    ann = _assign_ann(include_ctrl=False)
    ann = ann[ann.obs["celltype"] == "A"].copy()
    out = assign_ligands_to_celltype(ann, ["L3", "L1", "L2"])
    assert out["ligand_type"].tolist() == ["General"] * 3
    assert out["ligand"].tolist() == ["L3", "L1", "L2"]


def _assignment(out):
    return dict(zip(out["ligand"].tolist(), out["ligand_type"].tolist(), strict=True))


def test_assign_ligands_to_celltype_denormalize():
    # mean expression of L1 per cell type 0, 10, 10, 30: only D is above mean + sd of the expression, none of the cell
    # types is above mean + sd of its log
    counts = np.array([[0.0], [10.0], [10.0], [30.0]])
    log = np.log1p(counts)
    ann = AnnData(
        X=log.copy(),
        obs=pd.DataFrame({"celltype": ["A", "B", "C", "D"]}, index=["c0", "c1", "c2", "c3"]),
        var=pd.DataFrame(index=["L1"]),
        layers={"data": log.copy(), "logcounts": log.copy(), "counts": counts},
    )
    # "auto", as NicheNetR: expm1 for the layer "data", the values as they are for another layer
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"])) == {"L1": "D"}
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"], layer="logcounts")) == {"L1": "General"}
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"], layer="counts")) == {"L1": "D"}
    # the log of another layer is undone with the given function
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"], layer="logcounts", denormalize=np.expm1)) == {"L1": "D"}
    ann.layers["log2"] = np.log2(1 + counts)
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"], layer="log2", denormalize=lambda x: 2**x - 1)) == {
        "L1": "D"
    }
    # None: the layer "data" as it is
    assert _assignment(assign_ligands_to_celltype(ann, ["L1"], denormalize=None)) == {"L1": "General"}
    with pytest.raises(ValueError, match='denormalize should be a Callable, "auto" or None'):
        assign_ligands_to_celltype(ann, ["L1"], denormalize="expm1")
    with pytest.raises(TypeError, match="denormalize should return a nichenet_matrix"):
        assign_ligands_to_celltype(ann, ["L1"], denormalize=lambda x: "not a matrix")


def test_assign_ligands_to_celltype_duplicate_ligand():
    # a ligand listed twice is assigned once, as if it was listed once
    ann = _assign_ann(include_ctrl=False)
    expected = assign_ligands_to_celltype(ann, ["L1", "L2", "L3"])
    out = assign_ligands_to_celltype(ann, ["L1", "L2", "L1", "L3", "L2"])
    pd.testing.assert_frame_equal(out, expected)
    assert _assignment(out) == {"L1": "A", "L2": "General", "L3": "C"}


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"condition_oi": "stim"}, id="condition_oi"),
        pytest.param({"condition_col": "condition"}, id="condition_col"),
    ],
)
def test_assign_ligands_to_celltype_one_condition_argument(kwargs):
    # condition_oi and condition_col only make sense together: giving only one of them raises a ValueError
    with pytest.raises(ValueError, match="condition_oi and condition_col should be given together"):
        assign_ligands_to_celltype(_assign_ann(include_ctrl=True), ["L1", "L2", "L3"], **kwargs)


def test_assign_ligands_to_celltype_cells_without_celltype():
    # cells without a cell type are left out, with a warning: the same result as without those cells
    ann = _assign_ann(include_ctrl=True)
    expected = assign_ligands_to_celltype(ann[ann.obs["condition"] == "stim"].copy(), ["L1", "L2", "L3"])
    ann.obs["celltype"] = ann.obs["celltype"].where(ann.obs["condition"] == "stim")
    with pytest.warns(UserWarning, match="2 cells without a value in the column 'celltype' are left out"):
        result = assign_ligands_to_celltype(ann, ["L1", "L2", "L3"])
    pd.testing.assert_frame_equal(result, expected)


def test_assign_ligands_to_celltype_no_celltypes():
    ann = _assign_ann(include_ctrl=False)
    ann.obs["celltype"] = np.nan
    with pytest.raises(ValueError, match="no cell has a cell type in the column 'celltype'"):
        assign_ligands_to_celltype(ann, ["L1", "L2", "L3"])


def test_assign_ligands_to_celltype_missing_column():
    with pytest.raises(ValueError, match="There is no column 'cell_type' in the AnnData object"):
        assign_ligands_to_celltype(_assign_ann(include_ctrl=False), ["L1", "L2", "L3"], celltype_col="cell_type")


def test_create_mushroom_plot_more_rows_than_max_rows():
    df = pd.DataFrame(
        {
            "ligand": ["L1", "L2", "L3"],
            "receptor": ["R1", "R2", "R3"],
            "sender": ["S", "S", "S"],
            "prioritization_rank": [1.0, 2.0, 3.0],
            "scaled_avg_exprs_ligand": [1.0, 1.0, 1.0],
            "scaled_avg_exprs_receptor": [1.0, 1.0, 1.0],
            "scaled_pval_adapted_ligand": [0.5, 0.5, 0.5],
            "scaled_pval_adapted_receptor": [0.5, 0.5, 0.5],
        }
    )
    fig, ax = create_mushroom_plot(df, top_n=3, max_rows=2)
    # only the first max_rows interactions get a row, and only they are drawn (2 half circles each)
    assert _tick_labels(ax.get_yticklabels()) == ["L1 - R1", "L2 - R2"]
    wedges = [patch for patch in ax.patches if isinstance(patch, Wedge) and patch.center[0] == 1]
    assert sorted(patch.center for patch in wedges) == [(1, 1), (1, 1), (1, 2), (1, 2)]
    assert "3" not in _texts(ax)
