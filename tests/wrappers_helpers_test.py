# type: ignore

"""
Tests with small hand-made inputs of helper functions whose result follows directly from their definition:
infer_supporting_datasources, get_top_predicted_genes, and the heatmap data of prepare_ligand_target_visualization,
prepare_ligand_receptor_visualization and reorder_labels (values, cutoff and filtering; the order of the rows and columns
comes from hierarchical clustering, only its known properties are tested).
"""

import numpy as np
import pandas as pd
import pytest

from nichenetpy.network import WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.visualization import (
    prepare_ligand_receptor_visualization,
    prepare_ligand_target_visualization,
    reorder_labels,
)
from nichenetpy.wrappers import (
    get_top_predicted_genes,
    infer_supporting_datasources,
    normalize_single_cell_ligand_activities,
)


def _cells(mat, row_labels, col_labels):
    # the matrix as {(row label, column label): value}, independent of the order of the rows and columns
    return {(r, c): float(mat[i, j]) for i, r in enumerate(row_labels) for j, c in enumerate(col_labels)}


def _sorted(df):
    return df.sort_values(list(df.columns)).reset_index(drop=True)


def test_infer_supporting_datasources():
    tf_signaling = pd.DataFrame({"from": ["L1", "R1"], "to": ["R1", "S1"], "weight": [0.5, 0.3]})
    tf_regulatory = pd.DataFrame({"from": ["S1"], "to": ["T1"], "weight": [0.2]})
    lr_network = pd.DataFrame(
        {"from": ["L1", "L2"], "to": ["R1", "R2"], "source": ["lr_a", "lr_b"], "database": ["db_a", "db_b"]}
    )
    # one interaction supported by two sources, and one that is not in the signaling subnetwork
    sig_network = pd.DataFrame(
        {
            "from": ["R1", "R1", "S1"],
            "to": ["S1", "S1", "S2"],
            "source": ["sig_a", "sig_b", "sig_c"],
            "database": ["db_c", "db_d", "db_e"],
        }
    )
    gr_network = pd.DataFrame(
        {"from": ["S1", "S1"], "to": ["T1", "T2"], "source": ["gr_a", "gr_b"], "database": ["db_f", "db_g"]}
    )
    result = infer_supporting_datasources(tf_signaling, tf_regulatory, lr_network, sig_network, gr_network)
    # every link of the subnetwork with every source that supports it, and the layer of the link
    expected = pd.DataFrame(
        {
            "from": ["S1", "L1", "R1", "R1"],
            "to": ["T1", "R1", "S1", "S1"],
            "source": ["gr_a", "lr_a", "sig_a", "sig_b"],
            "database": ["db_f", "db_a", "db_c", "db_d"],
            "layer": ["regulatory", "ligand_signaling", "ligand_signaling", "ligand_signaling"],
        }
    )
    pd.testing.assert_frame_equal(_sorted(result[list(expected.columns)]), _sorted(expected))
    assert sorted(result.columns) == sorted(expected.columns)


def test_infer_supporting_datasources_no_support():
    # links that are in none of the networks have no data sources
    tf_signaling = pd.DataFrame({"from": ["X"], "to": ["Y"], "weight": [1.0]})
    tf_regulatory = pd.DataFrame({"from": ["Y"], "to": ["Z"], "weight": [1.0]})
    network = pd.DataFrame({"from": ["A"], "to": ["B"], "source": ["s"], "database": ["d"]})
    result = infer_supporting_datasources(tf_signaling, tf_regulatory, network, network, network)
    assert len(result) == 0


def test_infer_supporting_datasources_wrong_types():
    df = pd.DataFrame({"from": ["A"], "to": ["B"], "weight": [1.0]})
    for i in range(5):
        args = [df] * 5
        args[i] = df.to_dict()
        with pytest.raises(TypeError):
            infer_supporting_datasources(*args)


@pytest.mark.parametrize("quantile_cutoff", [0.6, 0.95, 0.0])
def test_get_top_predicted_genes(quantile_cutoff):
    df = pd.DataFrame(
        {"gene": ["a", "b", "c", "d", "e"], "response": [1, 0, 1, 0, 1], "prediction": [5.0, 1.0, 3.0, 2.0, 4.0]}
    )
    # the quantile with linear interpolation (R's default, type 7): 1 + quantile_cutoff * (5 - 1) on the sorted
    # predictions 1, 2, 3, 4, 5
    threshold = 1 + quantile_cutoff * 4
    result = get_top_predicted_genes(df, quantile_cutoff)
    expected = pd.DataFrame(
        {
            "gene": ["a", "b", "c", "d", "e"],
            "true_target": [1, 0, 1, 0, 1],
            "predicted_top_target": [p >= threshold for p in (5.0, 1.0, 3.0, 2.0, 4.0)],
        }
    )
    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)


def test_get_top_predicted_genes_input_unchanged():
    df = pd.DataFrame({"gene": ["a", "b"], "response": [1, 0], "prediction": [0.9, 0.1]})
    copy = df.copy()
    get_top_predicted_genes(df)
    pd.testing.assert_frame_equal(df, copy)


@pytest.mark.parametrize("args", [({"gene": ["a"]}, 0.95), (pd.DataFrame(), "0.95")])
def test_get_top_predicted_genes_wrong_types(args):
    with pytest.raises(TypeError):
        get_top_predicted_genes(*args)


def _predictor():
    # rows are target genes, columns are ligands; G4 and L3 are not in the links below
    genes = ["G1", "G2", "G3", "G4"]
    ligands = ["L1", "L2", "L3"]
    mat = np.asfortranarray(
        [
            [0.5, 0.15, 0.9],
            [0.4, 0.3, 0.9],
            [0.1, 0.2, 0.9],
            [0.9, 0.9, 0.9],
        ]
    )
    return LigandActivityPredictor(mat, genes, ligands)


LINKS = [("L1", "G1", 0.5), ("L1", "G2", 0.4), ("L2", "G2", 0.3), ("L2", "G3", 0.2), ("L1", "G3", 0.1)]


def test_prepare_ligand_target_visualization_cutoff():
    # cutoff 0.25: the 25% quantile of the link weights 0.1 ... 0.5 is 0.2; the scores of the ligand-target matrix
    # under 0.2 become 0 (G3-L1 0.1 and G1-L2 0.15), only the ligands and targets of the links are kept
    mat, targets, ligands = prepare_ligand_target_visualization(_predictor(), LINKS, cutoff=0.25)
    assert sorted(targets) == ["G1", "G2", "G3"]
    assert sorted(ligands) == ["L1", "L2"]
    assert _cells(mat, targets, ligands) == pytest.approx(
        {
            ("G1", "L1"): 0.5,
            ("G2", "L1"): 0.4,
            ("G3", "L1"): 0.0,
            ("G1", "L2"): 0.0,
            ("G2", "L2"): 0.3,
            ("G3", "L2"): 0.2,
        }
    )


def test_prepare_ligand_target_visualization_drops_zero_rows():
    # cutoff 0.5: the median of the link weights is 0.3, G3 has no score of at least 0.3 left and is removed
    mat, targets, ligands = prepare_ligand_target_visualization(_predictor(), LINKS, cutoff=0.5)
    assert sorted(targets) == ["G1", "G2"]
    assert sorted(ligands) == ["L1", "L2"]
    assert _cells(mat, targets, ligands) == pytest.approx(
        {("G1", "L1"): 0.5, ("G2", "L1"): 0.4, ("G1", "L2"): 0.0, ("G2", "L2"): 0.3}
    )


def test_prepare_ligand_target_visualization_drops_zero_columns():
    # cutoff 0.75: the 75% quantile of the link weights is 0.4, L2 has no score of at least 0.4 left and is removed
    mat, targets, ligands = prepare_ligand_target_visualization(_predictor(), LINKS, cutoff=0.75)
    assert ligands == ["L1"]
    assert sorted(targets) == ["G1", "G2"]
    assert _cells(mat, targets, ligands) == pytest.approx({("G1", "L1"): 0.5, ("G2", "L1"): 0.4})


def test_prepare_ligand_target_visualization_generator():
    mat, targets, ligands = prepare_ligand_target_visualization(_predictor(), (link for link in LINKS), cutoff=0.25)
    assert sorted(targets) == ["G1", "G2", "G3"]


def test_prepare_ligand_receptor_visualization():
    links = WeightedNetwork([("L1", "R1", 0.5), ("L1", "R2", 0.2), ("L2", "R2", 0.7), ("L3", "R3", 0.1)])
    mat, ligands, receptors = prepare_ligand_receptor_visualization(links)
    assert sorted(ligands) == ["L1", "L2", "L3"]
    assert sorted(receptors) == ["R1", "R2", "R3"]
    expected = {(ligand, receptor): 0.0 for ligand in ligands for receptor in receptors}
    expected.update({("L1", "R1"): 0.5, ("L1", "R2"): 0.2, ("L2", "R2"): 0.7, ("L3", "R3"): 0.1})
    assert _cells(mat, ligands, receptors) == pytest.approx(expected)


@pytest.mark.parametrize("kwargs", [{}, {"clustering": "correlation"}], ids=["default", "correlation"])
def test_prepare_ligand_receptor_visualization_correlation_order(kwargs):
    # clustering="correlation" (the default) orders as reorder_labels on the matrix with sorted ligands (rows) and
    # receptors (columns)
    links = [("L3", "R2", 0.4), ("L1", "R1", 0.9), ("L1", "R2", 0.1), ("L2", "R3", 0.5), ("L4", "R3", 0.2)]
    links += [("L2", "R1", 0.3), ("L4", "R2", 0.6), ("L3", "R1", 0.7)]
    ligands = ["L1", "L2", "L3", "L4"]
    receptors = ["R1", "R2", "R3"]
    mat = np.zeros((len(ligands), len(receptors)))
    for ligand, receptor, weight in links:
        mat[ligands.index(ligand), receptors.index(receptor)] = weight
    expected_mat, expected_ligands, expected_receptors = reorder_labels(mat, ligands, receptors)
    result_mat, result_ligands, result_receptors = prepare_ligand_receptor_visualization(
        WeightedNetwork(links), **kwargs
    )
    assert result_ligands == expected_ligands
    assert result_receptors == expected_receptors
    np.testing.assert_array_equal(result_mat, expected_mat)
    # the clustering reorders (the test isn't trivially the sorted order)
    assert (result_ligands, result_receptors) != (ligands, receptors)


def test_prepare_ligand_receptor_visualization_wrong_type():
    with pytest.raises(TypeError):
        prepare_ligand_receptor_visualization([("L1", "R1", 0.5)])
    with pytest.raises(TypeError, match="^clustering should have type str"):
        prepare_ligand_receptor_visualization(WeightedNetwork([("L1", "R1", 0.5)]), clustering=1)


def test_prepare_ligand_receptor_visualization_unknown_clustering():
    with pytest.raises(ValueError, match="^clustering should be 'correlation' or 'binary', was 'jaccard'"):
        prepare_ligand_receptor_visualization(WeightedNetwork([("L1", "R1", 0.5)]), clustering="jaccard")


# L1 and L3 have links to R1 and R2, L2 and L4 to R3 (with different weights): with the binary distance (whether
# there is a link) L1 and L3, L2 and L4, and R1 and R2 have distance 0, so each pair is a cluster: adjacent
BINARY_LINKS = [
    ("L1", "R1", 0.9),
    ("L1", "R2", 0.1),
    ("L2", "R3", 0.5),
    ("L3", "R1", 0.1),
    ("L3", "R2", 0.9),
    ("L4", "R3", 0.2),
]


def _adjacent(labels, a, b):
    return abs(labels.index(a) - labels.index(b)) == 1


def test_prepare_ligand_receptor_visualization_binary():
    mat, ligands, receptors = prepare_ligand_receptor_visualization(WeightedNetwork(BINARY_LINKS), clustering="binary")
    assert sorted(ligands) == ["L1", "L2", "L3", "L4"]
    assert sorted(receptors) == ["R1", "R2", "R3"]
    assert _adjacent(ligands, "L1", "L3") and _adjacent(ligands, "L2", "L4")
    assert _adjacent(receptors, "R1", "R2")
    # every value keeps its labels
    expected = {(ligand, receptor): 0.0 for ligand in ligands for receptor in receptors}
    expected.update({(ligand, receptor): weight for ligand, receptor, weight in BINARY_LINKS})
    assert _cells(mat, ligands, receptors) == pytest.approx(expected)


@pytest.mark.parametrize("links", [[("L1", "R1", 0.5), ("L2", "R1", 0.2)], [("L1", "R2", 0.5), ("L1", "R1", 0.2)]])
@pytest.mark.parametrize("clustering", ["correlation", "binary"])
def test_prepare_ligand_receptor_visualization_single_ligand_or_receptor(links, clustering):
    # with a single ligand or receptor nothing is clustered: the labels are sorted
    mat, ligands, receptors = prepare_ligand_receptor_visualization(WeightedNetwork(links), clustering=clustering)
    assert ligands == sorted(ligands)
    assert receptors == sorted(receptors)
    assert _cells(mat, ligands, receptors) == pytest.approx({(lig, rec): w for lig, rec, w in links})


# order_hclust: the links and ranking of data/ligand_receptor_order_nichenetr/generate_reference.R (no ties in the
# clustering of either axis); L7 is ranked but has no links
ORDER_LINKS = [
    ("L1", "R1", 0.33), ("L1", "R4", 0.66), ("L1", "R7", 0.43),
    ("L2", "R2", 0.39), ("L2", "R3", 0.65), ("L2", "R4", 0.33), ("L2", "R8", 0.53),
    ("L3", "R1", 0.62), ("L3", "R3", 0.30), ("L3", "R4", 0.20),
    ("L4", "R1", 0.97), ("L4", "R2", 0.59), ("L4", "R3", 0.97), ("L4", "R4", 0.73), ("L4", "R6", 0.52),
    ("L5", "R1", 0.31), ("L5", "R5", 0.95), ("L5", "R8", 0.35),
    ("L6", "R1", 0.15), ("L6", "R3", 0.67), ("L6", "R4", 1.00), ("L6", "R6", 0.46), ("L6", "R7", 0.91), ("L6", "R8", 0.11),
]  # fmt: skip
ORDER_RANKING = ["L4", "L7", "L1", "L6", "L3", "L5", "L2"]


@pytest.mark.parametrize("order_hclust", ["both", "ligands", "receptors", "none"])
def test_prepare_ligand_receptor_visualization_order_hclust_same_as_nichenetr(order_hclust):
    # with the binary distance, the order of the ligands and receptors is nichenetr's for each order_hclust
    reference = pd.read_csv("./tests/data/ligand_receptor_order_nichenetr/orders.csv")
    reference = reference[reference["order_hclust"] == order_hclust].sort_values("position")
    mat, ligands, receptors = prepare_ligand_receptor_visualization(
        WeightedNetwork(ORDER_LINKS), clustering="binary", order_hclust=order_hclust, ligand_ranking=ORDER_RANKING
    )
    assert ligands == reference.loc[reference["axis"] == "ligands", "label"].tolist()
    assert receptors == reference.loc[reference["axis"] == "receptors", "label"].tolist()
    assert _cells(mat, ligands, receptors) == pytest.approx(
        {(ligand, receptor): 0.0 for ligand in ligands for receptor in receptors}
        | {(ligand, receptor): weight for ligand, receptor, weight in ORDER_LINKS}
    )


@pytest.mark.parametrize("order_hclust", ["both", "ligands", "receptors", "none"])
def test_prepare_ligand_receptor_visualization_order_hclust_correlation(order_hclust):
    # with clustering="correlation" a clustered axis is ordered as that axis of reorder_labels; an unclustered axis
    # is sorted (receptors) or the reverse of the ranking without the ligands without links (ligands)
    ligands = sorted({ligand for ligand, _, _ in ORDER_LINKS})
    receptors = sorted({receptor for _, receptor, _ in ORDER_LINKS})
    mat = np.zeros((len(ligands), len(receptors)))
    for ligand, receptor, weight in ORDER_LINKS:
        mat[ligands.index(ligand), receptors.index(receptor)] = weight
    _, clustered_ligands, clustered_receptors = reorder_labels(mat, ligands, receptors)
    ranked_ligands = [ligand for ligand in reversed(ORDER_RANKING) if ligand in ligands]
    _, result_ligands, result_receptors = prepare_ligand_receptor_visualization(
        WeightedNetwork(ORDER_LINKS), order_hclust=order_hclust, ligand_ranking=ORDER_RANKING
    )
    assert result_ligands == (clustered_ligands if order_hclust in ("both", "ligands") else ranked_ligands)
    assert result_receptors == (clustered_receptors if order_hclust in ("both", "receptors") else receptors)
    # the test can fail: the clustered orders aren't the sorted or ranked ones
    assert clustered_ligands not in (ligands, ranked_ligands)
    assert clustered_receptors != receptors


@pytest.mark.parametrize("order_hclust", ["none", "receptors"])
def test_prepare_ligand_receptor_visualization_unclustered_ligands_without_ranking(order_hclust):
    # without ligand_ranking, ligands that aren't clustered are sorted
    _, ligands, _ = prepare_ligand_receptor_visualization(WeightedNetwork(ORDER_LINKS), order_hclust=order_hclust)
    assert ligands == sorted({ligand for ligand, _, _ in ORDER_LINKS})


def test_prepare_ligand_receptor_visualization_ranking_with_duplicates_and_numpy():
    # a ligand that occurs more than once is ranked at its best position; any Iterable of genes, e.g. a numpy array
    ranking = np.array(["L4", "L1", "L4", "L6", "L3", "L5", "L2", "L1"])
    _, ligands, _ = prepare_ligand_receptor_visualization(
        WeightedNetwork(ORDER_LINKS), order_hclust="none", ligand_ranking=ranking
    )
    assert ligands == ["L2", "L5", "L3", "L6", "L1", "L4"]
    # Python str labels (not numpy str)
    assert all(type(ligand) is str for ligand in ligands)


def test_prepare_ligand_receptor_visualization_ranking_unused_when_clustered():
    # the ranking is only used for ligands that aren't clustered: with order_hclust="both" it doesn't matter (and it
    # needn't contain every ligand)
    expected = prepare_ligand_receptor_visualization(WeightedNetwork(ORDER_LINKS))
    result = prepare_ligand_receptor_visualization(WeightedNetwork(ORDER_LINKS), ligand_ranking=["L1"])
    assert result[1:] == expected[1:]
    np.testing.assert_array_equal(result[0], expected[0])


def test_prepare_ligand_receptor_visualization_ranking_missing_ligand():
    # a ligand of the links that isn't ranked would have no place (nichenetr leaves it out of the heatmap)
    with pytest.raises(
        ValueError, match=r"^ligand_ranking should contain every ligand of ligand_receptor_links, missed \['L3', 'L5'\]"
    ):
        prepare_ligand_receptor_visualization(
            WeightedNetwork(ORDER_LINKS), order_hclust="none", ligand_ranking=["L4", "L1", "L6", "L2"]
        )


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"order_hclust": 1}, TypeError, r"^order_hclust should have type str"),
        (
            {"order_hclust": "rows"},
            ValueError,
            r"^order_hclust should be 'both', 'ligands', 'receptors' or 'none', was 'rows'",
        ),
        ({"ligand_ranking": "L1"}, TypeError, r"^ligand_ranking should"),
        ({"ligand_ranking": 5}, TypeError, r"^ligand_ranking should"),
    ],
    ids=["order_hclust-type", "order_hclust-value", "ligand_ranking-str", "ligand_ranking-int"],
)
def test_prepare_ligand_receptor_visualization_order_arguments(kwargs, error, match):
    with pytest.raises(error, match=match):
        prepare_ligand_receptor_visualization(WeightedNetwork([("L1", "R1", 0.5)]), **kwargs)


def test_reorder_labels_is_permutation():
    # the rows and columns are reordered together with their labels: every value keeps its labels
    rng = np.random.default_rng(0)
    mat = rng.random((6, 5))
    rows = [f"r{i}" for i in range(6)]
    cols = [f"c{j}" for j in range(5)]
    new_mat, new_rows, new_cols = reorder_labels(mat, rows, cols)
    assert sorted(new_rows) == rows
    assert sorted(new_cols) == cols
    assert _cells(new_mat, new_rows, new_cols) == _cells(mat, rows, cols)


def test_reorder_labels_clusters_contiguous():
    # two clearly separated groups of rows (and of columns): in the order of the leaves of a hierarchical clustering
    # the members of a cluster are next to each other
    rng = np.random.default_rng(1)
    pattern = np.array([[1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1, 1]], dtype=float)
    row_group = [0, 1, 0, 1, 0, 1, 1, 0]
    col_pattern = pattern[row_group] + rng.normal(0, 0.05, (8, 7))
    # shuffle the columns so that the two column groups are not contiguous in the input
    col_order = [0, 3, 1, 4, 2, 5, 6]
    mat = col_pattern[:, col_order]
    rows = [f"r{i}_g{g}" for i, g in enumerate(row_group)]
    cols = [f"c{j}_g{0 if j < 3 else 1}" for j in col_order]
    new_mat, new_rows, new_cols = reorder_labels(mat, rows, cols)
    for labels in (new_rows, new_cols):
        groups = [label[-1] for label in labels]
        # one change of group: all members of each group are next to each other
        assert sum(a != b for a, b in zip(groups[:-1], groups[1:], strict=True)) == 1
    assert _cells(new_mat, new_rows, new_cols) == _cells(mat, rows, cols)


def test_reorder_labels_single_row_unchanged():
    mat = np.array([[0.3, 0.1, 0.2]])
    new_mat, new_rows, new_cols = reorder_labels(mat, ["r"], ("a", "b", "c"))
    np.testing.assert_array_equal(new_mat, mat)
    assert new_rows == ["r"]
    assert new_cols == ["a", "b", "c"]


def test_reorder_labels_numpy_and_index_labels():
    mat = np.random.default_rng(2).random((3, 4))
    new_mat, new_rows, new_cols = reorder_labels(mat, np.array(["a", "b", "c"]), pd.Index(["w", "x", "y", "z"]))
    assert isinstance(new_rows, list)
    assert isinstance(new_cols, list)
    assert _cells(new_mat, new_rows, new_cols) == _cells(mat, ["a", "b", "c"], ["w", "x", "y", "z"])


@pytest.mark.parametrize(
    ("mat", "rows", "cols", "error"),
    [
        (np.zeros((2, 2)), ["a"], ["x", "y"], ValueError),
        (np.zeros((2, 2)), ["a", "b"], ["x"], ValueError),
        (np.zeros((2, 2)), "ab", ["x", "y"], TypeError),
        (np.zeros((2, 2)), ["a", "b"], {"x", "y"}, TypeError),
        ([[0, 0], [0, 0]], ["a", "b"], ["x", "y"], TypeError),
    ],
)
def test_reorder_labels_errors(mat, rows, cols, error):
    with pytest.raises(error):
        reorder_labels(mat, rows, cols)


def test_normalize_single_cell_ligand_activities_empty():
    # an empty table: no cells or no ligands
    activities = pd.DataFrame({"cell": [], "ligand": [], "aupr": []})
    with pytest.raises(ValueError, match="ligand_activities has no rows: there are no cells or no ligands"):
        normalize_single_cell_ligand_activities(activities)
