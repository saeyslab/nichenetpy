# type: ignore

"""
Options of the model construction that the full model construction test (which compares with nichenetr) doesn't use.
The expected values are computed by hand on tiny networks, from the definitions in the docstrings, or follow from the
equivalence of two ways to get the same result.
"""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal
from scipy.sparse import csc_array, csr_array

from nichenetpy.model_construction import (
    construct_ligand_target_matrix,
    construct_ligand_tf_matrix,
    construct_model_from_source_weights,
    construct_tf_target_matrix,
    construct_weighted_networks,
)


def _network(links):
    # a network data frame from (from, to, source) tuples
    return pd.DataFrame(links, columns=["from", "to", "source"])


def _weighted(links):
    # a weighted network data frame from (from, to, weight) tuples
    return pd.DataFrame(links, columns=["from", "to", "weight"])


def _sorted(df):
    # the links sorted by (from, to), so outputs can be compared independent of their row order
    return df.sort_values(["from", "to"]).reset_index(drop=True)


# sources of the networks for construct_weighted_networks:
# - lr_db1 and lr_db2 both contain L -> R, so its weight is the sum of both weights;
# - sig_db also contains L -> R, which is summed with the ligand-receptor weight when the two are combined (2 networks);
# - sig_zero and gr_zero have weight 0 and unknown isn't in the weights, so their links are dropped
LR = _network([("L", "R", "lr_db1"), ("L", "R", "lr_db2"), ("L2", "R", "lr_db1")])
SIG = _network([("R", "T", "sig_db"), ("L", "R", "sig_db"), ("T", "K", "sig_zero"), ("X", "Y", "unknown")])
GR = _network([("T", "G", "gr_db1"), ("T", "G", "gr_db2"), ("K", "G", "gr_zero")])
SOURCE_WEIGHTS = {
    "lr_db1": 0.5,
    "lr_db2": 0.25,
    "sig_db": 1.0,
    "sig_zero": 0.0,
    "gr_db1": 0.1,
    "gr_db2": 0.2,
    "gr_zero": 0.0,
    "not_in_any_network": 1.0,
}


def test_construct_weighted_networks_three_networks():
    out = construct_weighted_networks(LR, SIG, GR, SOURCE_WEIGHTS, n_output_networks=3)
    assert set(out.keys()) == {"lr", "sig", "gr"}
    assert_frame_equal(_sorted(out["lr"]), _weighted([("L", "R", 0.75), ("L2", "R", 0.5)]))
    assert_frame_equal(_sorted(out["sig"]), _weighted([("L", "R", 1.0), ("R", "T", 1.0)]))
    assert_frame_equal(_sorted(out["gr"]), _weighted([("T", "G", 0.1 + 0.2)]))


def test_construct_weighted_networks_two_networks():
    out = construct_weighted_networks(LR, SIG, GR, SOURCE_WEIGHTS, n_output_networks=2)
    assert set(out.keys()) == {"lr_sig", "gr"}
    # L -> R is in both the ligand-receptor and the signaling network: 0.5 + 0.25 + 1
    assert_frame_equal(_sorted(out["lr_sig"]), _weighted([("L", "R", 1.75), ("L2", "R", 0.5), ("R", "T", 1.0)]))
    assert_frame_equal(_sorted(out["gr"]), _weighted([("T", "G", 0.1 + 0.2)]))


@pytest.mark.parametrize("n_output_networks", [2, 3])
def test_construct_weighted_networks_dataframe_same_as_dict(n_output_networks):
    weights_df = pd.DataFrame({"source": list(SOURCE_WEIGHTS.keys()), "weight": list(SOURCE_WEIGHTS.values())})
    from_dict = construct_weighted_networks(LR, SIG, GR, SOURCE_WEIGHTS, n_output_networks=n_output_networks)
    from_df = construct_weighted_networks(LR, SIG, GR, weights_df, n_output_networks=n_output_networks)
    assert from_dict.keys() == from_df.keys()
    for key in from_dict:
        assert_frame_equal(_sorted(from_dict[key]), _sorted(from_df[key]))


@pytest.mark.parametrize("weight", [-0.1, 1.1])
def test_construct_weighted_networks_dataframe_weight_outside_interval(weight):
    weights_df = pd.DataFrame({"source": ["lr_db1"], "weight": [weight]})
    with pytest.raises(ValueError):
        construct_weighted_networks(LR, SIG, GR, weights_df)


# networks for construct_ligand_target_matrix (algorithm "direct", ltf_cutoff 0, so no quantile clip):
# the ligand-tf row of L contains the weights of L's ligand-signaling links and L itself gets the maximum of these
# weights (0.5): L 0.5, R 0.5, T 0.25 (R -> L2 isn't a link of L, so L2 gets 0)
# the scores of the targets are that row times the gene regulatory weights:
#   G1 = 0.5 * 0.3 (L -> G1) + 0.25 * 0.7 (T -> G1) = 0.325
#   G2 = 0.5 * 0.2 (R -> G2) = 0.1
#   G3 = 0.25 * 0.4 (T -> G3) = 0.1
# L2 -> G3 doesn't contribute (L2 has score 0 in the row of L); the other genes (L, L2, R, T) have score 0
LT_LR_NETWORK = pd.DataFrame({"from": ["L", "L2"], "to": ["R", "R2"]})
LT_WEIGHTED_NETWORKS = {
    "lr_sig": _weighted([("L", "R", 0.5), ("L", "T", 0.25), ("R", "T", 0.4), ("R", "L2", 0.3)]),
    "gr": _weighted([("L", "G1", 0.3), ("R", "G2", 0.2), ("T", "G1", 0.7), ("T", "G3", 0.4), ("L2", "G3", 0.9)]),
}


@pytest.mark.parametrize(
    ("remove_direct_links", "expected"),
    [
        ("no", {"G1": 0.325, "G2": 0.1, "G3": 0.1}),
        # without the regulatory links of the ligands of lr_network (L and L2): L -> G1 is removed
        ("ligand", {"G1": 0.175, "G2": 0.1, "G3": 0.1}),
        # also without those of the receptors (R and R2): R -> G2 is removed as well, so G2 isn't in any network anymore
        # and isn't a row of the matrix
        ("ligand_receptor", {"G1": 0.175, "G3": 0.1}),
    ],
)
def test_remove_direct_links_direct_algorithm(remove_direct_links, expected):
    gr_before = LT_WEIGHTED_NETWORKS["gr"].copy()
    mat, rows, cols = construct_ligand_target_matrix(
        LT_WEIGHTED_NETWORKS,
        LT_LR_NETWORK,
        ["L"],
        ltf_cutoff=0,
        algorithm="direct",
        remove_direct_links=remove_direct_links,
    )
    # the targets with a score and the other genes of the networks (with score 0)
    assert rows == sorted(set(expected) | {"L", "L2", "R", "T"})
    assert cols == ["L"]
    assert_allclose(mat[:, 0], [expected.get(gene, 0) for gene in rows], rtol=1e-12, atol=1e-15)
    # the caller's networks are left unchanged
    assert_frame_equal(LT_WEIGHTED_NETWORKS["gr"], gr_before)


@pytest.mark.parametrize(
    ("remove_direct_links", "removed_regulators"),
    [("ligand", {"L", "L2"}), ("ligand_receptor", {"L", "L2", "R", "R2"})],
)
def test_remove_direct_links_same_as_removing_the_links(remove_direct_links, removed_regulators):
    # removing the direct links gives the same matrix as constructing it (with personalized pagerank) from a gene
    # regulatory network without the links that start at the ligands (and receptors) of lr_network
    gr = LT_WEIGHTED_NETWORKS["gr"]
    without = {"lr_sig": LT_WEIGHTED_NETWORKS["lr_sig"], "gr": gr[~gr["from"].isin(removed_regulators)]}
    kwargs = {"ltf_cutoff": 0, "algorithm": "PPR", "damping_factor": 0.5}
    mat_removed, rows_removed, cols_removed = construct_ligand_target_matrix(
        LT_WEIGHTED_NETWORKS, LT_LR_NETWORK, ["L", "L2"], remove_direct_links=remove_direct_links, **kwargs
    )
    mat_manual, rows_manual, cols_manual = construct_ligand_target_matrix(
        without, LT_LR_NETWORK, ["L", "L2"], remove_direct_links="no", **kwargs
    )
    assert rows_removed == rows_manual
    assert cols_removed == cols_manual
    assert_allclose(mat_removed, mat_manual, rtol=1e-12, atol=1e-15)


def test_remove_direct_links_invalid():
    with pytest.raises(ValueError):
        construct_ligand_target_matrix(LT_WEIGHTED_NETWORKS, LT_LR_NETWORK, ["L"], remove_direct_links="receptor")


# an empty ligand-signaling network: according to the Notes of construct_ligand_tf_matrix, each ligand only reaches
# itself, its row is 1 at the ligand and 1/k at each member of a combination of k ligands, 0 elsewhere
EMPTY_LR_SIG_NETWORKS = {
    "lr_sig": _weighted([]),
    "gr": _weighted([("A", "G", 0.5), ("B", "G", 0.25), ("B", "H", 1.0)]),
}


@pytest.mark.parametrize("algorithm", ["PPR", "SPL", "direct"])
def test_ligand_tf_matrix_empty_ligand_signaling_network(algorithm):
    mat, rows, cols = construct_ligand_tf_matrix(EMPTY_LR_SIG_NETWORKS, [["A"], ["A", "B"]], algorithm=algorithm)
    # a combination is named after its members joined with "-"
    assert rows == ["A", "A-B"]
    assert cols == ["A", "B", "G", "H"]
    assert_allclose(mat, [[1, 0, 0, 0], [0.5, 0.5, 0, 0]])


def test_ligand_tf_matrix_empty_ligand_signaling_network_split_ppr():
    # the direct part (the ligand's own scores) is the whole row, the indirect part is 0
    (direct, indirect), rows, cols = construct_ligand_tf_matrix(
        EMPTY_LR_SIG_NETWORKS, [["A"], ["A", "B"]], algorithm="PPR", split_ppr=True
    )
    assert rows == ["A", "A-B"]
    assert_allclose(direct, [[1, 0, 0, 0], [0.5, 0.5, 0, 0]])
    assert_allclose(indirect, np.zeros((2, 4)))


@pytest.mark.parametrize("algorithm", ["SPL", "PPR"])
def test_ligand_tf_matrix_zero_weight_is_no_link(algorithm):
    # a ligand-signaling link with weight 0 (cost 1 / 0 = inf for SPL) gives the same matrix as without the link;
    # L2 -> R keeps R in the network
    links = [("L", "R", 1.0), ("R", "T", 2.0), ("L2", "R", 1.0)]
    gr = _weighted([("T", "G", 1.0)])
    with_zero = {"lr_sig": _weighted([*links, ("L", "T", 0.0)]), "gr": gr}
    without = {"lr_sig": _weighted(links), "gr": gr}
    mat_zero, rows_zero, cols_zero = construct_ligand_tf_matrix(with_zero, [["L"]], ltf_cutoff=0, algorithm=algorithm)
    mat, rows, cols = construct_ligand_tf_matrix(without, [["L"]], ltf_cutoff=0, algorithm=algorithm)
    assert (rows_zero, cols_zero) == (rows, cols)
    assert_allclose(mat_zero, mat)


def test_ligand_target_matrix_empty_ligand_signaling_network():
    # the ligand-tf rows times the gene regulatory weights: A: G 0.5; A-B: G 0.5 * 0.5 + 0.5 * 0.25, H 0.5 * 1
    lr_network = pd.DataFrame({"from": ["A", "B"], "to": ["RA", "RB"]})
    mat, rows, cols = construct_ligand_target_matrix(EMPTY_LR_SIG_NETWORKS, lr_network, [["A"], ["A", "B"]])
    assert rows == ["A", "B", "G", "H"]
    assert cols == ["A", "A-B"]
    assert_allclose(mat, [[0, 0], [0, 0], [0.5, 0.375], [0, 0.5]])


def test_model_from_source_weights_without_ligand_signaling_sources():
    # the ligand-receptor and signaling sources have weight 0, so the ligand-signaling network is empty and the ligand
    # only reaches itself: its target scores are its own (hub-corrected, hub 0 = unchanged) regulatory weights
    lr = _network([("A", "R", "lr_src")])
    sig = _network([("R", "T", "sig_src")])
    gr = _network([("A", "G", "gr_src"), ("T", "H", "gr_src")])
    out = construct_model_from_source_weights(
        {"lr_src": 0, "sig_src": 0, "gr_src": 0.5},
        lr_sig_hub=0,
        gr_hub=0,
        ltf_cutoff=0.99,
        damping_factor=0.5,
        lr_network=lr,
        gr_network=gr,
        sig_network=sig,
    )
    mat, rows, cols = out["ligand-target matrix"]
    assert cols == ["A"]
    expected = dict.fromkeys(rows, 0.0)
    expected["G"] = 0.5
    assert_allclose(mat[:, 0], [expected[gene] for gene in rows])


def _model_from_source_weights(source_weights, lr=None, **kwargs):
    # construct_model_from_source_weights on tiny networks with one source each
    return construct_model_from_source_weights(
        source_weights,
        lr_sig_hub=0,
        gr_hub=0,
        ltf_cutoff=0.99,
        damping_factor=0.5,
        lr_network=_network([("A", "R", "lr_src")]) if lr is None else lr,
        gr_network=_network([("A", "G", "gr_src"), ("T", "H", "gr_src")]),
        sig_network=_network([("R", "T", "sig_src")]),
        **kwargs,
    )


@pytest.mark.parametrize(
    "source_weights",
    [
        {"lr_src": 0, "sig_src": 0, "gr_src": 0},
        {},
        pd.DataFrame({"source": ["lr_src", "sig_src", "gr_src"], "weight": [0.0, 0.0, 0.0]}),
    ],
)
@pytest.mark.parametrize("return_all_matrices", [False, True])
@pytest.mark.parametrize("return_weighted_networks", [False, True])
def test_model_from_source_weights_all_zero(source_weights, return_all_matrices, return_weighted_networks):
    # without a weighted source no model is constructed: the keys of a model (without the ones the flags leave out),
    # all None
    out = _model_from_source_weights(
        source_weights,
        return_all_matrices=return_all_matrices,
        return_weighted_networks=return_weighted_networks,
    )
    model = _model_from_source_weights(
        {"lr_src": 1, "sig_src": 1, "gr_src": 1},
        return_all_matrices=return_all_matrices,
        return_weighted_networks=return_weighted_networks,
    )
    assert list(out) == list(model)
    assert all(value is None for value in out.values())


@pytest.mark.parametrize(
    ("source_weights", "lr", "error"),
    [
        # weights outside [0, 1] are rejected, also when they sum to 0
        ({"lr_src": 0.5, "sig_src": -0.5, "gr_src": 0}, None, ValueError),
        # the networks are type checked, also when all weights are 0 and ligands is None
        ({"lr_src": 0, "sig_src": 0, "gr_src": 0}, "not a data frame", TypeError),
        ("not source weights", None, TypeError),
    ],
)
def test_model_from_source_weights_validated_before_all_zero(source_weights, lr, error):
    with pytest.raises(error, match="should"):
        _model_from_source_weights(source_weights, lr=lr)


# the gene regulatory network for construct_tf_target_matrix; genes, sorted: G1, G3, L, T (L -> T is only in the
# ligand-signaling network, T is a regulator and L too)
TFT_NETWORKS = {
    "lr_sig": _weighted([("L", "T", 1.0)]),
    "gr": _weighted([("T", "G1", 0.7), ("T", "G3", 0.4), ("L", "G1", 0.3)]),
}


@pytest.mark.parametrize("column_major", [False, True])
def test_tf_target_matrix(column_major):
    mat, rows, cols = construct_tf_target_matrix(TFT_NETWORKS, column_major=column_major)
    assert isinstance(mat, csc_array if column_major else csr_array)
    assert rows == cols == ["G1", "G3", "L", "T"]
    expected = np.zeros((4, 4))
    expected[2, 0] = 0.3
    expected[3, 0] = 0.7
    expected[3, 1] = 0.4
    assert_allclose(mat.toarray(), expected)


@pytest.mark.parametrize("column_major", [False, True])
def test_tf_target_matrix_standalone_output(column_major):
    # only the regulators (genes with gene regulatory links) are kept as rows, the columns are all genes
    mat, rows, cols = construct_tf_target_matrix(TFT_NETWORKS, standalone_output=True, column_major=column_major)
    assert rows == ["L", "T"]
    assert cols == ["G1", "G3", "L", "T"]
    assert_allclose(mat.toarray(), [[0.3, 0, 0, 0], [0.7, 0.4, 0, 0]])


# secondary targets: compared with nichenetr's construct_ligand_target_matrix(secondary_targets = TRUE) on the networks
# of the remove_direct_links tests with an extra regulatory link G1 -> G4 (a primary target that regulates another
# gene); the expected matrices are the output of data/secondary_targets_nichenetr/generate_reference.R
SECONDARY_WEIGHTED_NETWORKS = {
    "lr_sig": LT_WEIGHTED_NETWORKS["lr_sig"],
    "gr": pd.concat((LT_WEIGHTED_NETWORKS["gr"], _weighted([("G1", "G4", 0.6)])), ignore_index=True),
}


@pytest.mark.parametrize("algorithm", ["PPR", "direct"])
@pytest.mark.parametrize("ltf_cutoff", [0, 0.5])
def test_secondary_targets_same_as_nichenetr(algorithm, ltf_cutoff):
    expected = pd.read_csv(
        f"./tests/data/secondary_targets_nichenetr/secondary_{algorithm}_cutoff{ltf_cutoff}.csv", index_col=0
    )
    mat, rows, cols = construct_ligand_target_matrix(
        SECONDARY_WEIGHTED_NETWORKS,
        LT_LR_NETWORK,
        ["L", "L2"],
        ltf_cutoff=ltf_cutoff,
        algorithm=algorithm,
        damping_factor=0.5,
        secondary_targets=True,
    )
    assert set(rows) == set(expected.index.tolist())
    assert cols == expected.columns.tolist()
    assert_allclose(mat, expected.loc[rows, cols].to_numpy(), rtol=1e-6)


def _dense(mat):
    return mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)


@pytest.mark.parametrize("split_direct", ["no", "ltf"])
def test_return_all_matrices_ligands_as_rows_transposed(split_direct):
    # with ligands_as_cols=False, the three matrices are the transposes of those with ligands_as_cols=True (rows and
    # column names swapped), the split ltf matrix as a (direct, indirect) pair
    kwargs = {"ltf_cutoff": 0, "algorithm": "PPR", "damping_factor": 0.5, "split_direct": split_direct}
    as_cols = construct_ligand_target_matrix(
        LT_WEIGHTED_NETWORKS, LT_LR_NETWORK, ["L", "L2"], return_all_matrices=True, ligands_as_cols=True, **kwargs
    )
    as_rows = construct_ligand_target_matrix(
        LT_WEIGHTED_NETWORKS, LT_LR_NETWORK, ["L", "L2"], return_all_matrices=True, ligands_as_cols=False, **kwargs
    )
    for (mat_cols, rows_cols, cols_cols), (mat_rows, rows_rows, cols_rows) in zip(as_cols, as_rows, strict=True):
        assert rows_rows == cols_cols
        assert cols_rows == rows_cols
        if isinstance(mat_cols, tuple):
            assert len(mat_rows) == len(mat_cols) == 2
            for part_rows, part_cols in zip(mat_rows, mat_cols, strict=True):
                assert_allclose(_dense(part_rows), _dense(part_cols).T, rtol=0, atol=0)
        else:
            # the tf-target matrix is sparse
            assert_allclose(_dense(mat_rows), _dense(mat_cols).T, rtol=0, atol=0)
    # the ligand-target matrix is the one returned without return_all_matrices
    mat, rows, cols = construct_ligand_target_matrix(
        LT_WEIGHTED_NETWORKS, LT_LR_NETWORK, ["L", "L2"], ligands_as_cols=False, **kwargs
    )
    assert rows == as_rows[0][1]
    assert cols == as_rows[0][2]
    assert_allclose(mat, as_rows[0][0], rtol=0, atol=0)
