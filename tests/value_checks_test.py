# type: ignore

"""
The value checks of the public functions and classes: each case passes arguments of the right type with one invalid
value (a value outside the allowed range, a missing column, key or name, names that don't fit the shape ...) on small
made-up inputs. The expected outcome is the exception documented in the Raises section of the docstring (ValueError,
KeyError, IndexError or a nichenetpy exception), with a distinctive fragment of its message. Checks that other test files
already cover are left out.
"""

import re

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy.sparse import csc_array, csr_array

from nichenetpy.ann_utils import subset_ann
from nichenetpy.evaluation import EvaluationData
from nichenetpy.exception import NicheNetError, NotInModelError, NoTrueSamplesError
from nichenetpy.extraction import get_expressed_genes, get_lfc_celltype
from nichenetpy.gene_symbol import GeneAliasInfo
from nichenetpy.io import write_ligand_target_matrix, write_network, write_sparse_matrix, write_weighted_network
from nichenetpy.metrics import (
    average_precision_at_k,
    calculate_evaluation_metrics,
    calculate_prediction_evaluation_metrics,
    dcg_at_k,
    group_metrics,
    ndcg_at_k,
    precision_at_k,
)
from nichenetpy.model_construction import (
    apply_hub_correction,
    construct_ligand_target_matrix,
    construct_ligand_tf_matrix,
    construct_weighted_networks,
)
from nichenetpy.network import LigandReceptorNetwork, Network, WeightedNetwork
from nichenetpy.normalization import scale_quantile
from nichenetpy.parameter_optimization import compute_evaluation_scores
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.prioritization import generate_prioritization_table, process_table_to_ic
from nichenetpy.utils import decomplexify, rank_genes_groups_to_dataframe, subset_matrix
from nichenetpy.wilcoxon import wilcoxon_rank_sum_test
from nichenetpy.wrappers import run_nichenet, run_nichenet_cluster_de


def _match(fragment):
    # a regular expression that matches the fragment literally
    return re.escape(fragment)


def _ann(with_x=True):
    # 4 cells (2 cell types, 2 groups) and 3 genes, the expression is in the "data" layer (and in X if with_x)
    data = np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 1.0], [2.0, 1.0, 0.0], [0.5, 0.0, 4.0]])
    obs = pd.DataFrame(
        {"celltype": ["S", "S", "R", "R"], "group": ["A", "B", "A", "B"]}, index=["c0", "c1", "c2", "c3"]
    )
    # var gives the genes: without X, anndata < 0.12 doesn't take the number of genes from the layers
    return AnnData(
        X=data.copy() if with_x else None,
        obs=obs,
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
        layers={"data": data.copy()},
    )


def _predictor():
    # 3 genes x 2 ligands
    return LigandActivityPredictor(
        np.asfortranarray([[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]), ["g0", "g1", "g2"], ["L1", "L2"]
    )


def _call(func, valid, overrides):
    return func(**{**valid, **overrides})


# ann_utils.subset_ann


def _subset_ann_kwargs():
    return {"ann": _ann(), "val": "R", "val_col": "celltype", "genes": ["g0"], "layers": ["data"]}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"layers": [], "subset_X": False}, id="no_layers_and_no_X_subset"),
        pytest.param({"ann": _ann(with_x=False), "layers": []}, id="no_layers_and_no_X"),
    ],
)
def test_subset_ann_value_checks(overrides):
    with pytest.raises(ValueError, match=_match("if layers=[] then X must be defined and subset_X must be True")):
        _call(subset_ann, _subset_ann_kwargs(), overrides)


# evaluation.EvaluationData


@pytest.mark.parametrize(
    ("item", "message"),
    [
        pytest.param({"name": "s1", "response": {"g": True}}, "item should have a 'from' key", id="no_ligand"),
        pytest.param({"name": "s1", "from": "L"}, "item should have a 'response' key", id="no_response"),
        pytest.param(
            {"name": "s1", "from": "L", "response": ["g"]}, "'response' does not map to a dict", id="response_list"
        ),
        pytest.param({"from": "L", "response": {"g": True}}, "item should have a 'name' key", id="no_name"),
        pytest.param(
            {"name": 1, "from": "L", "response": {"g": True}}, "'name' does not map to a string", id="name_int"
        ),
    ],
)
@pytest.mark.parametrize("method", ["add", "add_all", "constructor"])
def test_evaluation_data_value_checks(item, message, method):
    with pytest.raises(ValueError, match=_match(message)):
        if method == "add":
            EvaluationData().add(item)
        elif method == "add_all":
            EvaluationData().add_all([item])
        else:
            EvaluationData([item])


@pytest.mark.parametrize(
    ("val", "message"),
    [
        pytest.param({"response": {"g": True}}, "item should have a 'from' key", id="no_ligand"),
        pytest.param({"from": "L"}, "item should have a 'response' key", id="no_response"),
        pytest.param({"from": "L", "response": ["g"]}, "'response' does not map to a dict", id="response_list"),
    ],
)
def test_evaluation_data_setitem_value_checks(val, message):
    data = EvaluationData()
    with pytest.raises(ValueError, match=_match(message)):
        data["s1"] = val
    with pytest.raises(ValueError, match=_match(message)):
        EvaluationData({"s1": val})


# extraction.get_expressed_genes


@pytest.mark.parametrize("pct", [pytest.param(-0.1, id="negative"), pytest.param(1.5, id="above_1")])
def test_get_expressed_genes_pct(pct):
    with pytest.raises(ValueError, match=_match(f"pct should be between 0 and 1, was {pct}")):
        get_expressed_genes("R", _ann(), pct=pct, celltype_col="celltype", layer="data")


# extraction.get_lfc_celltype


def _ann_sender_one_condition():
    # _ann where the sender S only has cells of group A (the receiver R has cells of A and B)
    ann = _ann()
    ann.obs["group"] = ["A", "A", "A", "B"]
    return ann


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {"condition_ref": "C"},
            "condition_ref should be a condition of the cells of 'S' (in obs['group']), was 'C'",
            id="unknown_condition",
        ),
        pytest.param(
            {"condition_ref": "C", "scanpy_lfc": True},
            "condition_ref should be a condition of the cells of 'S' (in obs['group']), was 'C'",
            id="unknown_condition_scanpy",
        ),
        pytest.param(
            {"condition_ref": "A"},
            "condition_ref should be another condition than condition_oi, both were 'A'",
            id="same_condition",
        ),
        pytest.param({"condition_col": "cond"}, "There is no column 'cond' in the AnnData object", id="unknown_column"),
    ],
)
def test_get_lfc_celltype_value_checks(overrides, message):
    valid = {
        "ann": _ann(),
        "celltype": "S",
        "condition_col": "group",
        "condition_oi": "A",
        "condition_ref": "B",
        "layer": "data",
    }
    with pytest.raises(ValueError, match=_match(message)):
        _call(get_lfc_celltype, valid, overrides)


@pytest.mark.parametrize(
    ("condition_oi", "condition_ref", "name"), [("A", "B", "condition_ref"), ("B", "A", "condition_oi")]
)
def test_get_lfc_celltype_condition_without_cells_of_celltype(condition_oi, condition_ref, name):
    # B is a condition of the AnnData object, but S has no cells of B: the log fold changes were infinite
    message = f"{name} should be a condition of the cells of 'S' (in obs['group']), was 'B'"
    with pytest.raises(ValueError, match=_match(message)):
        get_lfc_celltype(_ann_sender_one_condition(), "S", "group", condition_oi, condition_ref, "data")


# gene_symbol.GeneAliasInfo


def test_gene_alias_info_unknown_gene():
    with pytest.raises(KeyError, match=_match("unknown is not a recognized gene")):
        GeneAliasInfo({"alias": ("SYMBOL", 1)})["unknown"]


# io: names with a newline character can't be written


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(
            lambda f: write_ligand_target_matrix(
                f, mat=np.ones((2, 2)), row_names=["g\n1", "g2"], col_names=["L1", "L2"]
            ),
            id="ligand_target_matrix_row_names",
        ),
        pytest.param(
            lambda f: write_ligand_target_matrix(
                f, mat=np.ones((2, 2)), row_names=["g1", "g2"], col_names=["L1", "L\n2"]
            ),
            id="ligand_target_matrix_col_names",
        ),
        pytest.param(
            lambda f: write_sparse_matrix(f, csc_array(np.ones((2, 2))), ["g\n1", "g2"], ["L1", "L2"]),
            id="sparse_matrix_row_names",
        ),
        pytest.param(
            lambda f: write_sparse_matrix(f, csr_array(np.ones((2, 2))), ["g1", "g2"], ["L1", "L\n2"]),
            id="sparse_matrix_col_names",
        ),
        pytest.param(lambda f: write_network(f, [("L\n1", "R1")]), id="network"),
        pytest.param(lambda f: write_weighted_network(f, [("L1", "R\n1", 0.5)]), id="weighted_network"),
    ],
)
def test_write_names_with_newline(tmp_path, write):
    with pytest.raises(ValueError, match=_match("names can't contain a newline character")):
        write(str(tmp_path / "out.bin"))


# metrics


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(
            lambda: calculate_evaluation_metrics([0.1, 0.2, 0.3], [0, 0, 0], ("aupr", "auroc")), id="evaluation"
        ),
        pytest.param(lambda: calculate_prediction_evaluation_metrics([0.1, 0.2, 0.3], [0, 0, 0]), id="prediction"),
        pytest.param(
            lambda: calculate_prediction_evaluation_metrics([0.1, 0.2, 0.3], [0, 0, 0], allow_nan=True),
            id="prediction_allow_nan",
        ),
    ],
)
def test_metrics_no_true_samples(call):
    # NoTrueSamplesError is a ValueError, also raised with allow_nan
    with pytest.raises(NoTrueSamplesError, match=_match("There are no true samples in response")):
        call()


@pytest.mark.parametrize("allow_nan", [False, True])
@pytest.mark.parametrize(
    "metrics",
    # a function, so that each test gets a new generator
    [lambda: ["auroc", "nonsense"], lambda: ("aupr", "AUROC"), lambda: (name for name in ["nonsense"])],
    ids=["list", "tuple", "generator"],
)
def test_calculate_evaluation_metrics_unknown_metric(metrics, allow_nan):
    # an unknown metric name is an error, also with allow_nan (which turns undefined metrics into NaN)
    with pytest.raises(ValueError, match=_match("metrics should be a subset of 'aupr', 'aupr_corrected', 'auroc'")):
        calculate_evaluation_metrics([0.1, 0.9, 0.4], [0, 1, 0], metrics(), allow_nan=allow_nan)


@pytest.mark.parametrize("k", [-1, -3, np.int64(-2)], ids=["-1", "-3", "numpy-int"])
@pytest.mark.parametrize(
    "call",
    [
        lambda k: precision_at_k([0, 1, 2, 3], [1.0, 0.0, 1.0, 0.0], k),
        lambda k: dcg_at_k([0, 1, 2, 3], [1.0, 0.0, 1.0, 0.0], k),
        lambda k: average_precision_at_k([1.0, 0.0, 1.0, 0.0], [0.9, 0.7, 0.5, 0.1], k),
        lambda k: ndcg_at_k([1.0, 0.0, 1.0, 0.0], [0.9, 0.7, 0.5, 0.1], k),
    ],
    ids=["precision", "dcg", "average_precision", "ndcg"],
)
def test_metrics_at_k_negative_k(call, k):
    # k is the index of the last position in the top (0 is the top 1), so it can't be negative (a negative k sliced
    # from the end of the ranking)
    with pytest.raises(
        ValueError, match=_match(f"k should be at least 0 (the index of the last position in the top), was {k}")
    ):
        call(k)


def _group_metrics_kwargs():
    return {"ann": _ann(), "groupby": "group", "group_oi": "A", "group_ref": "B", "layer": "data"}


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        pytest.param({"groupby": "missing"}, ValueError, "can't group by missing as it is not present", id="groupby"),
        pytest.param({"group_ref": "A"}, ValueError, "group_oi and group_ref should be different", id="same_groups"),
        pytest.param({"group_oi": "Z"}, NicheNetError, "There are no cells in the group of interest", id="group_oi"),
        pytest.param({"group_ref": "Z"}, NicheNetError, "There are no cells in the reference group", id="group_ref"),
        pytest.param(
            {"group_oi": None, "group_ref": "Z"},
            NicheNetError,
            "There are no cells in the reference group",
            id="all_groups_group_ref",
        ),
    ],
)
def test_group_metrics_value_checks(overrides, error, message):
    with pytest.raises(error, match=_match(message)):
        _call(group_metrics, _group_metrics_kwargs(), overrides)


# model_construction


def _weighted_networks():
    # L -> R -> T in the ligand-signaling network, T -> G in the gene regulatory network
    return {
        "lr_sig": pd.DataFrame({"from": ["L", "R"], "to": ["R", "T"], "weight": [1.0, 1.0]}),
        "gr": pd.DataFrame({"from": ["T", "T"], "to": ["G", "L"], "weight": [1.0, 0.5]}),
    }


@pytest.mark.parametrize("n_output_networks", [1, 4])
def test_construct_weighted_networks_n_output_networks(n_output_networks):
    with pytest.raises(ValueError, match=_match("n_output_networks should be 2 or 3")):
        construct_weighted_networks(
            pd.DataFrame({"from": ["L"], "to": ["R"], "source": ["lr"]}),
            pd.DataFrame({"from": ["R"], "to": ["T"], "source": ["sig"]}),
            pd.DataFrame({"from": ["T"], "to": ["G"], "source": ["gr"]}),
            {"lr": 1.0, "sig": 1.0, "gr": 1.0},
            n_output_networks=n_output_networks,
        )


@pytest.mark.parametrize("hub", [pytest.param(-0.1, id="negative"), pytest.param(1.5, id="above_1")])
def test_apply_hub_correction_hub(hub):
    with pytest.raises(ValueError, match=_match(f"hub should be in the interval [0, 1], was {hub}")):
        apply_hub_correction(_weighted_networks()["gr"], hub)


def _ligand_tf_kwargs():
    return {
        "weighted_networks": _weighted_networks(),
        "ligands": [["L"]],
        "ltf_cutoff": 0.5,
        "algorithm": "PPR",
        "damping_factor": 0.5,
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"ltf_cutoff": 1}, "ltf_cutoff should be at least 0 and smaller than 1, was 1", id="ltf_cutoff_1"),
        pytest.param(
            {"ltf_cutoff": -0.1},
            "ltf_cutoff should be at least 0 and smaller than 1, was -0.1",
            id="ltf_cutoff_negative",
        ),
        pytest.param(
            {"damping_factor": -0.1},
            "damping_factor should be at least 0 and smaller than 1, was -0.1",
            id="damping_factor_negative",
        ),
        pytest.param(
            {"ligands": [["L"], ["L"]]}, "several ligands (or combinations) have the same name: ['L']", id="same_ligand"
        ),
        pytest.param(
            {"ligands": [["L", "R"], ["L"], ["L", "R"]]},
            "several ligands (or combinations) have the same name: ['L-R']",
            id="same_combination_name",
        ),
        pytest.param({"ligands": [["Z"]]}, "none of the ligands are present in the weighted networks", id="no_ligands"),
        pytest.param(
            {"weighted_networks": {key: df.iloc[:0] for key, df in _weighted_networks().items()}},
            "none of the ligands are present in the weighted networks",
            id="empty_networks",
        ),
        pytest.param(
            {
                "weighted_networks": {
                    "lr": _weighted_networks()["lr_sig"],
                    "sig": _weighted_networks()["lr_sig"],
                    "gr": _weighted_networks()["gr"],
                }
            },
            "weighted_networks should contain 'lr_sig' and 'gr' (as construct_weighted_networks returns with n_output_networks=2), has ['gr', 'lr', 'sig']",
            id="three_networks",
        ),
        pytest.param(
            {"weighted_networks": {"lr_sig": _weighted_networks()["lr_sig"]}},
            "weighted_networks should contain 'lr_sig' and 'gr' (as construct_weighted_networks returns with n_output_networks=2), has ['lr_sig']",
            id="no_gr",
        ),
        pytest.param({"algorithm": "BFS"}, "algorithm should be 'PPR', 'SPL' or 'direct', was BFS", id="algorithm"),
    ],
)
def test_construct_ligand_tf_matrix_value_checks(overrides, message):
    with pytest.raises(ValueError, match=_match(message)):
        _call(construct_ligand_tf_matrix, _ligand_tf_kwargs(), overrides)


def _ligand_target_kwargs():
    return {
        "weighted_networks": _weighted_networks(),
        "lr_network": pd.DataFrame({"from": ["L"], "to": ["R"]}),
        "ligands": ["L"],
        "ltf_cutoff": 0.5,
        "algorithm": "PPR",
        "damping_factor": 0.5,
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"ltf_cutoff": 1}, "ltf_cutoff should be at least 0 and smaller than 1, was 1", id="ltf_cutoff_1"),
        pytest.param(
            {"ltf_cutoff": -0.1},
            "ltf_cutoff should be at least 0 and smaller than 1, was -0.1",
            id="ltf_cutoff_negative",
        ),
        pytest.param(
            {"damping_factor": 1},
            "damping_factor should be at least 0 and smaller than 1, was 1",
            id="damping_factor_1",
        ),
        pytest.param(
            {"damping_factor": -0.1},
            "damping_factor should be at least 0 and smaller than 1, was -0.1",
            id="damping_factor_negative",
        ),
        pytest.param(
            {"split_direct": "both"},
            "split_direct should be in ['no', 'ltf', 'tft', 'ltf-tft'], was both",
            id="split_direct",
        ),
        pytest.param(
            {"split_direct": "ltf", "algorithm": "SPL"},
            "When split_direct is 'ltf' or 'ltf-tft' algorithm must be 'PPR'",
            id="split_direct_ltf_spl",
        ),
        pytest.param(
            {"split_direct": "ltf-tft", "algorithm": "direct"},
            "When split_direct is 'ltf' or 'ltf-tft' algorithm must be 'PPR'",
            id="split_direct_ltf_tft_direct",
        ),
        pytest.param({"direct_coef": 1.5}, "direct_coef should be between 0 and 1, was 1.5", id="direct_coef_above_1"),
        pytest.param(
            {"direct_coef": -0.5}, "direct_coef should be between 0 and 1, was -0.5", id="direct_coef_negative"
        ),
        pytest.param(
            {"ppr_implementation": "igraph"},
            "ppr_implementation should be 'nichenetr' or 'scikit-network', was igraph",
            id="ppr_implementation",
        ),
        pytest.param({"ligands": ["Z"]}, "none of the ligands are present in the weighted networks", id="no_ligands"),
        pytest.param(
            {
                "weighted_networks": {
                    "lr": _weighted_networks()["lr_sig"],
                    "sig": _weighted_networks()["lr_sig"],
                    "gr": _weighted_networks()["gr"],
                }
            },
            "weighted_networks should contain 'lr_sig' and 'gr' (as construct_weighted_networks returns with n_output_networks=2), has ['gr', 'lr', 'sig']",
            id="three_networks",
        ),
        pytest.param(
            {"weighted_networks": {"lr_sig": _weighted_networks()["lr_sig"]}},
            "weighted_networks should contain 'lr_sig' and 'gr' (as construct_weighted_networks returns with n_output_networks=2), has ['lr_sig']",
            id="no_gr",
        ),
        pytest.param({"algorithm": "BFS"}, "algorithm should be 'PPR', 'SPL' or 'direct', was BFS", id="algorithm"),
    ],
)
def test_construct_ligand_target_matrix_value_checks(overrides, message):
    with pytest.raises(ValueError, match=_match(message)):
        _call(construct_ligand_target_matrix, _ligand_target_kwargs(), overrides)


# network


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(Network, id="Network"),
        pytest.param(LigandReceptorNetwork, id="LR"),
        pytest.param(WeightedNetwork, id="Weighted"),
    ],
)
def test_network_without_mapping_or_filename(cls):
    with pytest.raises(ValueError, match=_match("either mapping or filename must be provided as arguments")):
        cls()


@pytest.mark.parametrize(
    ("cls", "mapping", "message"),
    [
        pytest.param(
            Network,
            pd.DataFrame({"from": ["L1"], "x": ["R1"]}),
            "mapping should have the columns 'from', 'to', is missing 'to'",
            id="Network-column",
        ),
        pytest.param(
            WeightedNetwork,
            pd.DataFrame({"from": ["L1"], "to": ["R1"]}),
            "mapping should have the columns 'from', 'to', 'weight', is missing 'weight'",
            id="Weighted-column",
        ),
        pytest.param(
            LigandReceptorNetwork,
            [("L1", "R1", 1.0)],
            "the links in mapping should be tuples (from, to), was ('L1', 'R1', 1.0)",
            id="LR-length",
        ),
        pytest.param(
            WeightedNetwork,
            [("L1", "R1")],
            "the links in mapping should be tuples (from, to, weight), was ('L1', 'R1')",
            id="Weighted-length",
        ),
    ],
)
def test_network_mapping_value_checks(cls, mapping, message):
    with pytest.raises(ValueError, match=_match(message)):
        cls(mapping)


@pytest.mark.parametrize(
    "lookup",
    [
        pytest.param(lambda network: network["Z"], id="getitem"),
        pytest.param(lambda network: list(network.mapping_iter("Z")), id="mapping_iter"),
    ],
)
def test_network_unknown_source(lookup):
    network = LigandReceptorNetwork([("L1", "R1"), ("L2", "R2")])
    with pytest.raises(KeyError, match=_match("there is no edge with 'Z' as source")):
        lookup(network)


# normalization.scale_quantile


@pytest.mark.parametrize(
    ("data", "message"),
    [
        pytest.param([], "data was empty", id="empty_list"),
        pytest.param(
            [[1.0, 2.0], [3.0]], "data should be a 1-dimensional or 2-dimensional array of numbers", id="ragged"
        ),
        pytest.param(
            np.array(["a", "b"]), "data should be a 1-dimensional or 2-dimensional array of numbers", id="str_array"
        ),
        pytest.param(
            np.array([True, False]), "data should be a 1-dimensional or 2-dimensional array of numbers", id="bool_array"
        ),
        pytest.param(
            np.array([1 + 1j, 2 + 0j]), "data should be a 1-dimensional or 2-dimensional array of numbers", id="complex"
        ),
        pytest.param(
            np.zeros((2, 2, 2)), "data should be 1-dimensional or 2-dimensional, shape was (2, 2, 2)", id="3d"
        ),
    ],
)
def test_scale_quantile_value_checks(data, message):
    with pytest.raises(ValueError, match=_match(message)):
        scale_quantile(data)


# parameter_optimization.compute_evaluation_scores


def _evaluation_scores_kwargs():
    return {
        "eval_res": {
            "performances_target_prediction": pd.DataFrame(),
            "performances_ligand_prediction": pd.DataFrame(),
        },
        "ligands": ["L1"],
    }


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        pytest.param(
            {"eval_res": {"performances_target_prediction": None, "performances_ligand_prediction": pd.DataFrame()}},
            ValueError,
            "eval_res['performances_target_prediction'] was None",
            id="target_prediction_none",
        ),
        pytest.param(
            {"objective_fs": {"target_prediction": {}}},
            KeyError,
            "objective_fs should have exactly 'target_prediction' and 'ligand_prediction' as keys",
            id="objective_fs_missing_key",
        ),
        pytest.param(
            {"objective_fs": {"target_prediction": {}, "ligand_prediction": {}, "other": {}}},
            KeyError,
            "objective_fs should have exactly 'target_prediction' and 'ligand_prediction' as keys",
            id="objective_fs_extra_key",
        ),
        pytest.param(
            {"objective_fs": {"target_prediction": {}, "other": {}}},
            KeyError,
            "objective_fs should have exactly 'target_prediction' and 'ligand_prediction' as keys",
            id="objective_fs_wrong_key",
        ),
    ],
)
def test_compute_evaluation_scores_value_checks(overrides, error, message):
    with pytest.raises(error, match=_match(message)):
        _call(compute_evaluation_scores, _evaluation_scores_kwargs(), overrides)


# prediction.LigandActivityPredictor


def _predictor_kwargs():
    return {
        "ligand_target_matrix": np.asfortranarray(np.ones((3, 2))),
        "row_names": ["g0", "g1", "g2"],
        "col_names": ["L1", "L2"],
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"row_names": ["g0", "g1"]}, "but there are 2 row names and 2 column names", id="row_names_short"),
        pytest.param(
            {"col_names": ["L1", "L2", "L3"]}, "but there are 3 row names and 3 column names", id="col_names_long"
        ),
        pytest.param(
            {"ligand_target_matrix": csc_array(np.eye(2))},
            "ligand_target_matrix has shape (2, 2), but there are 3 row names",
            id="sparse_shape",
        ),
        pytest.param({"row_names": ["g0", "g1", "g0"]}, "row_names contains duplicates", id="duplicate_rows"),
        pytest.param({"col_names": ["L1", "L1"]}, "col_names contains duplicates", id="duplicate_cols"),
        pytest.param(
            {"col_names": [("L1", "L2"), ("L1", "L2")]}, "col_names contains duplicates", id="duplicate_combinations"
        ),
    ],
)
def test_ligand_activity_predictor_value_checks(overrides, message):
    with pytest.raises(ValueError, match=_match(message)):
        _call(LigandActivityPredictor, _predictor_kwargs(), overrides)


def test_gene2index_unknown_gene():
    with pytest.raises(NotInModelError, match=_match("g9 not in ligand_target_matrix")):
        _predictor().gene2index("g9")


# prioritization.generate_prioritization_table


@pytest.mark.parametrize("table_type", ["DE", "Expression", ""])
def test_process_table_to_ic_table_type(table_type):
    tab = pd.DataFrame({"celltype": ["S"], "gene": ["g0"], "avg_exp": [1.0]})
    with pytest.raises(
        ValueError, match=_match("table_type argument should be 'expression', 'celltype_DE' or 'group_DE'")
    ):
        process_table_to_ic(tab, table_type, LigandReceptorNetwork([("g0", "g1")]))


def _prioritizing_weights(**changes):
    return {
        "de_ligand": 1,
        "de_receptor": 1,
        "activity_scaled": 1,
        "exprs_ligand": 1,
        "exprs_receptor": 1,
        "ligand_condition_specificity": 0,
        "receptor_condition_specificity": 0,
        **changes,
    }


def _prioritization_kwargs():
    return {
        "sender_receiver_info": pd.DataFrame(),
        "sender_receiver_de": pd.DataFrame(),
        "ligand_activities": pd.DataFrame(),
        "lr_condition_de": None,
        "prioritizing_weights": _prioritizing_weights(),
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param(
            {"prioritizing_weights": {k: v for k, v in _prioritizing_weights().items() if k != "exprs_receptor"}},
            "exprs_receptor key missing in prioritizing_weights",
            id="missing_weight",
        ),
        pytest.param(
            {"prioritizing_weights": _prioritizing_weights(ligand_condition_specificity=1)},
            "lr_condition_de is None, yet the condition specificity weights are nonzero",
            id="ligand_condition_specificity",
        ),
        pytest.param(
            {"prioritizing_weights": _prioritizing_weights(receptor_condition_specificity=0.5)},
            "lr_condition_de is None, yet the condition specificity weights are nonzero",
            id="receptor_condition_specificity",
        ),
    ],
)
def test_generate_prioritization_table_value_checks(overrides, message):
    with pytest.raises(ValueError, match=_match(message)):
        _call(generate_prioritization_table, _prioritization_kwargs(), overrides)


# utils


@pytest.mark.parametrize("mat_type", [pytest.param(np.asarray, id="ndarray"), pytest.param(csr_array, id="csr")])
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        pytest.param({"rows": [True, False]}, "rows is a boolean mask of length 2, the axis has length 3", id="rows"),
        pytest.param(
            {"cols": np.array([True, False, True])},
            "cols is a boolean mask of length 3, the axis has length 2",
            id="cols",
        ),
    ],
)
def test_subset_matrix_mask_length(mat_type, kwargs, message):
    mat = mat_type(np.arange(6, dtype=float).reshape(3, 2))
    with pytest.raises(IndexError, match=_match(message)):
        subset_matrix(mat, **kwargs)


def test_decomplexify_missing_from_col():
    with pytest.raises(ValueError, match=_match("There is no column 'ligand' in the data frame")):
        decomplexify(pd.DataFrame({"from": ["A_B"], "receptor": ["R"]}))


def test_rank_genes_groups_to_dataframe_missing_groupby():
    with pytest.raises(ValueError, match=_match("There is no column 'missing' in the AnnData object")):
        rank_genes_groups_to_dataframe(_ann(), "missing")


# wilcoxon.wilcoxon_rank_sum_test


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"layer": "counts"}, "There is no layer 'counts' in the AnnData object", id="layer"),
        pytest.param({"groupby": "missing"}, "There is no column 'missing' in the AnnData object", id="groupby"),
    ],
)
def test_wilcoxon_rank_sum_test_value_checks(overrides, message):
    with pytest.raises(ValueError, match=_match(message)):
        _call(wilcoxon_rank_sum_test, {"ann": _ann(), "groupby": "group", "layer": "data"}, overrides)


# wrappers


def test_run_nichenet_prioritization_table_without_senders():
    with pytest.raises(ValueError, match=_match("sender_celltypes needs to be provided if get_prioritization_table")):
        run_nichenet(
            _ann(),
            _predictor(),
            LigandReceptorNetwork([("L1", "g0"), ("L2", "g1")]),
            "R",
            "group",
            "A",
            "B",
            sender_celltypes=None,
            get_prioritization_table=True,
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        pytest.param({"expression_pct": 1.5}, "expression_pct should be between 0 and 1, was 1.5", id="expression_pct"),
        pytest.param(
            {"target_evaluation_metric": "pearsonr"},
            "target_evaluation_metric should be 'aupr', 'aupr_corrected', 'auroc' or 'pearson', was 'pearsonr'",
            id="target_evaluation_metric",
        ),
        # a negative top n sliced from the end of the ranking (ligands) or was only rejected by an inner function
        # (targets), with the name n
        pytest.param({"ligands_top_n": -1}, "ligands_top_n should be at least 0, was -1", id="ligands_top_n"),
        pytest.param({"targets_top_n": -1}, "targets_top_n should be at least 0, was -1", id="targets_top_n"),
    ],
)
@pytest.mark.parametrize("wrapper", ["run_nichenet", "run_nichenet_cluster_de"])
def test_run_nichenet_arguments(wrapper, overrides, message):
    network = LigandReceptorNetwork([("L1", "g0"), ("L2", "g1")])
    with pytest.raises(ValueError, match=_match(message)):
        if wrapper == "run_nichenet":
            run_nichenet(_ann(), _predictor(), network, "R", "group", "A", "B", **overrides)
        else:
            run_nichenet_cluster_de(_ann(), _predictor(), network, "R", "S", **overrides)


def test_run_nichenet_lfc_sender_without_condition():
    # the sender S has no cells of B: with get_lfc its log fold changes were -inf, it's rejected before the analysis
    message = "condition_ref should be a condition of the cells of 'S' (in obs['group']), was 'B'"
    with pytest.raises(ValueError, match=_match(message)):
        run_nichenet(
            _ann_sender_one_condition(),
            _predictor(),
            LigandReceptorNetwork([("L1", "g0"), ("L2", "g1")]),
            "R",
            "group",
            "A",
            "B",
            sender_celltypes=["S"],
            get_lfc=True,
        )


def test_run_nichenet_cluster_de_geneset():
    with pytest.raises(ValueError, match=_match("geneset should be 'DE', 'up' or 'down', was all")):
        run_nichenet_cluster_de(
            _ann(), _predictor(), LigandReceptorNetwork([("L1", "g0"), ("L2", "g1")]), "R", "S", geneset="all"
        )
