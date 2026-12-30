# type: ignore

"""
Argument type checks of the public functions in all modules of nichenetpy except visualization and wrappers.

Each case calls a function with valid tiny arguments, except for one argument that gets a value of a wrong type. The
expected outcome is the documented TypeError, with a message that names that argument ("<arg> should ..."; a few
messages have another wording, their case gives the expected message).
"""

import re

import anndata
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from scipy.sparse import csc_array

from nichenetpy.ann_utils import subset_ann
from nichenetpy.evaluation import (
    EvaluationData,
    evaluate_single_importances_ligand_prediction,
    get_single_ligand_importances,
)
from nichenetpy.extraction import (
    average_expression,
    get_expressed_genes,
    get_lfc_celltype,
    get_weighted_ligand_receptor_links,
)
from nichenetpy.gene_symbol import GeneAliasInfo, GeneInfo
from nichenetpy.io import (
    read_csc_matrix,
    read_csr_matrix,
    read_ligand_target_matrix,
    read_network,
    read_weighted_network,
    write_ligand_target_matrix,
    write_network,
    write_sparse_matrix,
    write_weighted_network,
)
from nichenetpy.metrics import (
    average_precision_at_k,
    calculate_aupr,
    calculate_auroc,
    calculate_evaluation_metrics,
    calculate_prediction_evaluation_metrics,
    dcg_at_k,
    gene_expression_pct,
    group_metrics,
    log_fold_change,
    ndcg_at_k,
    precision_at_k,
)
from nichenetpy.model_construction import (
    apply_hub_correction,
    construct_ligand_target_matrix,
    construct_ligand_tf_matrix,
    construct_tf_target_matrix,
    construct_weighted_networks,
)
from nichenetpy.network import LigandReceptorNetwork, Network, WeightedNetwork
from nichenetpy.normalization import (
    relative_counts,
    scale_quantile,
    scale_quantile_adapted,
    scaling_modified_zscore,
)
from nichenetpy.parameter_optimization import compute_evaluation_scores, construct_and_evaluate, evaluate_model
from nichenetpy.prediction import LigandActivityPredictor, assess_rf_class_probabilities
from nichenetpy.prioritization import calculate_de, generate_prioritization_table, get_avg_exp, process_table_to_ic
from nichenetpy.utils import (
    combine_dicts,
    decomplexify,
    df_grouped_apply,
    get_ties,
    ligand_activities_df,
    rank_genes_groups_to_dataframe,
    read_csv_cols,
    read_csv_rows,
    read_list_from_csv,
    read_matrix_from_csv,
    read_network_file,
    subset_matrix,
)
from nichenetpy.wilcoxon import wilcoxon_rank_sum_test, wilcoxon_rank_sum_test_with_correlation


def _case(arg, value, match=None, id=None):
    # a parametrize case: the argument, its wrongly typed value and the expected message (by default "<arg> should")
    return pytest.param(
        arg, value, rf"^{re.escape(arg)} should" if match is None else match, id=arg if id is None else id
    )


def _check(func, valid, arg, value, match):
    # the valid arguments with one argument replaced by a wrongly typed value
    kwargs = dict(valid)
    kwargs[arg] = value
    with pytest.raises(TypeError, match=match):
        func(**kwargs)


# valid tiny arguments shared by several functions


def _ann(x=True):
    # 4 cells (2 of cell type A, 2 of B; conditions c and d in both), 3 genes; without X if x is False
    obs = pd.DataFrame(
        {"celltype": ["A", "A", "B", "B"], "condition": ["c", "d", "c", "d"]},
        index=[f"cell{i}" for i in range(4)],
    )
    mat = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [3.0, 1.0, 0.0], [2.0, 0.0, 1.0]])
    ann = AnnData(X=mat.copy() if x else None, obs=obs, var=pd.DataFrame(index=["g0", "g1", "g2"]))
    ann.layers["data"] = np.log1p(mat)
    ann.layers["counts"] = mat.copy()
    return ann


def _predictor():
    # 3 genes x 2 ligands, column-major
    return LigandActivityPredictor(
        np.asfortranarray([[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]), ["g0", "g1", "g2"], ["L1", "L2"]
    )


def _settings():
    return [
        {"name": "s1", "from": "L1", "response": {"g0": 1, "g1": 0, "g2": 1}},
        {"name": "s2", "from": "L2", "response": {"g0": 0, "g1": 1, "g2": 1}},
    ]


def _weighted_networks():
    return {
        "lr_sig": pd.DataFrame({"from": ["L1", "R1"], "to": ["R1", "T1"], "weight": [1.0, 1.0]}),
        "gr": pd.DataFrame({"from": ["T1", "T1", "L1"], "to": ["G1", "G2", "G2"], "weight": [1.0, 0.5, 0.3]}),
    }


def _source_network(links):
    return pd.DataFrame(links, columns=["from", "to", "source"])


def _not_a_collection():
    # an iterator is an Iterable but not a Collection
    return iter(["g0", "g1"])


# nichenetpy.ann_utils


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        _case("val", 1.5),
        _case("genes", 5),
        _case("layers", 5),
        _case("val_col", 5),
    ],
)
def test_subset_ann(arg, value, match):
    valid = {"ann": _ann(), "val": "A", "genes": ["g0"], "layers": ["data"], "val_col": "celltype"}
    _check(subset_ann, valid, arg, value, match)


# nichenetpy.evaluation


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("obj", 5),
        # a dict of data elements: str keys and dict values
        _case("obj", {1: _settings()[0]}, match=r"^the key of a data element should", id="obj-key"),
        _case("obj", {"s1": [("from", "L1")]}, match=r"^a data element should", id="obj-element"),
    ],
)
def test_evaluation_data(arg, value, match):
    _check(EvaluationData, {"obj": _settings()}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("item", [("name", "s3")]),
        # the ligand of the item (under ligand_name) should be a gene
        _case("item", {"name": "s3", "from": 1.5, "response": {"g0": 1}}, match=r"^'from' should", id="item-ligand"),
    ],
)
def test_evaluation_data_add(arg, value, match):
    _check(EvaluationData(_settings()).add, {"item": {"name": "s3", "from": "L1", "response": {}}}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("combination", 1)])
def test_evaluation_data_get_ligands(arg, value, match):
    _check(EvaluationData(_settings()).get_ligands, {"combination": True}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("predictor", np.zeros((3, 2)))])
def test_evaluation_data_get_applicable_evaluation_datasets(arg, value, match):
    # a generator: the TypeError is raised when the iteration starts
    def first(**kwargs):
        return next(EvaluationData(_settings()).get_applicable_evaluation_datasets(**kwargs))

    _check(first, {"predictor": _predictor(), "combination": True}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("predictor", np.zeros((3, 2))),
        _case("evaluation_data", 5),
        _case("all_ligands", 5),
        _case("target_evaluation_metrics", 5),
    ],
)
def test_get_single_ligand_importances(arg, value, match):
    valid = {
        "predictor": _predictor(),
        "evaluation_data": _settings(),
        "all_ligands": ["L1", "L2"],
        "target_evaluation_metrics": ["aupr", "auroc"],
    }
    _check(get_single_ligand_importances, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("importances", {"setting": ["s1"]}),
        _case("group", 5),
        _case("ligand_evaluation_metrics", 5),
        _case("target_evaluation_metrics", 5),
    ],
)
def test_evaluate_single_importances_ligand_prediction(arg, value, match):
    valid = {
        "importances": get_single_ligand_importances(_predictor(), _settings(), ["L1", "L2"], ["aupr", "auroc"]),
        "group": "s1",
        "ligand_evaluation_metrics": ["aupr", "auroc"],
        "target_evaluation_metrics": ["aupr", "auroc"],
    }
    _check(evaluate_single_importances_ligand_prediction, valid, arg, value, match)


# nichenetpy.extraction


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("celltype", 5),
        _case("ann", np.zeros((4, 3))),
        # layer is None: the expression values are taken from X
        _case("ann", _ann(x=False), match=r"^ann\.X should", id="ann.X"),
        _case("pct", "0.1"),
        _case("pct", True, id="pct-bool"),
        _case("pct", 1j, id="pct-complex"),
        _case("celltype_col", 5),
        _case("layer", 5),
    ],
)
def test_get_expressed_genes(arg, value, match):
    valid = {"celltype": "A", "ann": _ann(), "pct": 0.1, "celltype_col": "celltype", "layer": None}
    _check(get_expressed_genes, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("best_upstream_ligands", 5),
        _case("expressed_receptors", 5),
        _case("lr_network", [("L1", "R1")]),
        _case("lr_sig", [("L1", "R1", 1.0)]),
    ],
)
def test_get_weighted_ligand_receptor_links(arg, value, match):
    valid = {
        "best_upstream_ligands": ["L1"],
        "expressed_receptors": ["R1"],
        "lr_network": LigandReceptorNetwork([("L1", "R1")]),
        "lr_sig": WeightedNetwork([("L1", "R1", 1.0)]),
    }
    _check(get_weighted_ligand_receptor_links, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        _case("celltype", 5),
        _case("condition_col", 5),
        _case("condition_oi", 5),
        _case("condition_ref", 5),
        _case("layer", 5),
        _case("celltype_col", 5),
        _case("features", 5),
        _case("scanpy_lfc", 1),
    ],
)
def test_get_lfc_celltype(arg, value, match):
    valid = {
        "ann": _ann(),
        "celltype": "A",
        "condition_col": "condition",
        "condition_oi": "c",
        "condition_ref": "d",
        "layer": "data",
        "celltype_col": "celltype",
        "features": ["g0", "g1"],
        "scanpy_lfc": False,
    }
    _check(get_lfc_celltype, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        _case("groupby", 5),
        _case("keys", 5),
        _case("layer", 5),
        _case("norm_f", 5),
    ],
)
def test_average_expression(arg, value, match):
    valid = {"ann": _ann(), "groupby": "celltype", "keys": ["A", "B"], "layer": "counts", "norm_f": np.log1p}
    _check(average_expression, valid, arg, value, match)


def _lazy_ann(tmp_path):
    # an AnnData read lazily (anndata >= 0.12, needs xarray and dask): its obs is an xarray Dataset2D, not a DataFrame
    pytest.importorskip("xarray")
    pytest.importorskip("dask")
    read_lazy = getattr(anndata.experimental, "read_lazy", None)
    if read_lazy is None:
        pytest.skip("anndata.experimental.read_lazy needs anndata >= 0.12")
    filename = tmp_path / "lazy.h5ad"
    _ann().write_h5ad(filename)
    return read_lazy(filename)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(lambda ann: subset_ann(ann, val="A"), id="subset_ann"),
        pytest.param(lambda ann: get_expressed_genes("A", ann), id="get_expressed_genes"),
        pytest.param(lambda ann: get_lfc_celltype(ann, "A", "condition", "c", "d", "data"), id="get_lfc_celltype"),
        pytest.param(lambda ann: average_expression(ann, "celltype"), id="average_expression"),
    ],
)
def test_lazy_ann_obs(tmp_path, call):
    with pytest.raises(TypeError, match=r"^ann.obs should be of type pandas.DataFrame"):
        call(_lazy_ann(tmp_path))


# nichenetpy.gene_symbol


@pytest.mark.parametrize(("arg", "value", "match"), [_case("arg", 5)])
def test_gene_alias_info(arg, value, match):
    _check(GeneAliasInfo, {"arg": {"TNFA": ("TNF", 7124)}}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("arg", 5)])
def test_gene_info(arg, value, match):
    _check(GeneInfo, {"arg": [("TNF", "Tnf")]}, arg, value, match)


@pytest.mark.parametrize("method", ["convert_human_to_mouse_symbols", "convert_mouse_to_human_symbols"])
@pytest.mark.parametrize(("arg", "value", "match"), [_case("symbols", 5)])
def test_gene_info_convert(method, arg, value, match):
    _check(getattr(GeneInfo([("TNF", "Tnf")]), method), {"symbols": ["TNF", "Tnf"]}, arg, value, match)


# nichenetpy.io


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("filename", None),
        _case("predictor", np.zeros((2, 2))),
        _case("mat", [[0.1, 0.2], [0.3, 0.4]]),
        _case("row_names", {"g0", "g1"}),
        _case("col_names", {"L1", "L2"}),
        # the file format stores gene symbols
        _case("row_names", [0, 1], match=r"^row_names should contain only gene symbols \(str\)", id="row_names-int"),
        _case(
            "predictor",
            LigandActivityPredictor(np.array([[0.1, 0.2], [0.3, 0.4]]), [0, 1], [2, 3]),
            match=r"^predictor\.row_names should contain only gene symbols \(str\)",
            id="predictor-int-names",
        ),
        _case("column_major", 1),
    ],
)
def test_write_ligand_target_matrix(tmp_path, arg, value, match):
    valid = {
        "filename": str(tmp_path / "ltm.bin"),
        "predictor": None,
        "mat": np.array([[0.1, 0.2], [0.3, 0.4]]),
        "row_names": ["g0", "g1"],
        "col_names": ["L1", "L2"],
        "column_major": True,
    }
    _check(write_ligand_target_matrix, valid, arg, value, match)


def test_write_ligand_target_matrix_int_filename(tmp_path):
    # open() would take an int as the descriptor of an open file: the TypeError comes before anything is written
    path = tmp_path / "other.bin"
    with open(path, "wb") as other:
        with pytest.raises(TypeError, match=r"^filename should have type str"):
            write_ligand_target_matrix(
                other.fileno(), mat=np.array([[0.1, 0.2]]), row_names=["g0"], col_names=["L1", "L2"]
            )
        assert not other.closed
        other.write(b"still open")
    assert path.read_bytes() == b"still open"


@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5), _case("column_major", 1)])
def test_read_ligand_target_matrix(tmp_path, arg, value, match):
    filename = str(tmp_path / "ltm.bin")
    write_ligand_target_matrix(filename, mat=np.array([[0.1, 0.2]]), row_names=["g0"], col_names=["L1", "L2"])
    _check(read_ligand_target_matrix, {"filename": filename, "column_major": True}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("filename", 5),
        _case("mat", np.array([[0.0, 1.0], [2.0, 0.0]])),
        _case("row_names", {"g0", "g1"}),
        _case("col_names", {"L1", "L2"}),
        _case("col_names", [0, 1], match=r"^col_names should contain only gene symbols \(str\)", id="col_names-int"),
    ],
)
def test_write_sparse_matrix(tmp_path, arg, value, match):
    valid = {
        "filename": str(tmp_path / "sparse.bin"),
        "mat": csc_array(np.array([[0.0, 1.0], [2.0, 0.0]])),
        "row_names": ["g0", "g1"],
        "col_names": ["L1", "L2"],
    }
    _check(write_sparse_matrix, valid, arg, value, match)


@pytest.mark.parametrize(
    ("func", "sparse_format"), [(read_csc_matrix, "csc"), (read_csr_matrix, "csr")], ids=["csc", "csr"]
)
@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5), _case("sparse_array", 1)])
def test_read_sparse_matrix(tmp_path, func, sparse_format, arg, value, match):
    filename = str(tmp_path / "sparse.bin")
    mat = csc_array(np.array([[0.0, 1.0], [2.0, 0.0]]))
    write_sparse_matrix(filename, mat if sparse_format == "csc" else mat.tocsr(), ["g0", "g1"], ["L1", "L2"])
    _check(func, {"filename": filename, "sparse_array": True}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("filename", 5),
        _case("mapping", 5),
        _case("mapping", [(0, 1)], match=r"^mapping should contain only gene symbols \(str\)", id="mapping-int"),
    ],
)
def test_write_network(tmp_path, arg, value, match):
    _check(write_network, {"filename": str(tmp_path / "net.bin"), "mapping": [("L1", "R1")]}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("filename", 5),
        _case("mapping", 5),
        _case("mapping", [(0, 1, 0.5)], match=r"^mapping should contain only gene symbols \(str\)", id="mapping-int"),
    ],
)
def test_write_weighted_network(tmp_path, arg, value, match):
    valid = {"filename": str(tmp_path / "wnet.bin"), "mapping": [("L1", "R1", 0.5)]}
    _check(write_weighted_network, valid, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5)])
def test_read_network(tmp_path, arg, value, match):
    filename = str(tmp_path / "net.bin")
    write_network(filename, [("L1", "R1")])
    _check(read_network, {"filename": filename}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5)])
def test_read_weighted_network(tmp_path, arg, value, match):
    filename = str(tmp_path / "wnet.bin")
    write_weighted_network(filename, [("L1", "R1", 0.5)])
    _check(read_weighted_network, {"filename": filename}, arg, value, match)


# nichenetpy.metrics


@pytest.mark.parametrize("func", [calculate_aupr, calculate_auroc], ids=["aupr", "auroc"])
@pytest.mark.parametrize(("arg", "value", "match"), [_case("response", 5), _case("prediction", 5)])
def test_calculate_aupr_auroc(func, arg, value, match):
    _check(func, {"response": [1.0, 0.0, 1.0], "prediction": [0.9, 0.2, 0.5]}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("prediction", 5), _case("response", 5), _case("metrics", 5)])
def test_calculate_evaluation_metrics(arg, value, match):
    valid = {"prediction": [0.9, 0.2, 0.5], "response": [1.0, 0.0, 1.0], "metrics": ["aupr", "auroc"]}
    _check(calculate_evaluation_metrics, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [_case("ranking", 5), _case("response", 5), _case("k", 1.0), _case("k", True, id="k-bool")],
)
@pytest.mark.parametrize("func", [dcg_at_k, precision_at_k], ids=["dcg", "precision"])
def test_ranking_at_k(func, arg, value, match):
    _check(func, {"ranking": [1, 0, 2], "response": [1.0, 0.0, 1.0], "k": 1}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [_case("response", 5), _case("prediction", 5), _case("k", 1.0), _case("k", True, id="k-bool")],
)
@pytest.mark.parametrize("func", [average_precision_at_k, ndcg_at_k], ids=["average_precision", "ndcg"])
def test_prediction_at_k(func, arg, value, match):
    _check(func, {"response": [1.0, 0.0, 1.0], "prediction": [0.9, 0.2, 0.5], "k": 1}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("prediction", 5), _case("response", 5)])
def test_calculate_prediction_evaluation_metrics(arg, value, match):
    valid = {"prediction": [0.9, 0.2, 0.5], "response": [1.0, 0.0, 1.0]}
    _check(calculate_prediction_evaluation_metrics, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("mat1", [[1.0, 0.0]]),
        _case("mat2", [[0.0, 2.0]]),
        _case("denormalize", 5),
        _case("pseudocount", "1"),
        _case("pseudocount", True, id="pseudocount-bool"),
        _case("pseudocount", 1j, id="pseudocount-complex"),
    ],
)
def test_log_fold_change(arg, value, match):
    valid = {
        "mat1": np.array([[1.0, 0.0], [2.0, 1.0]]),
        "mat2": np.array([[0.0, 2.0], [1.0, 1.0]]),
        "denormalize": np.expm1,
        "pseudocount": 1,
    }
    _check(log_fold_change, valid, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("mat", [[1.0, 0.0], [0.0, 2.0]])])
def test_gene_expression_pct(arg, value, match):
    _check(gene_expression_pct, {"mat": np.array([[1.0, 0.0], [0.0, 2.0]])}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        _case("groupby", 5),
        _case("group_oi", 5),
        _case("group_ref", 5),
        _case("layer", 5),
        _case("lfc_pseudocount", "1"),
        _case("lfc_pseudocount", True, id="lfc_pseudocount-bool"),
        _case("lfc_pseudocount", 1j, id="lfc_pseudocount-complex"),
        _case("tie_correction", 1),
        _case("features", 5),
        _case("min_abs_lfc", "0"),
        _case("min_abs_lfc", True, id="min_abs_lfc-bool"),
        _case("min_abs_lfc", 1j, id="min_abs_lfc-complex"),
        _case("min_pct", "0"),
        _case("min_pct", True, id="min_pct-bool"),
        _case("min_pct", 1j, id="min_pct-complex"),
        _case("pval_thresh", "0.01"),
        _case("pval_thresh", True, id="pval_thresh-bool"),
        _case("pval_thresh", 1j, id="pval_thresh-complex"),
        _case("lfc_denormalize", 5),
    ],
)
def test_group_metrics(arg, value, match):
    valid = {
        "ann": _ann(),
        "groupby": "celltype",
        "group_oi": "A",
        "group_ref": "B",
        "layer": "data",
        "lfc_pseudocount": 1,
        "tie_correction": True,
        "features": ["g0", "g1"],
        "min_abs_lfc": 0,
        "min_pct": 0,
        "pval_thresh": 0.5,
        "lfc_denormalize": np.expm1,
    }
    _check(group_metrics, valid, arg, value, match)


# nichenetpy.model_construction


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        # lr_network and source_weights: see model_construction_options_test.py
        _case("sig_network", {"from": ["R1"]}),
        _case("gr_network", {"from": ["T1"]}),
        _case("n_output_networks", 2.0),
    ],
)
def test_construct_weighted_networks(arg, value, match):
    valid = {
        "lr_network": _source_network([("L1", "R1", "lr_src")]),
        "sig_network": _source_network([("R1", "T1", "sig_src")]),
        "gr_network": _source_network([("T1", "G1", "gr_src")]),
        "source_weights": {"lr_src": 1.0, "sig_src": 1.0, "gr_src": 1.0},
        "n_output_networks": 2,
    }
    _check(construct_weighted_networks, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("df", {"to": ["G1"]}),
        _case("hub", "0.5"),
        _case("hub", True, id="hub-bool"),
        _case("hub", 1j, id="hub-complex"),
    ],
)
def test_apply_hub_correction(arg, value, match):
    valid = {"df": _weighted_networks()["gr"], "hub": 0.5}
    _check(apply_hub_correction, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("weighted_networks", [("L1", "T1", 1.0)]),
        _case("ligands", 5),
        # a ligand (combination) should be an Iterable of genes
        _case(
            "ligands",
            [5],
            match=r"^ligands should have type Iterable\[Iterable\[gene_t\]\], contained 5",
            id="ligands-element",
        ),
        _case("ligands", [[1.5]], match=r"^ligand should", id="ligands-gene"),
        _case("ltf_cutoff", "0.5"),
        _case("ltf_cutoff", True, id="ltf_cutoff-bool"),
        _case("ltf_cutoff", 1j, id="ltf_cutoff-complex"),
        _case("algorithm", 5),
        _case("damping_factor", "0.5"),
        _case("damping_factor", True, id="damping_factor-bool"),
        _case("damping_factor", 1j, id="damping_factor-complex"),
        _case("column_major", 1),
        _case("split_ppr", 1),
        _case("ppr_implementation", 5),
    ],
)
def test_construct_ligand_tf_matrix(arg, value, match):
    valid = {
        "weighted_networks": _weighted_networks(),
        "ligands": [["L1"]],
        "ltf_cutoff": 0.5,
        "algorithm": "PPR",
        "damping_factor": 0.5,
        "column_major": False,
        "split_ppr": False,
        "ppr_implementation": "nichenetr",
    }
    _check(construct_ligand_tf_matrix, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("weighted_networks", [("T1", "G1", 1.0)]),
        _case("standalone_output", 1),
        _case("column_major", 1),
    ],
)
def test_construct_tf_target_matrix(arg, value, match):
    valid = {"weighted_networks": _weighted_networks(), "standalone_output": False, "column_major": False}
    _check(construct_tf_target_matrix, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("weighted_networks", [("L1", "T1", 1.0)]),
        _case("lr_network", {"from": ["L1"], "to": ["R1"]}),
        _case("ligands", 5),
        _case("ltf_cutoff", "0.5"),
        _case("ltf_cutoff", True, id="ltf_cutoff-bool"),
        _case("ltf_cutoff", 1j, id="ltf_cutoff-complex"),
        _case("algorithm", 5),
        _case("damping_factor", "0.5"),
        _case("damping_factor", True, id="damping_factor-bool"),
        _case("damping_factor", 1j, id="damping_factor-complex"),
        _case("secondary_targets", 1),
        _case("ligands_as_cols", 1),
        _case("remove_direct_links", 5),
        _case("split_direct", 5),
        _case("direct_coef", "0"),
        _case("direct_coef", True, id="direct_coef-bool"),
        _case("direct_coef", 1j, id="direct_coef-complex"),
        _case("ppr_implementation", 5),
    ],
)
def test_construct_ligand_target_matrix(arg, value, match):
    valid = {
        "weighted_networks": _weighted_networks(),
        "lr_network": pd.DataFrame({"from": ["L1"], "to": ["R1"]}),
        "ligands": ["L1"],
        "ltf_cutoff": 0.5,
        "algorithm": "PPR",
        "damping_factor": 0.5,
        "secondary_targets": False,
        "ligands_as_cols": True,
        "remove_direct_links": "no",
        "split_direct": "no",
        "direct_coef": 0,
        "ppr_implementation": "nichenetr",
    }
    _check(construct_ligand_target_matrix, valid, arg, value, match)


# nichenetpy.network


@pytest.mark.parametrize("network_type", [Network, LigandReceptorNetwork, WeightedNetwork])
@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("mapping", (("L1", "R1", 1.0),)),
        _case("mapping", [["L1", "R1", 1.0]], match=r"^the links in mapping should have type tuple", id="mapping-list"),
        _case("mapping", ["L1R1"], match=r"^the links in mapping should have type tuple", id="mapping-str"),
    ],
)
def test_network_mapping(network_type, arg, value, match):
    valid = [("L1", "R1", 1.0)] if network_type is WeightedNetwork else [("L1", "R1")]
    _check(network_type, {"mapping": valid}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("mapping", [("L1", "R1", "1.0")], match=r"^the weights in mapping should have type float", id="str"),
        _case("mapping", [("L1", "R1", True)], match=r"^the weights in mapping should have type float", id="bool"),
        _case("mapping", [("L1", "R1", 1j)], match=r"^the weights in mapping should have type float", id="complex"),
        _case(
            "mapping",
            pd.DataFrame({"from": ["L1"], "to": ["R1"], "weight": ["1.0"]}),
            match=r"^the weights in mapping should have type float",
            id="dataframe-str",
        ),
        _case(
            "mapping",
            pd.DataFrame({"from": ["L1"], "to": ["R1"], "weight": [True]}),
            match=r"^the weights in mapping should have type float",
            id="dataframe-bool",
        ),
        # a numeric column that doesn't hold floats: complex numbers, or a nullable column with a missing value (pd.NA)
        _case(
            "mapping",
            pd.DataFrame({"from": ["L1"], "to": ["R1"], "weight": [1j]}),
            match=r"^the weights in mapping should have type float",
            id="dataframe-complex",
        ),
        _case(
            "mapping",
            pd.DataFrame({"from": ["L1", "L2"], "to": ["R1", "R2"], "weight": pd.array([1.0, None], dtype="Float64")}),
            match=r"^the weights in mapping should have type float",
            id="dataframe-Float64-NA",
        ),
        _case(
            "mapping",
            pd.DataFrame({"from": ["L1", "L2"], "to": ["R1", "R2"], "weight": pd.array([1, None], dtype="Int64")}),
            match=r"^the weights in mapping should have type float",
            id="dataframe-Int64-NA",
        ),
    ],
)
def test_weighted_network_weights(arg, value, match):
    _check(WeightedNetwork, {"mapping": [("L1", "R1", 1.0)]}, arg, value, match)


@pytest.mark.parametrize("network_type", [Network, LigandReceptorNetwork, WeightedNetwork])
@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5)])
def test_network_filename(tmp_path, network_type, arg, value, match):
    # without mapping the network is read from the file
    filename = str(tmp_path / "net.bin")
    if network_type is WeightedNetwork:
        write_weighted_network(filename, [("L1", "R1", 1.0)])
    else:
        write_network(filename, [("L1", "R1")])
    _check(network_type, {"mapping": None, "filename": filename}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("from_to", iter([("L1", "R1")]))])
def test_network_subset(arg, value, match):
    _check(Network([("L1", "R1"), ("L2", "R2")]).subset, {"from_to": {("L1", "R1")}}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("fr", iter(["L1"])), _case("to", iter(["R1"]))])
def test_network_subset_sep(arg, value, match):
    _check(Network([("L1", "R1"), ("L2", "R2")]).subset_sep, {"fr": {"L1"}, "to": {"R1"}}, arg, value, match)


# nichenetpy.normalization


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("data", [[1.0, 2.0], [3.0, 0.0]]),
        _case("scale_factor", "10000"),
        _case("scale_factor", True, id="scale_factor-bool"),
        _case("scale_factor", 1j, id="scale_factor-complex"),
    ],
)
def test_relative_counts(arg, value, match):
    _check(relative_counts, {"data": np.array([[1.0, 2.0], [3.0, 0.0]]), "scale_factor": 10000}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("data", {1.0, 2.0, 3.0}),
        _case("cutoff", "0.05"),
        _case("cutoff", True, id="cutoff-bool"),
        _case("cutoff", 1j, id="cutoff-complex"),
        _case("by_row", 1),
    ],
)
def test_scale_quantile(arg, value, match):
    _check(scale_quantile, {"data": [1.0, 2.0, 3.0], "cutoff": 0.05, "by_row": False}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("pseudo_count", "0.001"),
        _case("pseudo_count", True, id="pseudo_count-bool"),
        _case("pseudo_count", 1j, id="pseudo_count-complex"),
    ],
)
def test_scale_quantile_adapted(arg, value, match):
    valid = {"data": [1.0, 2.0, 3.0], "cutoff": 0, "by_row": False, "pseudo_count": 0.001}
    _check(scale_quantile_adapted, valid, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("data", 5), _case("data", "abc", id="data-str")])
def test_scaling_modified_zscore(arg, value, match):
    _check(scaling_modified_zscore, {"data": [1.0, 2.0, 4.0]}, arg, value, match)


# nichenetpy.parameter_optimization


def _evaluation_data():
    return EvaluationData(_settings())


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("predictor", np.zeros((3, 2))),
        _case("evaluation_data", _settings()),
        _case("ligand_evaluation_metrics", 5),
        _case("target_evaluation_metrics", 5),
    ],
)
def test_evaluate_model(arg, value, match):
    valid = {
        "predictor": _predictor(),
        "evaluation_data": _evaluation_data(),
        "ligand_evaluation_metrics": ["aupr", "auroc"],
        "target_evaluation_metrics": ["aupr", "auroc"],
    }
    _check(evaluate_model, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("eval_res", [("performances_target_prediction", None)]),
        _case("ligands", 5),
        _case("metric_score_f", 5),
        _case("objective_fs", 5),
    ],
)
def test_compute_evaluation_scores(arg, value, match):
    valid = {
        "eval_res": evaluate_model(_predictor(), _evaluation_data()),
        "ligands": ["L1", "L2"],
        "metric_score_f": None,
        "objective_fs": None,
    }
    _check(compute_evaluation_scores, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"), [_case("ligand_evaluation_metrics", 5), _case("target_evaluation_metrics", 5)]
)
def test_construct_and_evaluate(arg, value, match):
    valid = {
        "source_weights": {"lr_src": 1.0, "sig_src": 1.0, "gr_src": 1.0},
        "lr_sig_hub": 0,
        "gr_hub": 0,
        "ltf_cutoff": 0,
        "damping_factor": 0.5,
        "lr_network": _source_network([("L1", "R1", "lr_src"), ("L2", "R2", "lr_src")]),
        "gr_network": _source_network([("T1", "g0", "gr_src"), ("T1", "g2", "gr_src"), ("T2", "g1", "gr_src")]),
        "sig_network": _source_network([("R1", "T1", "sig_src"), ("R2", "T2", "sig_src")]),
        "evaluation_data": _evaluation_data(),
        # the default metric_score_f needs all metrics
        "ligand_evaluation_metrics": ["aupr", "aupr_corrected", "auroc", "pearson"],
        "target_evaluation_metrics": ["aupr", "aupr_corrected", "auroc", "pearson"],
        "random_state": 0,
    }
    _check(construct_and_evaluate, valid, arg, value, match)


# nichenetpy.prediction


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ligand_target_matrix", [[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]),
        _case("row_names", {"g0", "g1", "g2"}),
        _case("col_names", {"L1", "L2"}),
    ],
)
def test_ligand_activity_predictor(arg, value, match):
    valid = {
        "ligand_target_matrix": np.asfortranarray([[0.1, 0.5], [0.4, 0.2], [0.3, 0.9]]),
        "row_names": ["g0", "g1", "g2"],
        "col_names": ["L1", "L2"],
    }
    _check(LigandActivityPredictor, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ligand", 1.5),
        _case("ligand", (), match=r"^ligand should be a gene or a non-empty tuple of genes", id="ligand-empty"),
    ],
)
def test_ligand2index(arg, value, match):
    _check(_predictor().ligand2index, {"ligand": "L1"}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("index", 1.0)])
def test_get_col(arg, value, match):
    _check(_predictor().get_col, {"index": 1, "is_index": True}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [_case("ligand", 1.5), _case("response", [("g0", 1)]), _case("target_evaluation_metrics", 5)],
)
def test_evaluate_target_prediction(arg, value, match):
    valid = {"ligand": "L1", "response": {"g0": 1, "g1": 0, "g2": 1}, "target_evaluation_metrics": ["aupr"]}
    _check(_predictor().evaluate_target_prediction, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("geneset", _not_a_collection()),
        _case("background_expressed_genes", _not_a_collection()),
        _case("potential_ligands", 5),
        _case("target_evaluation_metrics", 5),
    ],
)
@pytest.mark.filterwarnings("ignore:It is recommended:UserWarning", "ignore:The background set:UserWarning")
def test_predict_ligand_activities(arg, value, match):
    valid = {
        "geneset": {"g0", "g2"},
        "background_expressed_genes": {"g0", "g1", "g2"},
        "potential_ligands": ["L1", "L2"],
        "target_evaluation_metrics": ["aupr", "auroc"],
    }
    _check(_predictor().predict_ligand_activities, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("cells", _not_a_collection()),
        _case("expression_scaled", [[1.0, 0.0, 0.5], [0.0, 1.0, 0.2]]),
        _case("expression_scaled_rows", _not_a_collection()),
        _case("expression_scaled_cols", _not_a_collection()),
        _case("potential_ligands", _not_a_collection()),
        _case("quantile_cutoff", "0.5"),
        _case("quantile_cutoff", True, id="quantile_cutoff-bool"),
        _case("quantile_cutoff", 1j, id="quantile_cutoff-complex"),
        _case("calc_aupr", 1),
        _case("calc_auroc", 1),
        _case("calc_pearson", 1),
    ],
)
def test_predict_single_cell_ligand_activities(arg, value, match):
    valid = {
        "cells": ["cell0", "cell1"],
        "expression_scaled": np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.2]]),
        "expression_scaled_rows": ["cell0", "cell1"],
        "expression_scaled_cols": ["g0", "g1", "g2"],
        "potential_ligands": ["L1", "L2"],
        "quantile_cutoff": 0.5,
        "calc_aupr": True,
        "calc_auroc": True,
        "calc_pearson": True,
    }
    _check(_predictor().predict_single_cell_ligand_activities, valid, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("ligand", 1.5), _case("geneset", 5), _case("n", 2.0)])
def test_get_weighted_ligand_target_links(arg, value, match):
    valid = {"ligand": "L1", "geneset": ["g0", "g2"], "n": 2}
    _check(_predictor().get_weighted_ligand_target_links, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("random_state", 1.5),
        # a bool is not a seed
        _case("random_state", True, id="random_state-bool"),
    ],
)
def test_replace_zero_col_by_noisy_scores(arg, value, match):
    _check(_predictor().replace_zero_col_by_noisy_scores, {"random_state": 0}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("folds", 2.0),
        _case("geneset", _not_a_collection()),
        _case("background_expressed_genes", _not_a_collection()),
        _case("ligands_oi", 5),
        _case("predictor", np.zeros((3, 2))),
        _case("ntrees", 10.0),
        _case("random_state", 1.5),
    ],
)
def test_assess_rf_class_probabilities(arg, value, match):
    # 6 genes: at least 2 (the number of folds) in the gene set and in the background
    predictor = LigandActivityPredictor(
        np.asfortranarray(np.arange(12.0).reshape(6, 2) / 12), [f"g{i}" for i in range(6)], ["L1", "L2"]
    )
    valid = {
        "folds": 2,
        "geneset": {"g0", "g1"},
        "background_expressed_genes": {"g2", "g3", "g4", "g5"},
        "ligands_oi": ["L1", "L2"],
        "predictor": predictor,
        "ntrees": 10,
        "random_state": 0,
    }
    _check(assess_rf_class_probabilities, valid, arg, value, match)


# nichenetpy.prioritization


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        _case("celltype_col", 5),
        _case("condition_oi", 5),
        _case("condition_col", 5),
        _case("layer", 5),
        _case("features", 5),
        _case("min_abs_lfc", "0"),
        _case("min_abs_lfc", True, id="min_abs_lfc-bool"),
        _case("min_abs_lfc", 1j, id="min_abs_lfc-complex"),
        _case("min_pct", "0"),
        _case("min_pct", True, id="min_pct-bool"),
        _case("min_pct", 1j, id="min_pct-complex"),
        _case("pval_thresh", "1"),
        _case("pval_thresh", True, id="pval_thresh-bool"),
        _case("pval_thresh", 1j, id="pval_thresh-complex"),
        _case("use_scanpy", 1),
    ],
)
def test_calculate_de(arg, value, match):
    valid = {
        "ann": _ann(),
        "celltype_col": "celltype",
        "condition_oi": "c",
        "condition_col": "condition",
        "layer": "data",
        "features": ["g0", "g1"],
        "min_abs_lfc": 0,
        "min_pct": 0,
        "pval_thresh": 1,
        "use_scanpy": False,
    }
    _check(calculate_de, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        # features: see iterable_arguments_test.py
        _case("ann", np.zeros((4, 3))),
        _case("celltype_col", 5),
        _case("condition_oi", 5),
        _case("condition_col", 5),
        _case("layer", 5),
        _case("log_normalized", 1),
    ],
)
def test_get_avg_exp(arg, value, match):
    valid = {
        "ann": _ann(),
        "celltype_col": "celltype",
        "condition_oi": "c",
        "condition_col": "condition",
        "layer": "counts",
        "features": ["g0", "g1"],
        "log_normalized": False,
    }
    _check(get_avg_exp, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("tab", {"gene": ["L1"]}),
        _case("table_type", 5),
        _case("lr_network", [("L1", "R1")]),
        _case("senders_oi", _not_a_collection()),
        _case("receivers_oi", _not_a_collection()),
    ],
)
def test_process_table_to_ic(arg, value, match):
    valid = {
        "tab": get_avg_exp(_ann(), "celltype"),
        "table_type": "expression",
        "lr_network": LigandReceptorNetwork([("g0", "g1")]),
        "senders_oi": ["A"],
        "receivers_oi": ["B"],
        "celltype_col": "celltype",
    }
    _check(process_table_to_ic, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("sender_receiver_info", {"sender": ["A"]}),
        _case("sender_receiver_de", {"sender": ["A"]}),
        _case("ligand_activities", 5),
        _case("lr_condition_de", {"sender": ["A"]}),
        _case("prioritizing_weights", [("de_ligand", 1)]),
    ],
)
def test_generate_prioritization_table(arg, value, match):
    # sender A (ligand g0) and receiver B (receptor g1)
    lr_network = LigandReceptorNetwork([("g0", "g1")])
    valid = {
        "sender_receiver_info": process_table_to_ic(
            get_avg_exp(_ann(), "celltype"), "expression", lr_network, ["A"], ["B"]
        ),
        "sender_receiver_de": process_table_to_ic(
            calculate_de(_ann(), "celltype", "c", "condition"), "celltype_DE", lr_network, ["A"], ["B"]
        ),
        "ligand_activities": {"g0": {"aupr_corrected": 0.5}},
        "lr_condition_de": None,
        "prioritizing_weights": None,
    }
    _check(generate_prioritization_table, valid, arg, value, match)


# nichenetpy.utils


@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5)])
def test_read_list_from_csv(tmp_path, arg, value, match):
    filename = tmp_path / "list.csv"
    filename.write_text('"x"\n"g0"\n"g1"\n')
    _check(read_list_from_csv, {"filename": str(filename)}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [_case("filename", 5), _case("extract_row_name", 5), _case("extract_col_name", 5)],
)
def test_read_matrix_from_csv(tmp_path, arg, value, match):
    filename = tmp_path / "matrix.csv"
    filename.write_text('"","L1","L2"\n"g0",0.1,0.2\n"g1",0.3,0.4\n')
    valid = {"filename": str(filename), "extract_row_name": None, "extract_col_name": re.compile(r'"(\w+)"')}
    _check(read_matrix_from_csv, valid, arg, value, match)


@pytest.mark.parametrize("func", [read_csv_rows, read_csv_cols], ids=["rows", "cols"])
@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5), _case("sep", 5)])
def test_read_csv(tmp_path, func, arg, value, match):
    filename = tmp_path / "table.csv"
    filename.write_text("from,to\nL1,R1\n")
    _check(func, {"filename": str(filename), "sep": ","}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("filename", 5), _case("filename", None, id="filename-None")])
def test_read_network_file(arg, value, match):
    _check(read_network_file, {"filename": "network.csv"}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("mat", pd.DataFrame([[1.0, 0.0], [0.0, 2.0]]), match=r"^mat should have type nichenet_matrix"),
        # an object without a shape
        _case("mat", [[1.0, 0.0], [0.0, 2.0]], id="mat-list"),
        _case("rows", {0}),
        _case("cols", {1}),
        # the indices should be integers or booleans
        _case("rows", ["0"], match=r"^rows should be integer indices or a boolean mask", id="rows-str"),
        _case("cols", [0.5], match=r"^cols should be integer indices or a boolean mask", id="cols-float"),
    ],
)
def test_subset_matrix(arg, value, match):
    _check(subset_matrix, {"mat": np.array([[1.0, 0.0], [0.0, 2.0]]), "rows": [0], "cols": [1]}, arg, value, match)


@pytest.mark.parametrize("mat", [None, "not a matrix", [[1.0, 0.0], [0.0, 2.0]]], ids=["None", "str", "list"])
def test_subset_matrix_without_indices(mat):
    # without rows and cols the matrix is returned as is, after the type check
    with pytest.raises(TypeError, match=r"^mat should have type nichenet_matrix"):
        subset_matrix(mat)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("dict1", [("a", 1)]), _case("dict2", [("b", 2)])])
def test_combine_dicts(arg, value, match):
    _check(combine_dicts, {"dict1": {"a": 1}, "dict2": {"b": 2}}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("ligand_activities", 5)])
def test_ligand_activities_df(arg, value, match):
    _check(ligand_activities_df, {"ligand_activities": {"L1": {"aupr": 0.5}}}, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [_case("df", {"group": ["a"]}), _case("groupby", 5), _case("func", 5), _case("dest", 5)],
)
def test_df_grouped_apply(arg, value, match):
    valid = {
        "df": pd.DataFrame({"group": ["a", "a", "b"], "value": [1.0, 2.0, 3.0]}),
        "groupby": "group",
        "func": lambda group: group["value"] / group["value"].max(),
        "dest": "scaled",
    }
    _check(df_grouped_apply, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"), [_case("df", {"ligand": ["A_B"]}), _case("from_col", 5), _case("to_col", 5)]
)
def test_decomplexify(arg, value, match):
    valid = {"df": pd.DataFrame({"ligand": ["A_B"], "receptor": ["C"]}), "from_col": "ligand", "to_col": "receptor"}
    _check(decomplexify, valid, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("ann", np.zeros((4, 3)))])
def test_rank_genes_groups_to_dataframe(arg, value, match):
    # the results of scanpy.tl.rank_genes_groups on the log-normalized data
    ann = _ann()
    ann.X = ann.layers["data"]
    sc.tl.rank_genes_groups(ann, "celltype", pts=True)
    _check(rank_genes_groups_to_dataframe, {"ann": ann, "groupby": "celltype"}, arg, value, match)


@pytest.mark.parametrize(("arg", "value", "match"), [_case("it", 5), _case("key", 5)])
def test_get_ties(arg, value, match):
    _check(get_ties, {"it": [1, 2, 1], "key": abs}, arg, value, match)


# nichenetpy.wilcoxon


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("ann", np.zeros((4, 3))),
        # layer is None: the expression values are taken from X
        _case("ann", _ann(x=False), match=r"^ann\.X should", id="ann.X"),
        _case("groupby", 5),
        _case("as_dataframe", 1),
        _case("tie_correction", 1),
        _case("layer", 5),
        _case("genes", {"g0", "g1"}),
    ],
)
def test_wilcoxon_rank_sum_test(arg, value, match):
    valid = {
        "ann": _ann(),
        "groupby": "celltype",
        "as_dataframe": False,
        "tie_correction": True,
        "layer": None,
        "genes": ["g0", "g1"],
    }
    _check(wilcoxon_rank_sum_test, valid, arg, value, match)


@pytest.mark.parametrize(
    ("arg", "value", "match"),
    [
        _case("index", 5),
        _case("statistics", 5),
        _case("correlation", "0"),
        _case("correlation", True, id="correlation-bool"),
        _case("correlation", 1j, id="correlation-complex"),
        _case("df", "inf"),
        _case("df", True, id="df-bool"),
        _case("df", 1j, id="df-complex"),
    ],
)
def test_wilcoxon_rank_sum_test_with_correlation(arg, value, match):
    valid = {"index": [0, 2], "statistics": [1.0, 0.5, 2.0, 0.1], "correlation": 0.1, "df": np.inf}
    _check(wilcoxon_rank_sum_test_with_correlation, valid, arg, value, match)


# matrices with elements that aren't bool, int or float (nichenetpy.typing.validate_matrix_type)


def _bad_matrix(dtype):
    # the "counts" matrix of _ann with the elements as another dtype
    return _ann().layers["counts"].astype(dtype)


def _ann_bad_x(dtype):
    ann = _ann()
    ann.X = _bad_matrix(dtype)
    return ann


def _ann_bad_layer(dtype):
    ann = _ann()
    ann.layers["bad"] = _bad_matrix(dtype)
    return ann


_good = np.array([[1.0, 0.0], [2.0, 1.0]])
_BAD_MATRIX_CALLS = [
    pytest.param(
        lambda d, tmp: subset_ann(_ann_bad_layer(d), "A", ["g0"], layers=["bad"]), "the layer 'bad'", id="subset_ann"
    ),
    pytest.param(
        lambda d, tmp: get_expressed_genes("A", _ann_bad_layer(d), 0.1, layer="bad"),
        "the selected layer",
        id="get_expressed_genes",
    ),
    pytest.param(
        lambda d, tmp: get_lfc_celltype(_ann_bad_layer(d), "A", "condition", "c", "d", layer="bad"),
        "the layer 'bad'",
        id="get_lfc_celltype",
    ),
    pytest.param(lambda d, tmp: subset_ann(_ann_bad_x(d), "A", ["g0"], layers=[]), "ann.X", id="subset_ann-X"),
    pytest.param(
        lambda d, tmp: average_expression(_ann_bad_layer(d), "celltype", layer="bad"),
        "the selected layer",
        id="average_expression",
    ),
    pytest.param(
        lambda d, tmp: average_expression(_ann(), "celltype", norm_f=lambda m: m.astype(d)),
        "the result of norm_f",
        id="average_expression-norm_f",
    ),
    pytest.param(
        lambda d, tmp: group_metrics(_ann_bad_layer(d), "celltype", "A", "B", layer="bad"),
        "the selected layer",
        id="group_metrics",
    ),
    pytest.param(
        lambda d, tmp: wilcoxon_rank_sum_test(_ann_bad_layer(d), "celltype", layer="bad"),
        "the selected layer",
        id="wilcoxon_rank_sum_test",
    ),
    pytest.param(lambda d, tmp: log_fold_change(_good.astype(d), _good), "mat1", id="log_fold_change-mat1"),
    pytest.param(lambda d, tmp: log_fold_change(_good, _good.astype(d)), "mat2", id="log_fold_change-mat2"),
    pytest.param(
        lambda d, tmp: log_fold_change(_good, _good, denormalize=lambda m: m.astype(d)),
        "the result of denormalize",
        id="log_fold_change-denormalize",
    ),
    pytest.param(lambda d, tmp: relative_counts(_bad_matrix(d)), "data", id="relative_counts"),
    pytest.param(lambda d, tmp: subset_matrix(_bad_matrix(d), rows=[0]), "mat", id="subset_matrix"),
    pytest.param(
        lambda d, tmp: write_ligand_target_matrix(
            str(tmp / "ltm.bin"), mat=_good.astype(d), row_names=["g0", "g1"], col_names=["L1", "L2"]
        ),
        "mat",
        id="write_ligand_target_matrix",
    ),
]


@pytest.mark.parametrize("dtype", [object, str, complex])
@pytest.mark.parametrize(("call", "name"), _BAD_MATRIX_CALLS)
def test_matrix_elements(tmp_path, call, name, dtype):
    with pytest.raises(TypeError, match=rf"^{re.escape(name)} should have bool, int or float elements, had dtype"):
        call(dtype, tmp_path)
