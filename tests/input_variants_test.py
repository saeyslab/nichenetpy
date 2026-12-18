# type: ignore

"""
Input variants: a function called with an alternative documented input form (another container type, a single str
instead of an Iterable of str, a Colormap instead of its name, X instead of a layer with the same data, ...) gives the
same result as with the input form the other tests use. The ground truth is the result of that tested input form.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from anndata import AnnData
from matplotlib import colormaps
from scipy.sparse import csc_matrix, csr_matrix

from nichenetpy.ann_utils import subset_ann
from nichenetpy.evaluation import EvaluationData, evaluate_single_importances_ligand_prediction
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
    dcg_at_k,
    ndcg_at_k,
    precision_at_k,
)
from nichenetpy.model_construction import construct_model_from_source_weights
from nichenetpy.network import LigandReceptorNetwork, Network, WeightedNetwork
from nichenetpy.normalization import scale_quantile, scale_quantile_adapted, scaling_zscore
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.utils import (
    read_csv_cols,
    read_csv_rows,
    read_list_from_csv,
    read_matrix_from_csv,
    read_network_file,
    subset_matrix,
)
from nichenetpy.visualization import create_radar_plot, heatmap_1d, heatmap_2d
from nichenetpy.wilcoxon import wilcoxon_rank_sum_test
from nichenetpy.wrappers import generate_info_tables, run_nichenet, run_nichenet_cluster_de


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _ann(categorical=False):
    # 6 cells of the cell types A, B and C (two conditions each) x 4 genes, the same data in X and the "data" layer
    celltypes = ["A", "A", "B", "B", "C", "C"]
    obs = pd.DataFrame(
        {
            "celltype": pd.Categorical(celltypes, categories=["C", "B", "A"]) if categorical else celltypes,
            "condition": ["x", "y", "x", "y", "x", "y"],
        },
        index=[f"cell{i}" for i in range(6)],
    )
    mat = np.array(
        [
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 1.0, 1.0, 0.0],
            [3.0, 1.0, 0.0, 0.0],
            [2.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 4.0, 2.0],
            [0.0, 2.0, 3.0, 0.0],
        ]
    )
    ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=["g0", "g1", "g2", "g3"]))
    ann.layers["data"] = mat.copy()
    ann.layers["counts"] = mat.copy()
    return ann


def _assert_ann_equal(result, expected):
    pd.testing.assert_frame_equal(result.obs, expected.obs)
    assert result.var_names.tolist() == expected.var_names.tolist()
    # the named layers (X is the layer None)
    layers = sorted(key for key in expected.layers.keys() if key is not None)
    assert sorted(key for key in result.layers.keys() if key is not None) == layers
    for layer in layers:
        np.testing.assert_array_equal(_dense(result.layers[layer]), _dense(expected.layers[layer]))
    if expected.X is None:
        assert result.X is None
    else:
        np.testing.assert_array_equal(_dense(result.X), _dense(expected.X))


def _dense(mat):
    return mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)


# EvaluationData: a DataFrame, an ItemsView or an Iterable of dicts instead of a dict of settings

SETTINGS = {
    "s1": {"name": "s1", "from": "L1", "response": {"g1": True, "g2": False}},
    "s2": {"name": "s2", "from": ["L1", "L2"], "response": {"g1": False, "g2": True}},
}


def _evaluation_data_variants():
    return [
        ("DataFrame", lambda: EvaluationData(pd.DataFrame(list(SETTINGS.values())))),
        ("ItemsView of a dict", lambda: EvaluationData(SETTINGS.items())),
        ("ItemsView of an EvaluationData", lambda: EvaluationData(EvaluationData(SETTINGS).items())),
        ("list of dicts", lambda: EvaluationData(list(SETTINGS.values()))),
        ("generator of dicts", lambda: EvaluationData(setting for setting in SETTINGS.values())),
    ]


@pytest.mark.parametrize(
    ("name", "create"), _evaluation_data_variants(), ids=[name for name, _ in _evaluation_data_variants()]
)
def test_evaluation_data_variants_same_as_dict(name, create):
    expected = EvaluationData(SETTINGS)
    result = create()
    assert list(result.keys()) == list(expected.keys())
    assert [dict(item) for item in result.values()] == [dict(item) for item in expected.values()]
    assert result.get_ligands() == expected.get_ligands()
    assert result.get_ligands(combination=False) == expected.get_ligands(combination=False)
    pd.testing.assert_frame_equal(result.to_dataframe(), expected.to_dataframe())


# Network and LigandReceptorNetwork: a DataFrame with "from" and "to" columns instead of a list of (from, to) tuples

LINKS = [("B", "R1"), ("A", "R2"), ("B", "R3"), ("A", "R2")]


@pytest.mark.parametrize("network_class", [Network, LigandReceptorNetwork], ids=["Network", "LigandReceptorNetwork"])
def test_network_from_dataframe_same_as_list(network_class):
    expected = network_class(LINKS)
    result = network_class(pd.DataFrame(LINKS, columns=["from", "to"]))
    assert list(result) == list(expected)
    assert str(result) == str(expected)
    assert dict(result.item_iter()) == dict(expected.item_iter())
    pd.testing.assert_frame_equal(result.to_dataframe(), expected.to_dataframe())
    if network_class is LigandReceptorNetwork:
        assert result.get_ligands() == expected.get_ligands()
        assert result.get_receptors() == expected.get_receptors()


WEIGHTED_LINKS = [("B", "R1", 0.5), ("A", "R2", 1.0), ("B", "R3", 0.25)]


@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "int64", "Float64", "Int64", "object"], ids=lambda dtype: f"weight-{dtype}"
)
def test_weighted_network_from_dataframe_same_as_list(dtype):
    # every weight column of ints or floats, also the nullable pandas dtypes without missing values and an object
    # column, gives the links of the list (0.5 and 0.25 are exact in float32; int weights for the int dtypes)
    links = [(f, t, int(w * 4)) for f, t, w in WEIGHTED_LINKS] if "int" in dtype.lower() else WEIGHTED_LINKS
    df = pd.DataFrame(links, columns=["from", "to", "weight"]).astype({"weight": dtype})
    result = WeightedNetwork(df)
    assert list(result) == list(WeightedNetwork(links))
    # the weights are Python numbers (not numpy or pandas scalars)
    assert all(type(w) in (int, float) for _, _, w in result)


# get_expressed_genes: an Iterable of cell types instead of a single str, X instead of a layer, a sparse layer


# the containers that the variants put the values in (a generator is created in each test, so it isn't exhausted)
CONTAINERS = [tuple, set, np.array, pd.Index, lambda values: (value for value in values)]
CONTAINER_IDS = ["tuple", "set", "ndarray", "Index", "generator"]


@pytest.mark.parametrize("container", [list, *CONTAINERS], ids=["list", *CONTAINER_IDS])
def test_get_expressed_genes_iterable_of_one_celltype_same_as_str(container):
    expected = get_expressed_genes("A", _ann(), pct=0.5)
    assert get_expressed_genes(container(["A"]), _ann(), pct=0.5) == expected


@pytest.mark.parametrize("container", CONTAINERS, ids=CONTAINER_IDS)
def test_get_expressed_genes_celltypes_same_as_list(container):
    expected = get_expressed_genes(["A", "C"], _ann(), pct=0.5)
    assert get_expressed_genes(container(["A", "C"]), _ann(), pct=0.5) == expected


def test_get_expressed_genes_numpy_str_same_as_str():
    # a numpy str (an element of a numpy array of cell types) is a single cell type
    assert get_expressed_genes(np.str_("A"), _ann(), pct=0.5) == get_expressed_genes("A", _ann(), pct=0.5)


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8], ids=["int64", "int32", "uint8"])
def test_int_layer_same_as_float(dtype):
    # counts stored as integers give the same results as the same counts as floats (bool, int and float elements are
    # accepted, see nichenetpy.typing.validate_matrix_type)
    ann = _ann()
    ann.layers["int"] = ann.layers["counts"].astype(dtype)
    assert get_expressed_genes("B", ann, pct=0.5, layer="int") == get_expressed_genes("B", ann, pct=0.5, layer="counts")
    pd.testing.assert_frame_equal(
        wilcoxon_rank_sum_test(ann, "celltype", as_dataframe=True, layer="int"),
        wilcoxon_rank_sum_test(ann, "celltype", as_dataframe=True, layer="counts"),
    )
    pd.testing.assert_frame_equal(
        average_expression(ann, "celltype", layer="int"), average_expression(ann, "celltype", layer="counts")
    )


def test_bool_layer_same_as_0_1_floats():
    ann = _ann()
    ann.layers["bool"] = ann.layers["counts"] > 0
    ann.layers["binary"] = (ann.layers["counts"] > 0).astype(np.float64)
    assert get_expressed_genes("B", ann, pct=0.5, layer="bool") == get_expressed_genes(
        "B", ann, pct=0.5, layer="binary"
    )
    pd.testing.assert_frame_equal(
        wilcoxon_rank_sum_test(ann, "celltype", as_dataframe=True, layer="bool"),
        wilcoxon_rank_sum_test(ann, "celltype", as_dataframe=True, layer="binary"),
    )


def test_get_expressed_genes_x_same_as_layer():
    expected = get_expressed_genes(["A", "B"], _ann(), pct=0.5, layer="data")
    assert get_expressed_genes(["A", "B"], _ann(), pct=0.5, layer=None) == expected


@pytest.mark.parametrize("matrix_type", [csr_matrix, csc_matrix])
def test_get_expressed_genes_sparse_same_as_dense(matrix_type):
    expected = get_expressed_genes("B", _ann(), pct=0.5)
    ann = _ann()
    ann.layers["data"] = matrix_type(ann.layers["data"])
    ann.X = matrix_type(ann.X)
    assert get_expressed_genes("B", ann, pct=0.5) == expected
    assert get_expressed_genes("B", ann, pct=0.5, layer=None) == expected


# get_weighted_ligand_receptor_links: ligands and receptors as another Iterable than a list

LR_LINKS = [("L1", "R1"), ("L1", "R2"), ("L2", "R2"), ("L3", "R3")]
LR_SIG = [("L1", "R1", 0.5), ("L1", "R2", 0.25), ("L2", "R2", 1.0), ("L3", "R3", 0.75), ("L1", "S1", 0.1)]


@pytest.mark.parametrize(
    "container",
    [tuple, set, frozenset, np.array, pd.Index, lambda genes: (gene for gene in genes)],
    ids=["tuple", "set", "frozenset", "ndarray", "Index", "generator"],
)
def test_get_weighted_ligand_receptor_links_same_as_lists(container):
    lr_network = LigandReceptorNetwork(LR_LINKS)
    lr_sig = WeightedNetwork(LR_SIG)
    expected = get_weighted_ligand_receptor_links(["L1", "L2"], ["R1", "R2", "R3"], lr_network, lr_sig)
    result = get_weighted_ligand_receptor_links(
        container(["L1", "L2"]), container(["R1", "R2", "R3"]), lr_network, lr_sig
    )
    assert len(list(expected)) > 0
    assert sorted(result) == sorted(expected)


# get_lfc_celltype: features as another Iterable than a list


@pytest.mark.parametrize(
    "container",
    [tuple, np.array, pd.Index, lambda genes: (gene for gene in genes)],
    ids=["tuple", "ndarray", "Index", "generator"],
)
def test_get_lfc_celltype_features_same_as_list(container):
    expected = get_lfc_celltype(_ann(), "A", "condition", "x", "y", "data", features=["g2", "g0"])
    result = get_lfc_celltype(_ann(), "A", "condition", "x", "y", "data", features=container(["g2", "g0"]))
    assert result[0] == expected[0] == ["g2", "g0"]
    assert result[1] == pytest.approx(expected[1])


def test_get_lfc_celltype_numpy_str_same_as_str():
    # a numpy str (an element of a numpy array of cell types) is a cell type
    expected = get_lfc_celltype(_ann(), "A", "condition", "x", "y", "data")
    result = get_lfc_celltype(_ann(), np.str_("A"), "condition", "x", "y", "data")
    assert result[0] == expected[0]
    assert result[1] == pytest.approx(expected[1])


# subset_ann: a single value instead of a list, genes as another Iterable than a list, subset_X=False


@pytest.mark.parametrize("categorical", [False, True], ids=["object column", "categorical column"])
def test_subset_ann_single_val_same_as_list(categorical):
    expected = subset_ann(_ann(categorical), val=["B"], val_col="celltype")
    _assert_ann_equal(subset_ann(_ann(categorical), val="B", val_col="celltype"), expected)


@pytest.mark.parametrize("container", CONTAINERS, ids=CONTAINER_IDS)
@pytest.mark.parametrize("categorical", [False, True], ids=["object column", "categorical column"])
def test_subset_ann_vals_same_as_list(container, categorical):
    expected = subset_ann(_ann(categorical), val=["A", "C"], val_col="celltype")
    _assert_ann_equal(subset_ann(_ann(categorical), val=container(["A", "C"]), val_col="celltype"), expected)


@pytest.mark.parametrize(
    "genes",
    [("g2", "g0"), np.array(["g2", "g0"]), pd.Index(["g2", "g0"])],
    ids=["tuple", "ndarray", "Index"],
)
def test_subset_ann_genes_same_as_list(genes):
    expected = subset_ann(_ann(), val="A", genes=["g2", "g0"])
    result = subset_ann(_ann(), val="A", genes=genes)
    assert result.var_names.tolist() == ["g2", "g0"]
    _assert_ann_equal(result, expected)


def test_subset_ann_genes_set_same_as_sorted_list():
    # a set of genes has no order: the genes are sorted
    expected = subset_ann(_ann(), genes=["g0", "g2", "g3"])
    _assert_ann_equal(subset_ann(_ann(), genes={"g3", "g0", "g2"}), expected)


@pytest.mark.parametrize("genes", [None, ["g3", "g1"]], ids=["all genes", "selected genes"])
def test_subset_ann_without_x_same_layers(genes):
    # subset_X=False: the same layers, but no X
    expected = subset_ann(_ann(), val=["A", "B"], genes=genes)
    result = subset_ann(_ann(), val=["A", "B"], genes=genes, subset_X=False)
    assert result.X is None
    expected.X = None
    _assert_ann_equal(result, expected)


# GeneAliasInfo and GeneInfo: read from a file instead of a dict / list, other Iterables of gene symbols

ALIASES = {"alias1": ("SYM1", 1), "alias2": ("SYM2", 2), "alias3": ("SYM1", 3)}
HUMAN_MOUSE = [("A", "a1"), ("A", "a2"), ("B", "b"), ("NA", "x"), ("C", "NA")]


def test_gene_alias_info_file_same_as_dict(tmp_path):
    # the columns symbol, entrez, alias (quoted strings, as written by R's write.csv)
    filename = tmp_path / "alias.csv"
    lines = ['"symbol","entrez","alias"'] + [
        f'"{symbol}",{entrez},"{alias}"' for alias, (symbol, entrez) in ALIASES.items()
    ]
    filename.write_text("\n".join(lines) + "\n")
    expected = GeneAliasInfo(ALIASES)
    result = GeneAliasInfo(str(filename))
    assert str(result) == str(expected)
    genes = ["alias1", "alias2", "alias3", "other"]
    assert result.alias_to_symbol(genes) == expected.alias_to_symbol(genes)


@pytest.mark.parametrize(
    "container",
    [tuple, np.array, pd.Index, pd.Series, lambda genes: (gene for gene in genes)],
    ids=["tuple", "ndarray", "Index", "Series", "generator"],
)
def test_alias_to_symbol_same_as_list(container):
    # alias3 maps to the same symbol as alias1, so both keep their alias
    genes = ["alias1", "alias2", "alias3", "other"]
    expected = GeneAliasInfo(ALIASES).alias_to_symbol(genes)
    assert expected == ["alias1", "SYM2", "alias3", "other"]
    assert GeneAliasInfo(ALIASES).alias_to_symbol(container(genes)) == expected


def test_alias_to_symbol_ann_same_as_list():
    # an AnnData object: its var_names and var["gene"] are converted as a list of the same genes
    genes = ["alias1", "alias2", "other"]
    expected = GeneAliasInfo(ALIASES).alias_to_symbol(genes)
    ann = AnnData(np.zeros((2, 3)), var=pd.DataFrame({"gene": genes}, index=genes))
    assert GeneAliasInfo(ALIASES).alias_to_symbol(ann) is None
    assert ann.var_names.tolist() == expected
    assert ann.var["gene"].tolist() == expected


def _quoted(symbol):
    # a missing symbol is an unquoted NA
    return symbol if symbol == "NA" else f'"{symbol}"'


def test_gene_info_file_same_as_list(tmp_path):
    # the columns symbol, entrez, entrez_mouse, symbol_mouse (quoted strings, as written by R's write.csv)
    filename = tmp_path / "geneinfo.csv"
    lines = ['"symbol","entrez","entrez_mouse","symbol_mouse"'] + [
        f"{_quoted(human)},{i},{i + 100},{_quoted(mouse)}" for i, (human, mouse) in enumerate(HUMAN_MOUSE)
    ]
    filename.write_text("\n".join(lines) + "\n")
    _assert_gene_info_equal(GeneInfo(str(filename)), GeneInfo(HUMAN_MOUSE))


def test_gene_info_generator_same_as_list():
    _assert_gene_info_equal(GeneInfo(pair for pair in HUMAN_MOUSE), GeneInfo(HUMAN_MOUSE))


def _assert_gene_info_equal(result, expected):
    human = ["A", "B", "C", "NA", "unknown"]
    mouse = ["a1", "a2", "b", "x", "NA", "unknown"]
    assert list(result.convert_human_to_mouse_symbols(human)) == list(expected.convert_human_to_mouse_symbols(human))
    assert list(result.convert_mouse_to_human_symbols(mouse)) == list(expected.convert_mouse_to_human_symbols(mouse))
    for gene in human + mouse:
        assert (gene in result) == (gene in expected)


@pytest.mark.parametrize(
    "container",
    [tuple, np.array, pd.Index, lambda genes: (gene for gene in genes)],
    ids=["tuple", "ndarray", "Index", "generator"],
)
def test_convert_symbols_same_as_list(container):
    info = GeneInfo(HUMAN_MOUSE)
    human = ["B", "A", "unknown"]
    mouse = ["b", "a2", "unknown"]
    expected_mouse = list(info.convert_human_to_mouse_symbols(human))
    expected_human = list(info.convert_mouse_to_human_symbols(mouse))
    assert list(info.convert_human_to_mouse_symbols(container(human))) == expected_mouse
    assert list(info.convert_mouse_to_human_symbols(container(mouse))) == expected_human


# LigandActivityPredictor: the row and column names as a tuple, numpy array or pandas Index instead of a list

GENES = ["g0", "g1", "g2", "g3", "g4"]
LIGANDS = ["L1", "L2", "L3"]
LIGAND_TARGET = np.asfortranarray([[0.1, 0.5, 0.2], [0.4, 0.2, 0.9], [0.3, 0.9, 0.1], [0.8, 0.1, 0.4], [0.2, 0.6, 0.7]])


@pytest.mark.parametrize("container", [tuple, np.array, pd.Index], ids=["tuple", "ndarray", "Index"])
def test_predictor_names_same_as_list(container):
    expected = LigandActivityPredictor(LIGAND_TARGET, GENES, LIGANDS)
    result = LigandActivityPredictor(LIGAND_TARGET, container(GENES), container(LIGANDS))
    assert result.row_names == expected.row_names
    assert result.col_names == expected.col_names
    # Python str names (not numpy str)
    assert {type(name) for name in result.row_names + result.col_names} == {str}
    kwargs = {"geneset": {"g1", "g3"}, "background_expressed_genes": set(GENES), "potential_ligands": LIGANDS}
    assert result.predict_ligand_activities(**kwargs) == expected.predict_ligand_activities(**kwargs)


# metrics: the metrics as another Iterable than a list, prediction and response as a tuple or numpy array

RESPONSE = [1, 0, 1, 0, 0, 1, 0]
PREDICTION = [0.9, 0.8, 0.3, 0.3, 0.1, 0.6, 0.2]
METRICS = ["aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg"]


@pytest.mark.parametrize(
    "container",
    [tuple, set, frozenset, dict.fromkeys, lambda metrics: (metric for metric in metrics)],
    ids=["tuple", "set", "frozenset", "dict", "generator"],
)
def test_calculate_evaluation_metrics_metrics_same_as_list(container):
    expected = calculate_evaluation_metrics(PREDICTION, RESPONSE, METRICS)
    result = calculate_evaluation_metrics(PREDICTION, RESPONSE, container(METRICS))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("container", [tuple, np.array], ids=["tuple", "ndarray"])
def test_calculate_evaluation_metrics_vectors_same_as_lists(container):
    expected = calculate_evaluation_metrics(PREDICTION, RESPONSE, METRICS)
    result = calculate_evaluation_metrics(container(PREDICTION), container(RESPONSE), METRICS)
    assert result == pytest.approx(expected)


def _metric_calls():
    # (name, function of (response, prediction))
    ranking = np.argsort(-np.asarray(PREDICTION), kind="stable").tolist()
    return [
        ("calculate_aupr", lambda response, prediction: calculate_aupr(response, prediction)),
        ("calculate_auroc", lambda response, prediction: calculate_auroc(response, prediction)),
        ("average_precision_at_k", lambda response, prediction: average_precision_at_k(response, prediction, 4)),
        ("ndcg_at_k", lambda response, prediction: ndcg_at_k(response, prediction, 4)),
        # the ranking (indices of the genes from the highest to the lowest prediction) in the container of prediction
        (
            "precision_at_k",
            lambda response, prediction: precision_at_k(_like(prediction, ranking), response, 3),
        ),
        ("dcg_at_k", lambda response, prediction: dcg_at_k(_like(prediction, ranking), response, 3)),
    ]


def _like(template, values):
    if isinstance(template, np.ndarray):
        return np.array(values)
    return type(template)(values)


@pytest.mark.parametrize("container", [tuple, np.array], ids=["tuple", "ndarray"])
@pytest.mark.parametrize(("name", "call"), _metric_calls(), ids=[name for name, _ in _metric_calls()])
def test_metric_vectors_same_as_lists(name, call, container):
    expected = call(RESPONSE, PREDICTION)
    assert call(container(RESPONSE), container(PREDICTION)) == pytest.approx(expected)


# subset_matrix: the indices as a tuple, range, numpy array or pandas Index instead of a list

MATRIX = np.arange(20, dtype=float).reshape(4, 5)


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix, csc_matrix], ids=["ndarray", "csr", "csc"])
@pytest.mark.parametrize(
    ("rows", "cols"),
    [
        ((3, 1), (4, 0, 2)),
        (np.array([3, 1]), np.array([4, 0, 2])),
        (pd.Index([3, 1]), pd.Index([4, 0, 2])),
        (range(3, 0, -2), range(4, -1, -2)),
    ],
    ids=["tuple", "ndarray", "Index", "range"],
)
def test_subset_matrix_indices_same_as_lists(matrix_type, rows, cols):
    # range(4, -1, -2) is 4, 2, 0: the reference uses the same indices as a list
    expected = subset_matrix(matrix_type(MATRIX), rows=list(rows), cols=list(cols))
    result = subset_matrix(matrix_type(MATRIX), rows=rows, cols=cols)
    assert type(result) is type(expected)
    np.testing.assert_array_equal(_dense(result), _dense(expected))


@pytest.mark.parametrize("matrix_type", [np.asarray, csr_matrix, csc_matrix], ids=["ndarray", "csr", "csc"])
@pytest.mark.parametrize("container", [tuple, np.array, pd.Index], ids=["tuple", "ndarray", "Index"])
def test_subset_matrix_mask_same_as_list(matrix_type, container):
    rows = [True, False, True, True]
    cols = [False, True, False, True, True]
    expected = subset_matrix(matrix_type(MATRIX), rows=rows, cols=cols)
    result = subset_matrix(matrix_type(MATRIX), rows=container(rows), cols=container(cols))
    np.testing.assert_array_equal(_dense(result), _dense(expected))


# scale_quantile, scale_quantile_adapted and scaling_zscore: a tuple, numpy array or pandas Series instead of a list

VALUES = [0.1, 0.25, 0.3, 0.5, 0.75, 0.9, 1.2]


@pytest.mark.parametrize("container", [tuple, np.array, pd.Series], ids=["tuple", "ndarray", "Series"])
@pytest.mark.parametrize(
    "function",
    [
        lambda data: scale_quantile(data, 0.2),
        lambda data: scale_quantile_adapted(data, 0.2),
        lambda data: np.asarray(scaling_zscore(data), dtype=float),
    ],
    ids=["scale_quantile", "scale_quantile_adapted", "scaling_zscore"],
)
def test_normalization_vector_same_as_list(function, container):
    expected = function(VALUES)
    np.testing.assert_allclose(function(container(VALUES)), expected)


@pytest.mark.parametrize("by_row", [False, True])
@pytest.mark.parametrize(
    "container",
    [np.array, lambda rows: tuple(tuple(row) for row in rows), lambda rows: [np.array(row) for row in rows]],
    ids=["2d ndarray", "tuple of tuples", "list of ndarrays"],
)
def test_scale_quantile_matrix_same_as_list_of_lists(container, by_row):
    rows = [[0.1, 2.0, 0.3], [0.4, 0.5, 6.0], [7.0, 0.8, 0.9], [1.0, 1.5, 0.2]]
    expected = scale_quantile(rows, 0.2, by_row=by_row)
    np.testing.assert_allclose(scale_quantile(container(rows), 0.2, by_row=by_row), expected)


# construct_model_from_source_weights: the source weights as a DataFrame instead of a dict


def test_model_from_source_weights_dataframe_same_as_dict():
    lr = pd.DataFrame({"from": ["A", "B"], "to": ["R1", "R2"], "source": ["lr_a", "lr_b"]})
    sig = pd.DataFrame({"from": ["R1", "R2", "R1"], "to": ["T1", "T2", "T2"], "source": ["sig", "sig", "sig"]})
    gr = pd.DataFrame({"from": ["T1", "T2", "T2"], "to": ["G1", "G2", "G1"], "source": ["gr", "gr", "gr"]})
    weights = {"lr_a": 1.0, "lr_b": 0.5, "sig": 0.8, "gr": 1.0}
    kwargs = {"lr_sig_hub": 0.25, "gr_hub": 0.5, "ltf_cutoff": 0, "damping_factor": 0.5}
    expected = construct_model_from_source_weights(weights, lr_network=lr, gr_network=gr, sig_network=sig, **kwargs)
    weights_df = pd.DataFrame({"source": list(weights.keys()), "weight": list(weights.values())})
    result = construct_model_from_source_weights(weights_df, lr_network=lr, gr_network=gr, sig_network=sig, **kwargs)
    assert list(result) == list(expected)
    for key in ("ligand-target matrix", "ltf matrix", "grn matrix"):
        mat, rows, cols = result[key]
        expected_mat, expected_rows, expected_cols = expected[key]
        assert (list(rows), list(cols)) == (list(expected_rows), list(expected_cols))
        np.testing.assert_allclose(_dense(mat), _dense(expected_mat))
    for name in list(expected["weighted networks"]):
        pd.testing.assert_frame_equal(result["weighted networks"][name], expected["weighted networks"][name])


# visualization: a Colormap instead of the name of a color map, a numpy array instead of a list of rows


def _mesh_colors(ax):
    ax.figure.canvas.draw()
    return np.asarray(ax.collections[0].get_facecolors())


@pytest.mark.parametrize("cmap", ["Blues", "viridis"])
def test_heatmap_1d_colormap_same_as_name(cmap):
    fig, ax = heatmap_1d([3.0, 1.0, 2.0], ["a", "b", "c"], cmap=cmap)
    expected = _mesh_colors(ax)
    fig, ax = heatmap_1d([3.0, 1.0, 2.0], ["a", "b", "c"], cmap=colormaps[cmap])
    np.testing.assert_array_equal(_mesh_colors(ax), expected)
    assert ax.collections[0].get_cmap().name == cmap


@pytest.mark.parametrize(
    "mat", [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[1.0], [4.0]]], ids=["two-dimensional", "single column"]
)
def test_heatmap_2d_colormap_same_as_name(mat):
    xlabels = [f"x{i}" for i in range(len(mat[0]))]
    fig, ax = heatmap_2d(mat, xlabels, ["y1", "y2"], cmap="Reds")
    expected = _mesh_colors(ax)
    fig, ax = heatmap_2d(mat, xlabels, ["y1", "y2"], cmap=colormaps["Reds"])
    np.testing.assert_array_equal(_mesh_colors(ax), expected)


def _radar_colors(ax):
    return [line.get_color() for line in ax.lines], [patch.get_facecolor() for patch in ax.patches]


def test_create_radar_plot_colormap_same_as_name():
    data = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    fig, ax = create_radar_plot(data, ["a", "b", "c"], cmap="viridis")
    expected = _radar_colors(ax)
    fig, ax = create_radar_plot(data, ["a", "b", "c"], cmap=colormaps["viridis"])
    assert _radar_colors(ax) == expected


def test_create_radar_plot_ndarray_same_as_list():
    data = [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]]
    fig, ax = create_radar_plot(data, ["a", "b", "c"])
    expected = [line.get_data()[1].tolist() for line in ax.lines]
    expected_ticks = list(ax.get_yticks())
    fig, ax = create_radar_plot(np.array(data), ["a", "b", "c"])
    assert [line.get_data()[1].tolist() for line in ax.lines] == expected
    assert list(ax.get_yticks()) == expected_ticks


# run_nichenet: sender_celltypes as a single str or another Iterable than a list; ligands that aren't in the
# ligand-target matrix are left out with a warning


def _nichenet_inputs():
    # receiver R: 10 cells of the condition "case" and 10 of "ctrl", the targets t0, t1 and t2 are up in "case"; the
    # senders S1 (expresses L1 and L3) and S2 (expresses L2 and L3) have both conditions
    rng = np.random.default_rng(0)
    genes = ["L1", "L2", "L3", "R1", "R2", "t0", "t1", "t2", "t3", "t4"]
    n_receiver, n_sender = 20, 6
    celltypes = ["R"] * n_receiver + ["S1"] * n_sender + ["S2"] * n_sender
    conditions = (["case", "ctrl"] * ((n_receiver + 2 * n_sender) // 2))[: len(celltypes)]
    mat = np.zeros((len(celltypes), len(genes)))
    receiver = np.arange(n_receiver)
    case = receiver[np.array(conditions[:n_receiver]) == "case"]
    ctrl = receiver[np.array(conditions[:n_receiver]) == "ctrl"]
    # receptors in all receiver cells, the targets t0-t2 high in case, t3 and t4 similar in both conditions
    mat[np.ix_(receiver, [3, 4])] = rng.uniform(1, 2, (n_receiver, 2))
    mat[np.ix_(case, [5, 6, 7])] = rng.uniform(2, 3, (len(case), 3))
    mat[np.ix_(ctrl, [5, 6, 7])] = rng.uniform(0, 0.1, (len(ctrl), 3))
    mat[np.ix_(receiver, [8, 9])] = rng.uniform(1, 2, (n_receiver, 2))
    s1 = np.arange(n_receiver, n_receiver + n_sender)
    s2 = np.arange(n_receiver + n_sender, n_receiver + 2 * n_sender)
    mat[np.ix_(s1, [0, 2])] = rng.uniform(1, 3, (n_sender, 2))
    mat[np.ix_(s2, [1, 2])] = rng.uniform(1, 3, (n_sender, 2))
    obs = pd.DataFrame(
        {"celltype": celltypes, "condition": conditions}, index=[f"cell{i}" for i in range(len(celltypes))]
    )
    ann = AnnData(X=mat.copy(), obs=obs, var=pd.DataFrame(index=genes))
    ann.layers["data"] = mat.copy()
    ligand_target = np.asfortranarray(rng.uniform(0, 1, (len(genes), 3)))
    predictor = LigandActivityPredictor(ligand_target, genes, ["L1", "L2", "L3"])
    links = [("L1", "R1"), ("L2", "R2"), ("L3", "R1")]
    lr_sig = WeightedNetwork([("L1", "R1", 0.5), ("L2", "R2", 0.8), ("L3", "R1", 0.3)])
    return ann, predictor, links, lr_sig


def _run_nichenet(sender_celltypes, extra_links=()):
    ann, predictor, links, lr_sig = _nichenet_inputs()
    return run_nichenet(
        ann,
        predictor,
        LigandReceptorNetwork(links + list(extra_links)),
        "R",
        "condition",
        "case",
        "ctrl",
        sender_celltypes=sender_celltypes,
        lr_sig=lr_sig,
        get_ltl=True,
        get_lfc=True,
        get_prioritization_table=sender_celltypes is not None,
    )


def _assert_nichenet_output_equal(result, expected):
    assert list(result) == list(expected)
    for key in list(expected):
        if isinstance(expected[key], WeightedNetwork):
            assert list(result[key]) == list(expected[key])
        elif isinstance(expected[key], AnnData):
            _assert_ann_equal(result[key], expected[key])
        elif isinstance(expected[key], pd.DataFrame):
            pd.testing.assert_frame_equal(result[key], expected[key])
        else:
            assert result[key] == expected[key], key


def test_run_nichenet_inputs_give_a_sender_focused_result():
    # the inputs give a gene set of interest, ligand activities and a prioritization table to compare
    output = _run_nichenet(["S1", "S2"])
    assert output["geneset_oi"] == {"t0", "t1", "t2"}
    assert output["best_upstream_ligands_focused"] != []
    assert output["expressed_ligands"] == {"L1", "L2", "L3"}
    assert len(output["prioritization_table"]) > 0


def test_run_nichenet_single_sender_str_same_as_list():
    _assert_nichenet_output_equal(_run_nichenet("S1"), _run_nichenet(["S1"]))


@pytest.mark.parametrize(
    "container",
    [tuple, np.array, pd.Index, lambda values: (value for value in values)],
    ids=["tuple", "ndarray", "Index", "generator"],
)
def test_run_nichenet_senders_same_as_list(container):
    _assert_nichenet_output_equal(_run_nichenet(container(["S1", "S2"])), _run_nichenet(["S1", "S2"]))


@pytest.mark.parametrize("arg", ["receiver", "condition_col", "condition_oi", "condition_ref"])
def test_run_nichenet_numpy_str_same_as_str(arg):
    # a numpy str (e.g. an element of a numpy array of cell types or conditions) is a str
    args = {"receiver": "R", "condition_col": "condition", "condition_oi": "case", "condition_ref": "ctrl"}
    results = []
    for value in (args[arg], np.str_(args[arg])):
        ann, predictor, links, lr_sig = _nichenet_inputs()
        kwargs = {**args, arg: value}
        results.append(
            run_nichenet(
                ann,
                predictor,
                LigandReceptorNetwork(links),
                sender_celltypes=["S1"],
                lr_sig=lr_sig,
                get_lfc=True,
                **kwargs,
            )
        )
    _assert_nichenet_output_equal(results[1], results[0])


@pytest.mark.parametrize("arg", ["ligands_top_n", "targets_top_n"])
def test_run_nichenet_numpy_int_same_as_int(arg):
    # a numpy integer (e.g. an element of a numpy array) is an int; 2 keeps fewer than all 3 ligands and 5 targets
    results = []
    for value in (2, np.int64(2)):
        ann, predictor, links, lr_sig = _nichenet_inputs()
        results.append(
            run_nichenet(
                ann,
                predictor,
                LigandReceptorNetwork(links),
                "R",
                "condition",
                "case",
                "ctrl",
                sender_celltypes=["S1", "S2"],
                lr_sig=lr_sig,
                get_ltl=True,
                **{arg: value},
            )
        )
    _assert_nichenet_output_equal(results[1], results[0])


def _run_nichenet_cluster_de(sender_celltypes, **kwargs):
    # the receiver cells split in two clusters by condition: R_case (affected) and R_ctrl (reference)
    ann, predictor, links, _ = _nichenet_inputs()
    celltypes = ann.obs["celltype"].tolist()
    conditions = ann.obs["condition"].tolist()
    ann.obs["celltype"] = [f"R_{c}" if t == "R" else t for t, c in zip(celltypes, conditions, strict=True)]
    return run_nichenet_cluster_de(
        ann, predictor, LigandReceptorNetwork(links), "R_case", "R_ctrl", sender_celltypes=sender_celltypes, **kwargs
    )


@pytest.mark.parametrize("arg", ["ligands_top_n", "targets_top_n"])
def test_run_nichenet_cluster_de_numpy_int_same_as_int(arg):
    expected = _run_nichenet_cluster_de(["S1", "S2"], **{arg: 2})
    _assert_nichenet_output_equal(_run_nichenet_cluster_de(["S1", "S2"], **{arg: np.int64(2)}), expected)


@pytest.mark.parametrize("wrapper", ["run_nichenet", "run_nichenet_cluster_de"])
def test_run_nichenet_top_n_zero(wrapper):
    # 0 is a valid top n: no best upstream ligands (ligands_top_n) or no ligand-target links (targets_top_n), while
    # the ligand activities are computed as usual
    if wrapper == "run_nichenet":

        def run(**kwargs):
            ann, predictor, links, lr_sig = _nichenet_inputs()
            return run_nichenet(
                ann,
                predictor,
                LigandReceptorNetwork(links),
                "R",
                "condition",
                "case",
                "ctrl",
                sender_celltypes=["S1", "S2"],
                lr_sig=lr_sig,
                get_ltl=True,
                **kwargs,
            )
    else:

        def run(**kwargs):
            return _run_nichenet_cluster_de(["S1", "S2"], **kwargs)

    no_ligands = run(ligands_top_n=0)
    assert no_ligands["best_upstream_ligands"] == []
    assert no_ligands.get("best_upstream_ligands_focused", []) == []
    assert len(list(no_ligands["active_ligand_target_links"])) == 0
    no_targets = run(targets_top_n=0)
    assert len(no_targets["best_upstream_ligands"]) == 3
    assert len(list(no_targets["active_ligand_target_links"])) == 0


@pytest.mark.parametrize("container", [tuple, np.array, pd.Index], ids=["tuple", "ndarray", "Index"])
def test_run_nichenet_cluster_de_senders_same_as_list(container):
    expected = _run_nichenet_cluster_de(["S1", "S2"])
    assert len(expected["best_upstream_ligands"]) > 0
    _assert_nichenet_output_equal(_run_nichenet_cluster_de(container(["S1", "S2"])), expected)


def test_run_nichenet_cluster_de_without_senders():
    # sender_celltypes=None: all genes of the data and the model count as expressed by the senders; S1 and S2 express
    # all ligands, so the result is the same as with both senders, except for the expressed sender genes
    ann, predictor, _, _ = _nichenet_inputs()
    expected = _run_nichenet_cluster_de(["S1", "S2"])
    result = _run_nichenet_cluster_de(None)
    assert result["expressed_genes_sender"] == set(ann.var_names) | predictor.get_genes() | predictor.get_ligands()
    assert len(expected["best_upstream_ligands"]) > 0
    del result["expressed_genes_sender"], expected["expressed_genes_sender"]
    _assert_nichenet_output_equal(result, expected)


def test_generate_info_tables_keeps_group_metrics():
    # ann (including ann.uns) is not changed: a group_metrics result of the caller is kept
    ann, _, links, _ = _nichenet_inputs()
    previous = pd.DataFrame({"gene": ["x"]})
    ann.uns["group_metrics"] = previous
    tables = generate_info_tables(
        ann,
        "celltype",
        ["S1", "S2"],
        ["R"],
        LigandReceptorNetwork(links),
        "condition",
        "case",
        "ctrl",
        case_control=True,
    )
    assert "lr_condition_de" in tables
    assert ann.uns["group_metrics"] is previous


@pytest.mark.parametrize("features", [None, ["t1", "t0", "R1"]], ids=["all_genes", "features"])
def test_get_lfc_celltype_scanpy_same_as_rank_genes_groups(features):
    # scanpy_lfc=True: the genes and log fold changes of scanpy.tl.rank_genes_groups (wilcoxon) on the cells of the cell
    # type (and the genes of features), in its order
    ann, _, _, _ = _nichenet_inputs()
    receiver = ann[ann.obs["celltype"] == "R"]
    receiver = receiver[:, features].copy() if features is not None else receiver.copy()
    sc.tl.rank_genes_groups(
        receiver, groupby="condition", method="wilcoxon", layer="data", groups=["case"], reference="ctrl"
    )
    expected = receiver.uns["rank_genes_groups"]
    genes, lfc = get_lfc_celltype(ann, "R", "condition", "case", "ctrl", "data", features=features, scanpy_lfc=True)
    assert genes == expected["names"]["case"].tolist()
    np.testing.assert_array_equal(lfc, expected["logfoldchanges"]["case"])
    assert sorted(genes) == sorted(ann.var_names if features is None else features)


@pytest.mark.parametrize("senders", [None, ["S1", "S2"]], ids=["sender-agnostic", "sender-focused"])
def test_run_nichenet_ligand_not_in_model_left_out_with_warning(senders):
    # L4 binds an expressed receptor but isn't in the ligand-target matrix (nor in the data): it is left out, the
    # result is the one without L4
    expected = _run_nichenet(senders)
    with pytest.warns(UserWarning, match=r"1 potential ligands are not in the ligand-target matrix.*'L4'"):
        result = _run_nichenet(senders, extra_links=[("L4", "R2")])
    _assert_nichenet_output_equal(result, expected)


# evaluation metrics as a set: the same result as the metrics in sorted order


def test_evaluate_single_importances_metrics_set_same_as_sorted_list():
    importances = pd.DataFrame(
        {
            "setting": ["s1"] * 4,
            "test_ligand": ["L1", "L2", "L3", "L4"],
            "true_ligand": ["L1"] * 4,
            "aupr": [0.9, 0.2, 0.4, 0.1],
            "auroc": [0.8, 0.5, 0.3, 0.6],
        }
    )
    expected = evaluate_single_importances_ligand_prediction(
        importances, "s1", ligand_evaluation_metrics=["aupr", "auroc"], target_evaluation_metrics=["aupr", "auroc"]
    )
    for metrics in ({"auroc", "aupr"}, frozenset({"auroc", "aupr"})):
        result = evaluate_single_importances_ligand_prediction(
            importances, "s1", ligand_evaluation_metrics=["aupr", "auroc"], target_evaluation_metrics=metrics
        )
        pd.testing.assert_frame_equal(result, expected)


# file names as a pathlib.Path (an os.PathLike) instead of a str


def _same_result(tmp_path, write, read, name):
    # written with a Path and with a str, read back with the other: the same content
    path = tmp_path / name
    write(path)
    from_path = read(str(path))
    other = tmp_path / ("str_" + name)
    write(str(other))
    from_str = read(other)
    return from_path, from_str


def test_ligand_target_matrix_path_same_as_str(tmp_path):
    mat = np.array([[0.1, 0.2], [0.3, 0.4]])
    a, b = _same_result(
        tmp_path,
        lambda f: write_ligand_target_matrix(f, mat=mat, row_names=["g0", "g1"], col_names=["L1", "L2"]),
        read_ligand_target_matrix,
        "ltm.bin",
    )
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:] == (["g0", "g1"], ["L1", "L2"])


@pytest.mark.parametrize(("matrix_type", "read"), [(csc_matrix, read_csc_matrix), (csr_matrix, read_csr_matrix)])
def test_sparse_matrix_path_same_as_str(tmp_path, matrix_type, read):
    mat = matrix_type(np.array([[0.0, 1.5], [2.0, 0.0]]))
    a, b = _same_result(tmp_path, lambda f: write_sparse_matrix(f, mat, ["g0", "g1"], ["c0", "c1"]), read, "sparse.bin")
    np.testing.assert_array_equal(a[0].toarray(), b[0].toarray())
    assert a[1:] == b[1:]


@pytest.mark.parametrize(
    ("write", "read", "links"),
    [
        (write_network, read_network, [("L1", "R1"), ("L2", "R2")]),
        (write_weighted_network, read_weighted_network, [("L1", "R1", 0.5), ("L2", "R2", 1.0)]),
    ],
    ids=["network", "weighted_network"],
)
def test_network_file_path_same_as_str(tmp_path, write, read, links):
    a, b = _same_result(tmp_path, lambda f: write(f, links), read, "network.bin")
    assert sorted(a) == sorted(b) == sorted(links)


@pytest.mark.parametrize(
    ("network_class", "write", "links"),
    [
        (Network, write_network, [("L1", "R1"), ("L2", "R2")]),
        (LigandReceptorNetwork, write_network, [("L1", "R1"), ("L2", "R2")]),
        (WeightedNetwork, write_weighted_network, [("L1", "R1", 0.5), ("L2", "R2", 1.0)]),
    ],
)
def test_network_class_filename_path_same_as_str(tmp_path, network_class, write, links):
    path = tmp_path / "network.bin"
    write(path, links)
    assert list(network_class(filename=path)) == list(network_class(filename=str(path))) == links


def test_csv_readers_path_same_as_str(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text('"",c0,c1\n"g0",1,2\n"g1",3,4\n')
    a, b = read_matrix_from_csv(path), read_matrix_from_csv(str(path))
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]
    assert read_csv_rows(path) == read_csv_rows(str(path))
    assert read_csv_cols(path) == read_csv_cols(str(path))
    lst = tmp_path / "list.csv"
    lst.write_text('"x"\n"g0"\n"g1"\n')
    assert read_list_from_csv(lst) == read_list_from_csv(str(lst))


@pytest.mark.parametrize("name", ["network.csv", "network.pkl"])
def test_read_network_file_path_same_as_str(tmp_path, name):
    path = tmp_path / name
    df = pd.DataFrame({"from": ["L1", "L2"], "to": ["R1", "R2"]})
    if name.endswith(".csv"):
        df.to_csv(path, index=False)
    else:
        df.to_pickle(path)
    pd.testing.assert_frame_equal(read_network_file(path), read_network_file(str(path)))


def test_gene_info_files_path_same_as_str(tmp_path):
    alias = tmp_path / "alias.csv"
    alias.write_text('"symbol","entrez","alias"\n"SYM1",1,"alias1"\n"SYM2",2,"alias2"\n')
    assert str(GeneAliasInfo(alias)) == str(GeneAliasInfo(str(alias)))
    info = tmp_path / "geneinfo.csv"
    info.write_text('"symbol","entrez","entrez_mouse","symbol_mouse"\n"A1BG","1","117586","A1bg"\n')
    genes = ["A1BG", "OTHER"]
    from_path = list(GeneInfo(info).convert_human_to_mouse_symbols(genes))
    assert from_path == list(GeneInfo(str(info)).convert_human_to_mouse_symbols(genes))
    assert from_path[0] == "A1bg"
