# type: ignore

"""
Small public methods and functions that no other test runs. The expected values follow from the docstrings (computed by
hand on small inputs), or from the equivalence of inputs that contain the same data in another container type.
"""

import pickle
import re

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from numpy.testing import assert_allclose, assert_array_equal
from pandas.testing import assert_frame_equal
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from nichenetpy.ann_utils import prepare_ann
from nichenetpy.evaluation import EvaluationData
from nichenetpy.gene_symbol import GeneAliasInfo, GeneInfo
from nichenetpy.network import LigandReceptorNetwork, Network, WeightedNetwork
from nichenetpy.normalization import log_normalize, scale_quantile, scaling_modified_zscore
from nichenetpy.utils import (
    _count_nonzero,
    decomplexify,
    get_ties,
    read_csv_cols,
    read_csv_rows,
    read_list_from_csv,
    read_matrix_from_csv,
    read_network_file,
)

# Network / LigandReceptorNetwork / WeightedNetwork

LINKS = [("B", "R1"), ("A", "R2"), ("B", "R3"), ("A", "R2")]
WEIGHTED_LINKS = [("B", "R1", 0.5), ("A", "R2", 0.25), ("B", "R3", 1.0), ("A", "R2", 0.75)]


def test_network_str_is_the_sorted_links():
    # the network stores the links sorted by "from", keeping the order of links with the same "from"
    expected = [("A", "R2"), ("A", "R2"), ("B", "R1"), ("B", "R3")]
    assert str(Network(LINKS)) == str(expected)


def test_network_contains():
    network = LigandReceptorNetwork(LINKS)
    assert ("A", "R2") in network
    assert ("B", "R3") in network
    assert ("A", "R1") not in network
    assert ("R2", "A") not in network


def test_network_get_all():
    assert Network(LINKS).get_all() == {"A", "B", "R1", "R2", "R3"}


def test_network_to_dataframe():
    # one row per link, the duplicate link A -> R2 appears once
    df = Network(LINKS).to_dataframe()
    assert sorted(zip(df["from"].tolist(), df["to"].tolist(), strict=True)) == [("A", "R2"), ("B", "R1"), ("B", "R3")]
    assert list(df.columns) == ["from", "to"]


def test_network_to_dataframe_empty():
    df = Network([]).to_dataframe()
    assert len(df) == 0
    assert list(df.columns) == ["from", "to"]


def test_weighted_network_getitem():
    network = WeightedNetwork(WEIGHTED_LINKS[:3])
    assert network["B"] == {"R1": 0.5, "R3": 1.0}
    assert network["A"] == {"R2": 0.25}


def test_weighted_network_iter():
    # the links sorted by "from", in their original order within a "from" value
    expected = [("A", "R2", 0.25), ("A", "R2", 0.75), ("B", "R1", 0.5), ("B", "R3", 1.0)]
    assert list(WeightedNetwork(WEIGHTED_LINKS)) == expected


def test_weighted_network_item_iter():
    network = WeightedNetwork(WEIGHTED_LINKS[:3])
    assert dict(network.item_iter()) == {"A": {"R2": 0.25}, "B": {"R1": 0.5, "R3": 1.0}}


def test_weighted_network_ligands_receptors():
    network = WeightedNetwork(WEIGHTED_LINKS)
    assert network.get_ligands() == {"A", "B"}
    assert network.get_receptors() == {"R1", "R2", "R3"}


def test_weighted_network_contains_ignores_weight():
    network = WeightedNetwork(WEIGHTED_LINKS)
    assert ("B", "R1") in network
    assert ("B", "R2") not in network


def test_weighted_network_get_all_without_weights():
    assert WeightedNetwork(WEIGHTED_LINKS).get_all() == {"A", "B", "R1", "R2", "R3"}


def test_weighted_network_to_dataframe():
    # one row per link; for the duplicate link A -> R2 the last weight (0.75) is kept
    df = WeightedNetwork(WEIGHTED_LINKS).to_dataframe()
    assert list(df.columns) == ["from", "to", "weight"]
    links = sorted(zip(df["from"].tolist(), df["to"].tolist(), df["weight"].tolist(), strict=True))
    assert links == [("A", "R2", 0.75), ("B", "R1", 0.5), ("B", "R3", 1.0)]


def test_weighted_network_from_dataframe_same_as_list():
    df = pd.DataFrame(WEIGHTED_LINKS, columns=["from", "to", "weight"])
    assert list(WeightedNetwork(df)) == list(WeightedNetwork(WEIGHTED_LINKS))


# EvaluationData

SETTINGS = [
    {"name": "s1", "from": "L1", "response": {"g1": True, "g2": False}},
    {"name": "s2", "from": ["L1", "L2"], "response": {"g1": False, "g2": True}},
]


@pytest.mark.parametrize("as_generator", [False, True])
def test_evaluation_data_add_all(as_generator):
    data = EvaluationData()
    data.add_all(iter(SETTINGS) if as_generator else SETTINGS)
    assert len(data) == 2
    assert "s1" in data
    assert "s2" in data
    assert "s3" not in data
    assert data["s1"] == SETTINGS[0]
    assert data["s2"]["from"] == ["L1", "L2"]
    assert data["s2"]["response"] == {"g1": False, "g2": True}


def test_evaluation_data_len_and_contains_empty():
    data = EvaluationData()
    assert len(data) == 0
    assert "s1" not in data


def test_evaluation_data_getitem_unknown_key():
    with pytest.raises(KeyError):
        EvaluationData(SETTINGS)["s3"]


# GeneInfo and GeneAliasInfo

HUMAN_MOUSE = [("A", "a1"), ("A", "a2"), ("B", "b"), ("NA", "x"), ("C", "NA")]


def test_gene_info_getitem():
    info = GeneInfo(HUMAN_MOUSE)
    # human -> mouse is one to many, mouse -> human one to one
    assert info["A"] == {"a1", "a2"}
    assert info["B"] == {"b"}
    assert info["a2"] == "A"
    assert info["b"] == "B"
    with pytest.raises(KeyError):
        info["unknown"]


def test_gene_info_contains():
    info = GeneInfo(HUMAN_MOUSE)
    for gene in ("A", "B", "a1", "a2", "b"):
        assert gene in info
    # pairs with a missing symbol ("NA") are left out in both directions
    for gene in ("x", "C", "NA", "unknown"):
        assert gene not in info


def test_gene_alias_info_str_and_iter():
    mapping = {"alias1": ("SYM1", 1), "alias2": ("SYM2", None)}
    info = GeneAliasInfo(mapping)
    assert str(info) == str(mapping)
    assert list(info) == ["alias1", "alias2"]


# prepare_ann


def test_prepare_ann_adds_gene_column():
    ann = AnnData(np.zeros((2, 3)))
    ann.var_names = ["g1", "g2", "g3"]
    prepare_ann(ann)
    assert ann.var["gene"].tolist() == ["g1", "g2", "g3"]


def test_prepare_ann_keeps_gene_column():
    ann = AnnData(np.zeros((2, 3)))
    ann.var_names = ["g1", "g2", "g3"]
    ann.var["gene"] = ["x1", "x2", "x3"]
    prepare_ann(ann)
    assert ann.var["gene"].tolist() == ["x1", "x2", "x3"]
    assert ann.var_names.tolist() == ["g1", "g2", "g3"]


def test_prepare_ann_wrong_type():
    with pytest.raises(TypeError):
        prepare_ann(np.zeros((2, 3)))


# log_normalize

COUNTS = np.array([[1.0, 3.0, 0.0], [0.0, 0.0, 0.0], [2.0, 2.0, 4.0]])


def _expected_log_normalized(counts, scale_factor):
    # each count divided by the total of its cell (row), times scale_factor, then log1p; a cell without counts stays 0
    totals = counts.sum(axis=1, keepdims=True)
    rc = np.divide(counts * scale_factor, totals, out=np.zeros_like(counts), where=totals != 0)
    return np.log1p(rc)


@pytest.mark.parametrize("mat_type", [np.asarray, csr_matrix, csr_array, csc_matrix, csc_array])
@pytest.mark.parametrize("scale_factor", [10000, 1])
def test_log_normalize(mat_type, scale_factor):
    data = mat_type(COUNTS)
    out = log_normalize(data, scale_factor=scale_factor)
    assert type(out) is type(data)
    out_dense = out if isinstance(out, np.ndarray) else out.toarray()
    assert_allclose(out_dense, _expected_log_normalized(COUNTS, scale_factor))


# scale_quantile with object arrays (e.g. a pandas Series with a nullable dtype)


def test_scale_quantile_nullable_series_same_as_float():
    values = [0.5, 3.0, 1.0, 8.0, 2.5, 4.0]
    expected = scale_quantile(np.array(values), cutoff=0.1)
    assert_allclose(scale_quantile(pd.Series(values, dtype="Float64"), cutoff=0.1), expected)
    assert_allclose(scale_quantile(np.array(values, dtype=object), cutoff=0.1), expected)


def test_scale_quantile_object_array_of_strings():
    with pytest.raises(ValueError):
        scale_quantile(np.array(["a", "b"], dtype=object))


# scaling_modified_zscore: a list, an array and a Series with the same values give the same result


@pytest.mark.parametrize(
    "values",
    [
        [1.0, 4.0, 2.0, 8.0, 5.0, 3.0],
        # median absolute deviation 0 (more than half of the values equal the median)
        [2.0, 2.0, 2.0, 2.0, 9.0],
    ],
)
def test_scaling_modified_zscore_list_same_as_array(values):
    from_list = scaling_modified_zscore(values)
    from_array = scaling_modified_zscore(np.array(values))
    from_series = scaling_modified_zscore(pd.Series(values))
    assert isinstance(from_list, list)
    assert isinstance(from_series, pd.Series)
    assert_allclose(from_list, from_array)
    assert_allclose(from_series.to_numpy(), from_array)


def test_scaling_modified_zscore_mad_zero():
    # with a median absolute deviation of 0, the values are only centered on the median and scaled by scale_factor
    values = [2.0, 2.0, 2.0, 2.0, 9.0]
    assert_allclose(scaling_modified_zscore(values, scale_factor=0.5), [0, 0, 0, 0, 3.5])


# decomplexify, get_ties


def test_decomplexify():
    # complexes (subunits joined by "_") are split and all combinations of subunits are taken
    df = pd.DataFrame({"ligand": ["A_B", "C"], "receptor": ["R1_R2", "R3"]})
    out = decomplexify(df)
    assert list(out.columns) == ["ligand", "receptor"]
    rows = sorted(zip(out["ligand"].tolist(), out["receptor"].tolist(), strict=True))
    assert rows == [("A", "R1"), ("A", "R2"), ("B", "R1"), ("B", "R2"), ("C", "R3")]


def test_decomplexify_other_columns():
    df = pd.DataFrame({"source": ["A_B"], "target": ["R"]})
    out = decomplexify(df, from_col="source", to_col="target")
    assert sorted(zip(out["source"].tolist(), out["target"].tolist(), strict=True)) == [("A", "R"), ("B", "R")]


def test_decomplexify_missing_column():
    with pytest.raises(ValueError):
        decomplexify(pd.DataFrame({"ligand": ["A"], "to": ["R"]}))


def test_get_ties():
    assert get_ties([3, 1, 3, 2, 1], key=lambda x: x) == {3: [0, 2], 1: [1, 4], 2: [3]}


def test_get_ties_key_and_generator():
    pairs = (("a", 0.5), ("b", 0.1), ("c", 0.5))
    assert get_ties(iter(pairs), key=lambda x: x[1]) == {0.5: [0, 2], 0.1: [1]}


# read_matrix_from_csv with extraction patterns, read_network_file with a pickle file


def test_read_matrix_from_csv_patterns_same_as_default(tmp_path):
    # patterns for quoted names read the same matrix and names as pandas (no patterns)
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write('"","a","b","c"\n"r1",1,2.5,0\n"r2",-3,4,5e-1\n')
    expected = (np.array([[1, 2.5, 0], [-3, 4, 0.5]]), ["r1", "r2"], ["a", "b", "c"])
    with_pandas = read_matrix_from_csv(filename)
    with_patterns = read_matrix_from_csv(
        filename, extract_row_name=re.compile(r"^\"*([^\"]+)\"*,"), extract_col_name=re.compile(r",\"*([^\"]+)\"*")
    )
    for result in (with_pandas, with_patterns):
        assert_array_equal(result[0], expected[0])
        assert result[1] == expected[1]
        assert result[2] == expected[2]


def _write_unquoted_csv(tmp_path):
    # an unquoted csv whose column names are prefixed with "col_"
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write("gene,col_a,col_b\ng1,1,2\ng2,3,4\n")
    return filename


def test_read_matrix_from_csv_custom_patterns(tmp_path):
    # the column pattern keeps the part after the prefix, the row pattern matches the name up to the first comma
    filename = _write_unquoted_csv(tmp_path)
    mat, rows, cols = read_matrix_from_csv(
        filename, extract_row_name=re.compile(r"^[^,]+,"), extract_col_name=re.compile(r",col_([^,]+)")
    )
    assert_array_equal(mat, [[1, 2], [3, 4]])
    assert rows == ["g1", "g2"]
    assert cols == ["a", "b"]


def test_read_matrix_from_csv_custom_column_pattern_default_row_pattern(tmp_path):
    # the default row name is the first field, also when it's unquoted
    filename = _write_unquoted_csv(tmp_path)
    mat, rows, cols = read_matrix_from_csv(filename, extract_col_name=re.compile(r",col_([^,]+)"))
    assert_array_equal(mat, [[1, 2], [3, 4]])
    assert rows == ["g1", "g2"]
    assert cols == ["a", "b"]


def test_read_matrix_from_csv_custom_row_pattern_default_column_names(tmp_path):
    # the default column names are all header fields but the first, also when they're unquoted
    filename = _write_unquoted_csv(tmp_path)
    mat, rows, cols = read_matrix_from_csv(filename, extract_row_name=re.compile(r"^[^,]+,"))
    assert_array_equal(mat, [[1, 2], [3, 4]])
    assert rows == ["g1", "g2"]
    assert cols == ["col_a", "col_b"]


@pytest.mark.parametrize("given", ["row", "col"])
def test_read_matrix_from_csv_defaults_quoted_names_with_commas(tmp_path, given):
    # quoted names may contain commas; one extractor is given, the other one is the default
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write('"","a,1","b"\n"g,1",1,2\n"g2",3,4\n')
    if given == "row":
        mat, rows, cols = read_matrix_from_csv(filename, extract_row_name=re.compile(r'^"[^"]*",'))
    else:
        mat, rows, cols = read_matrix_from_csv(filename, extract_col_name=re.compile(r',"([^"]*)"'))
    assert_array_equal(mat, [[1, 2], [3, 4]])
    assert rows == ["g,1", "g2"]
    assert cols == ["a,1", "b"]


@pytest.mark.parametrize(
    ("content", "extractors"),
    [
        # a column pattern that only finds one of the two names
        ("gene,col_a,b\ng1,1,2\ng2,3,4\n", {"extract_col_name": re.compile(r",col_([^,]+)")}),
        # a row pattern that takes the first value as part of the row name
        ("gene,a,b\ng1,1,2\ng2,3,4\n", {"extract_row_name": re.compile(r"^[^,]+,[^,]+,")}),
        # a row with a missing value
        ("gene,a,b\ng1,1,2\ng2,3\n", {"extract_row_name": re.compile(r"^[^,]+,")}),
    ],
)
def test_read_matrix_from_csv_wrong_number_of_values(tmp_path, content, extractors):
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write(content)
    with pytest.raises(ValueError, match="column names were extracted"):
        read_matrix_from_csv(filename, **extractors)


def _split_row_name(line):
    # as the docstring describes: the row name and the rest of the line, split at the first comma
    name, rest = line.split(",", 1)
    return name, rest


@pytest.mark.parametrize(
    "extract_row_name",
    [
        _split_row_name,
        # the comma at the end of the row name
        lambda line: (line[: line.index(",") + 1], line[line.index(",") + 1 :]),
        re.compile(r"^[^,]+,"),
        re.compile(r"^[^,]+"),
    ],
)
@pytest.mark.parametrize("quote", ["", '"'])
def test_read_matrix_from_csv_custom_row_name(tmp_path, extract_row_name, quote):
    # every character of the row name is kept, quoted or unquoted, whichever side of the comma the extraction ends
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write(f"gene,a,b\n{quote}g1{quote},1,2\n{quote}g22{quote},3,4\n")
    mat, rows, cols = read_matrix_from_csv(filename, extract_row_name=extract_row_name)
    assert_array_equal(mat, [[1, 2], [3, 4]])
    assert rows == ["g1", "g22"]
    assert cols == ["a", "b"]


@pytest.mark.parametrize(
    "extractors",
    [{"extract_row_name": _split_row_name}, {"extract_col_name": re.compile(r",([^,]+)")}],
)
def test_read_matrix_from_csv_custom_missing_values_blank_lines(tmp_path, extractors):
    # as the default path: "NA" and empty values become NaN, blank lines (also at the end) are skipped
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write("gene,a,b\ng1,NA,1\n\ng2,4,\n\n")
    for result in (read_matrix_from_csv(filename, **extractors), read_matrix_from_csv(filename)):
        assert_array_equal(result[0], [[np.nan, 1], [4, np.nan]])
        assert result[1] == ["g1", "g2"]
        assert result[2] == ["a", "b"]


@pytest.mark.parametrize(
    "extractors", [{"extract_row_name": re.compile(r"^[^,]+,")}, {"extract_col_name": re.compile(r",([^,]+)")}]
)
def test_read_matrix_from_csv_custom_empty_first_value(tmp_path, extractors):
    # a row name extracted with its comma: a comma at the start of the rest is an empty first value
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write("gene,a,b\ng1,,5\n")
    mat, rows, _ = read_matrix_from_csv(filename, **extractors)
    assert_array_equal(mat, [[np.nan, 5]])
    assert rows == ["g1"]


def test_read_matrix_from_csv_custom_header_only_and_errors(tmp_path):
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write("gene,a,b\n")
    mat, rows, cols = read_matrix_from_csv(filename, extract_row_name=_split_row_name)
    assert mat.shape == (0, 2)
    assert rows == []
    assert cols == ["a", "b"]
    with open(filename, "w") as file:
        file.write("gene,a,b\ng1,1,2\n3,4\n")
    with pytest.raises(ValueError, match="the line '3,4' of .* doesn't match extract_row_name"):
        read_matrix_from_csv(filename, extract_row_name=re.compile(r"^g\d+,"))
    with open(filename, "w") as file:
        file.write("\n")
    with pytest.raises(ValueError, match="has no header"):
        read_matrix_from_csv(filename, extract_row_name=_split_row_name)


@pytest.mark.parametrize(
    "content",
    [
        '"","a","b","a","a.1"\n"g1",1,2,3,4\n"g1",5,6,7,8\n',
        "gene,a,b,a,a.1\ng1,1,2,3,4\ng1,5,6,7,8\n",
        # a header without a cell above the row names
        '"a","b","a","a.1"\n"g1",1,2,3,4\n"g1",5,6,7,8\n',
    ],
)
def test_read_matrix_from_csv_duplicate_names(tmp_path, content):
    # duplicate column and row names are kept as written, on the default path as with a pattern (pandas renamed a
    # duplicate column "a" to "a.2", as "a.1" exists)
    filename = str(tmp_path / "mat.csv")
    with open(filename, "w") as file:
        file.write(content)
    results = [read_matrix_from_csv(filename)]
    if content.startswith(('""', "gene")):
        results.append(read_matrix_from_csv(filename, extract_row_name=re.compile(r"^[^,]+,")))
    for mat, rows, cols in results:
        assert_array_equal(mat, [[1, 2, 3, 4], [5, 6, 7, 8]])
        assert rows == ["g1", "g1"]
        assert cols == ["a", "b", "a", "a.1"]


# _count_nonzero: ground truth np.count_nonzero of the dense matrix


def _count_nonzero_matrix():
    # a 4 x 3 matrix with a negative value, a nan (counted, as by np.count_nonzero) and an all-zero row and column
    return np.array([[1.0, 0, 0], [0, -2.0, 0], [0, 0, 0], [3.0, np.nan, 0]])


@pytest.mark.parametrize("matrix_type", [np.asarray, np.asfortranarray, csc_matrix, csc_array, csr_matrix, csr_array])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_count_nonzero(matrix_type, axis):
    dense = _count_nonzero_matrix()
    result = _count_nonzero(matrix_type(dense), axis=axis)
    if axis is None:
        assert type(result) is int
        assert result == 4
    else:
        assert_array_equal(result, np.count_nonzero(dense, axis=axis))
        assert result.ndim == 1


@pytest.mark.parametrize("matrix_type", [csc_matrix, csc_array, csr_matrix, csr_array])
@pytest.mark.parametrize("axis", [None, 0, 1])
def test_count_nonzero_explicit_zeros_and_duplicates(matrix_type, axis):
    # explicitly stored zeros aren't counted; duplicate entries are summed first (1 + -1 at (0, 2) is 0, 2 + 3 at
    # (1, 1) is 5)
    rows = [0, 0, 1, 1, 2, 3]
    cols = [2, 2, 1, 1, 0, 0]
    data = [1.0, -1.0, 2.0, 3.0, 0.0, 4.0]
    mat = matrix_type((data, (rows, cols)), shape=(4, 3))
    dense = np.zeros((4, 3))
    np.add.at(dense, (rows, cols), data)
    expected = np.count_nonzero(dense, axis=axis)
    if axis is None:
        assert _count_nonzero(mat) == expected == 2
    else:
        assert_array_equal(_count_nonzero(mat, axis=axis), expected)


@pytest.mark.parametrize("mat", [[[1, 0], [0, 1]], pd.DataFrame([[1, 0]])])
def test_count_nonzero_wrong_type(mat):
    with pytest.raises(TypeError):
        _count_nonzero(mat)


@pytest.mark.parametrize("extension", ["pkl", "pickle"])
def test_read_network_file_pickle(tmp_path, extension):
    network = pd.DataFrame({"from": ["A", "B"], "to": ["R1", "R2"], "source": ["s1", "s2"]})
    filename = str(tmp_path / f"network.{extension}")
    with open(filename, "wb") as file:
        pickle.dump(network, file)
    assert_frame_equal(read_network_file(filename), network)


def test_read_network_file_unknown_extension(tmp_path):
    with pytest.raises(ValueError):
        read_network_file(str(tmp_path / "network.txt"))


# blank lines (also at the end of the file and with spaces) and Windows line endings don't add rows; a file with only a
# header has no rows
CSV_BLANK_LINES = '"from","to"\n"A","B"\n\n  \n"C","D"\n\n'
CSV_CRLF = '"from","to"\r\n"A","B"\r\n"C","D"\r\n'
CSV_HEADER_ONLY = '"from","to"\n'


def _write_csv(tmp_path, text):
    filename = tmp_path / "table.csv"
    with open(filename, "w", newline="") as file:
        file.write(text)
    return filename


@pytest.mark.parametrize("text", [CSV_BLANK_LINES, CSV_CRLF])
def test_csv_readers_blank_lines(tmp_path, text):
    filename = _write_csv(tmp_path, text)
    assert read_csv_rows(filename) == (["from", "to"], [["A", "B"], ["C", "D"]])
    assert read_csv_cols(filename) == {"from": ("A", "C"), "to": ("B", "D")}
    assert_frame_equal(read_network_file(filename), pd.DataFrame({"from": ["A", "C"], "to": ["B", "D"]}))
    assert read_list_from_csv(
        _write_csv(tmp_path, text.replace(',"to"', "").replace(',"B"', "").replace(',"D"', ""))
    ) == [
        "A",
        "C",
    ]


def test_csv_readers_header_only(tmp_path):
    filename = _write_csv(tmp_path, CSV_HEADER_ONLY)
    assert read_csv_rows(filename) == (["from", "to"], [])
    assert read_csv_cols(filename) == {"from": (), "to": ()}
    network = read_network_file(filename)
    assert network.columns.tolist() == ["from", "to"]
    assert len(network) == 0
    assert read_list_from_csv(filename) == []


def test_csv_readers_empty_file(tmp_path):
    filename = _write_csv(tmp_path, "\n")
    for read in (read_csv_rows, read_csv_cols):
        with pytest.raises(ValueError, match="has no header"):
            read(filename)
    assert read_list_from_csv(filename) == []


def test_read_network_file_quoted_comma(tmp_path):
    # a comma in a quoted field (e.g. "AKR1B10L, AK1R1B7" in NicheNet's alias table) is part of the value; "NA" and an
    # empty value stay str
    filename = _write_csv(tmp_path, '"from","to","source"\n"A","B, C","s1"\n"NA","D",""\n')
    expected = pd.DataFrame({"from": ["A", "NA"], "to": ["B, C", "D"], "source": ["s1", ""]})
    assert_frame_equal(read_network_file(filename), expected)
