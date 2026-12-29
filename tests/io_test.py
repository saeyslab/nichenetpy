# type: ignore

"""
Here we test the custom io functions: a ligand-target matrix and (weighted) networks are written to a file and read
back. The network files are 2-5 times smaller than pickle files (see the Notes of `io.write_network` and
`io.write_weighted_network`).
"""

import random
from os import remove
from pickle import dumps

import numpy as np
import pytest
from common import equals_iter, random_string, unique_random_strings
from scipy.sparse import csc_array, csr_array

from nichenetpy.io import (
    _DENSE_MARKER,
    _DENSE_VERSION,
    _write_chunks,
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
from nichenetpy.network import LigandReceptorNetwork, WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor

pickle_protocol = 4


def test_io(n=10):
    filename = "temp.bin"
    predictor_init = LigandActivityPredictor(
        np.array(np.random.rand(n, n), order="F"),
        unique_random_strings(n),  # the predictor rejects duplicate names
        unique_random_strings(n),
    )
    lr_network_init = LigandReceptorNetwork(
        mapping=sorted([(random_string(), random_string()) for _ in range(n)], key=lambda x: x[0])
    )
    lr_sig_init = WeightedNetwork(
        mapping=sorted([(random_string(), random_string(), random.random()) for _ in range(n)], key=lambda x: x[0])
    )
    write_ligand_target_matrix(filename, predictor_init, column_major=True)
    predictor_wrt = LigandActivityPredictor(*read_ligand_target_matrix(filename, column_major=True))
    assert dumps(predictor_init, protocol=pickle_protocol) == dumps(predictor_wrt, protocol=pickle_protocol)
    write_network(filename, lr_network_init._mapping)
    lr_network_wrt = LigandReceptorNetwork(filename=filename)
    assert equals_iter(lr_network_init._mapping, lr_network_wrt._mapping, err_bound=0, zero_bound=0)
    write_weighted_network(filename, lr_sig_init._mapping)
    lr_sig_wrt = WeightedNetwork(filename=filename)
    assert equals_iter(lr_sig_init._mapping, lr_sig_wrt._mapping, err_bound=0, zero_bound=0)
    remove(filename)


def test_read_ligand_target_matrix_writeable(tmp_path):
    # the matrix read from a file is writeable, so the predictor can fill its zero column with noise in place
    filename = str(tmp_path / "ltm.bin")
    mat = np.array([[0.5, 0.0], [0.2, 0.0], [0.1, 0.0]], order="F")
    write_ligand_target_matrix(filename, mat=mat, row_names=["g1", "g2", "g3"], col_names=["L1", "L2"])
    read_mat, row_names, col_names = read_ligand_target_matrix(filename)
    assert read_mat.flags.writeable
    predictor = LigandActivityPredictor(read_mat, row_names, col_names)
    predictor.replace_zero_col_by_noisy_scores(random_state=0)
    np.testing.assert_array_equal(predictor.ligand_target_matrix[:, 0], mat[:, 0])
    assert np.all((predictor.ligand_target_matrix[:, 1] >= 0) & (predictor.ligand_target_matrix[:, 1] < 0.1))


@pytest.mark.parametrize(("sparse_type", "reader"), [(csc_array, read_csc_matrix), (csr_array, read_csr_matrix)])
def test_read_sparse_matrix_writeable(tmp_path, sparse_type, reader):
    filename = str(tmp_path / "sparse.bin")
    write_sparse_matrix(filename, sparse_type(np.array([[1.0, 0.0], [0.0, 2.0]])), ["g1", "g2"], ["L1", "L2"])
    mat = reader(filename)[0]
    assert mat.data.flags.writeable
    assert mat.indices.flags.writeable
    assert mat.indptr.flags.writeable


@pytest.mark.parametrize("sparse", [False, True])
def test_read_truncated_file(tmp_path, sparse):
    # a file without its last bytes raises a ValueError instead of returning zeros for the missing values
    filename = str(tmp_path / "truncated.bin")
    mat = np.array([[0.5, 0.25], [0.2, 0.75]], order="F")
    if sparse:
        write_sparse_matrix(filename, csc_array(mat), ["g1", "g2"], ["L1", "L2"])
    else:
        write_ligand_target_matrix(filename, mat=mat, row_names=["g1", "g2"], col_names=["L1", "L2"])
    with open(filename, "rb") as file:
        content = file.read()
    with open(filename, "wb") as file:
        file.write(content[:-4])
    with pytest.raises(ValueError, match="is truncated"):
        read_csc_matrix(filename) if sparse else read_ligand_target_matrix(filename)


_TRUNCATION_CASES = {
    "dense": (
        lambda f: write_ligand_target_matrix(
            f, mat=np.arange(6.0).reshape(2, 3), row_names=["r1", "r2"], col_names=["c1", "c2", "c3"]
        ),
        read_ligand_target_matrix,
    ),
    "csc": (
        lambda f: write_sparse_matrix(f, csc_array(np.eye(3)), ["r1", "r2", "r3"], ["c1", "c2", "c3"]),
        read_csc_matrix,
    ),
    "csr": (
        lambda f: write_sparse_matrix(f, csr_array(np.eye(3)), ["r1", "r2", "r3"], ["c1", "c2", "c3"]),
        read_csr_matrix,
    ),
    "network": (lambda f: write_network(f, [("a", "b"), ("a", "c"), ("d", "b")]), read_network),
    "weighted_network": (
        lambda f: write_weighted_network(f, [("a", "b", 0.5), ("a", "c", 1.0), ("d", "b", 2.0)]),
        read_weighted_network,
    ),
}


@pytest.mark.parametrize("kind", list(_TRUNCATION_CASES))
def test_read_file_truncated_anywhere(tmp_path, kind):
    # a file cut off at any byte (in the header, a length, the names, the values or the links) raises a ValueError;
    # file.read returns fewer bytes at the end of a file, so without a check that would give an empty or partial matrix,
    # a network without its last links or with a wrong last link, or another error
    write, read = _TRUNCATION_CASES[kind]
    filename = str(tmp_path / "full.bin")
    write(filename)
    with open(filename, "rb") as file:
        content = file.read()
    read(filename)
    cut = str(tmp_path / "cut.bin")
    for size in range(len(content)):
        with open(cut, "wb") as file:
            file.write(content[:size])
        with pytest.raises(ValueError, match="is truncated"):
            read(cut)


def test_read_ligand_target_matrix_values_not_matching_names(tmp_path):
    # 3 values for 2 row names and 2 column names
    filename = str(tmp_path / "corrupt.bin")
    header = _DENSE_MARKER + bytes([_DENSE_VERSION]) + b"F"
    _write_chunks(filename, b"g1\ng2", b"L1\nL2", np.array([0.1, 0.2, 0.3]), header=header)
    with pytest.raises(ValueError, match="has 3 values for 2 rows and 2 columns"):
        read_ligand_target_matrix(filename)


def test_write_single_empty_name(tmp_path):
    # a single empty name would be stored as 0 bytes and read back as no names
    filename = str(tmp_path / "empty.bin")
    with pytest.raises(ValueError, match="single empty name"):
        write_ligand_target_matrix(filename, mat=np.ones((1, 2)), row_names=[""], col_names=["L1", "L2"])
    with pytest.raises(ValueError, match="single empty name"):
        write_sparse_matrix(filename, csc_array(np.ones((2, 1))), ["g1", "g2"], [""])
    with pytest.raises(ValueError, match="single empty name"):
        write_network(filename, [("", "")])
    with pytest.raises(ValueError, match="single empty name"):
        write_weighted_network(filename, [("", "", 0.5)])


def test_empty_name_among_others(tmp_path):
    # an empty name together with other names is stored and read back
    filename = str(tmp_path / "empty_among_others.bin")
    mat = np.array([[0.5, 0.25], [0.2, 0.75]], order="F")
    write_ligand_target_matrix(filename, mat=mat, row_names=["", "g2"], col_names=["L1", ""])
    read_mat, row_names, col_names = read_ligand_target_matrix(filename)
    assert row_names == ["", "g2"]
    assert col_names == ["L1", ""]
    np.testing.assert_array_equal(read_mat, mat)
