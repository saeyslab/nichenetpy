# type: ignore

"""
Round trips of the io module that test_io doesn't cover: sparse matrices (CSR and CSC, matrix and array types), dense
ligand-target matrices passed as a matrix instead of a predictor (also sparse and row-major), and networks whose links
of a source gene aren't next to each other. Reading back what was written must give the same values and names. The
files without a header (sparse: nichenetpy 1.x, ligand-target matrices: before 2.1.0) are built from the file layout
described in the io module docstring.
"""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, random_array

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

ROW_NAMES = ["g1", "g2", "g3", "g4", "g5"]
COL_NAMES = ["L1", "L2", "L3"]


def _dense(seed=0):
    # a 5 x 3 matrix with zeros, so the sparse formats have something to leave out
    rng = np.random.default_rng(seed)
    mat = rng.random((5, 3))
    mat[mat < 0.4] = 0
    return mat


SPARSE_TYPES = [csr_matrix, csr_array, csc_matrix, csc_array]


@pytest.mark.parametrize("sparse_type", SPARSE_TYPES)
@pytest.mark.parametrize("sparse_array", [True, False])
def test_sparse_matrix_round_trip(tmp_path, sparse_type, sparse_array):
    filename = str(tmp_path / "mat.bin")
    mat = sparse_type(_dense())
    write_sparse_matrix(filename, mat, ROW_NAMES, COL_NAMES)
    is_csr = sparse_type in (csr_matrix, csr_array)
    reader = read_csr_matrix if is_csr else read_csc_matrix
    mat_read, rows, cols = reader(filename, sparse_array=sparse_array)
    # the type follows sparse_array, not the type that was written
    if is_csr:
        assert type(mat_read) is (csr_array if sparse_array else csr_matrix)
    else:
        assert type(mat_read) is (csc_array if sparse_array else csc_matrix)
    assert rows == ROW_NAMES
    assert cols == COL_NAMES
    assert mat_read.dtype == np.float64
    assert mat_read.shape == mat.shape
    assert_array_equal(mat_read.toarray(), mat.toarray())


@pytest.mark.parametrize("sparse_type", SPARSE_TYPES)
def test_sparse_matrix_round_trip_float32(tmp_path, sparse_type):
    # float32 values are written (and read) as float64
    filename = str(tmp_path / "mat.bin")
    mat = sparse_type(_dense().astype(np.float32))
    write_sparse_matrix(filename, mat, ROW_NAMES, COL_NAMES)
    reader = read_csr_matrix if sparse_type in (csr_matrix, csr_array) else read_csc_matrix
    mat_read, _, _ = reader(filename)
    assert mat_read.dtype == np.float64
    assert_array_equal(mat_read.toarray(), mat.toarray().astype(np.float64))


def test_sparse_matrix_round_trip_large_random(tmp_path):
    filename = str(tmp_path / "mat.bin")
    mat = random_array((300, 200), density=0.05, format="csc", rng=np.random.default_rng(1))
    rows = [f"gene{i}" for i in range(300)]
    cols = [f"ligand{i}" for i in range(200)]
    write_sparse_matrix(filename, mat, rows, cols)
    mat_read, rows_read, cols_read = read_csc_matrix(filename)
    assert (rows_read, cols_read) == (rows, cols)
    assert_array_equal(mat_read.toarray(), mat.toarray())


@pytest.mark.parametrize(("sparse_type", "wrong_reader"), [(csr_array, read_csc_matrix), (csc_array, read_csr_matrix)])
def test_sparse_matrix_read_with_wrong_reader(tmp_path, sparse_type, wrong_reader):
    # the file stores the format, reading it with the reader of the other format raises a ValueError
    filename = str(tmp_path / "mat.bin")
    write_sparse_matrix(filename, sparse_type(_dense()), ROW_NAMES, COL_NAMES)
    with pytest.raises(ValueError):
        wrong_reader(filename)


def _replace_header_byte(filename, position, new):
    with open(filename, "rb") as file:
        content = bytearray(file.read())
    content[position : position + len(new)] = new
    with open(filename, "wb") as file:
        file.write(content)


def test_sparse_matrix_unknown_version(tmp_path):
    # the header is an 8-byte marker, the version (1 byte) and the format (3 bytes)
    filename = str(tmp_path / "mat.bin")
    write_sparse_matrix(filename, csc_array(_dense()), ROW_NAMES, COL_NAMES)
    _replace_header_byte(filename, 8, bytes([2]))
    with pytest.raises(ValueError, match="version 2.*written by a newer version of NicheNetPy"):
        read_csc_matrix(filename)


def test_sparse_matrix_unknown_format(tmp_path):
    filename = str(tmp_path / "mat.bin")
    write_sparse_matrix(filename, csc_array(_dense()), ROW_NAMES, COL_NAMES)
    _replace_header_byte(filename, 9, b"XYZ")
    with pytest.raises(ValueError, match="unknown sparse matrix format.*written by a newer version of NicheNetPy"):
        read_csc_matrix(filename)


def _write_old_sparse_file(filename, mat, row_names, col_names):
    # a file without a header (nichenetpy 1.x): chunks preceded by their length (8-byte big-endian), names as one
    # UTF-8 chunk separated by newlines, float64 values and int32 indices in the native byte order
    chunks = [
        "\n".join(row_names).encode("utf-8"),
        "\n".join(col_names).encode("utf-8"),
        mat.data.astype(np.float64).tobytes(),
        mat.indices.astype(np.int32).tobytes(),
        mat.indptr.astype(np.int32).tobytes(),
    ]
    with open(filename, "wb") as file:
        for chunk in chunks:
            file.write(len(chunk).to_bytes(8, "big"))
            file.write(chunk)


@pytest.mark.parametrize(("sparse_type", "reader"), [(csc_array, read_csc_matrix), (csr_array, read_csr_matrix)])
def test_sparse_matrix_read_file_without_header(tmp_path, sparse_type, reader):
    filename = str(tmp_path / "old.bin")
    mat = sparse_type(_dense())
    _write_old_sparse_file(filename, mat, ROW_NAMES, COL_NAMES)
    mat_read, rows, cols = reader(filename)
    assert rows == ROW_NAMES
    assert cols == COL_NAMES
    assert_array_equal(mat_read.toarray(), mat.toarray())


def test_write_sparse_matrix_names_shape_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_sparse_matrix(str(tmp_path / "mat.bin"), csc_array(_dense()), ROW_NAMES[:-1], COL_NAMES)


@pytest.mark.parametrize("column_major", [True, False])
@pytest.mark.parametrize("mat_type", [np.asarray, csr_matrix, csr_array, csc_matrix, csc_array])
def test_ligand_target_matrix_round_trip_from_matrix(tmp_path, column_major, mat_type):
    # the matrix and its names are passed instead of a predictor, a sparse matrix is written as a dense one
    filename = str(tmp_path / "ltm.bin")
    dense = _dense()
    write_ligand_target_matrix(
        filename, mat=mat_type(dense), row_names=ROW_NAMES, col_names=COL_NAMES, column_major=column_major
    )
    mat_read, rows, cols = read_ligand_target_matrix(filename, column_major=column_major)
    assert rows == ROW_NAMES
    assert cols == COL_NAMES
    assert mat_read.dtype == np.float64
    assert_array_equal(mat_read, dense)


@pytest.mark.parametrize("column_major", [True, False])
def test_ligand_target_matrix_round_trip_row_major_array(tmp_path, column_major):
    # a C-ordered and an F-ordered array give the same matrix, whichever layout is used in the file
    filename = str(tmp_path / "ltm.bin")
    dense = _dense()
    for array in (np.ascontiguousarray(dense), np.asfortranarray(dense)):
        write_ligand_target_matrix(
            filename, mat=array, row_names=ROW_NAMES, col_names=COL_NAMES, column_major=column_major
        )
        mat_read, _, _ = read_ligand_target_matrix(filename, column_major=column_major)
        assert_array_equal(mat_read, dense)


@pytest.mark.parametrize("column_major", [True, False])
def test_ligand_target_matrix_layout_from_file(tmp_path, column_major):
    # the file stores the layout: read without column_major, the matrix comes back right, in the layout of the file
    filename = str(tmp_path / "ltm.bin")
    dense = _dense()
    write_ligand_target_matrix(filename, mat=dense, row_names=ROW_NAMES, col_names=COL_NAMES, column_major=column_major)
    for kwargs in ({}, {"column_major": None}):
        mat_read, rows, cols = read_ligand_target_matrix(filename, **kwargs)
        assert (rows, cols) == (ROW_NAMES, COL_NAMES)
        assert_array_equal(mat_read, dense)
        assert mat_read.flags.f_contiguous if column_major else mat_read.flags.c_contiguous


@pytest.mark.parametrize("column_major", [True, False])
def test_ligand_target_matrix_layout_mismatch(tmp_path, column_major):
    # a column_major that contradicts the file raises a ValueError (reading with the wrong layout would scramble the
    # matrix)
    filename = str(tmp_path / "ltm.bin")
    write_ligand_target_matrix(
        filename, mat=_dense(), row_names=ROW_NAMES, col_names=COL_NAMES, column_major=column_major
    )
    stored = "column-major" if column_major else "row-major"
    with pytest.raises(ValueError, match=f"stores the values {stored}, column_major should be {column_major}"):
        read_ligand_target_matrix(filename, column_major=not column_major)


def _write_old_dense_file(filename, mat, row_names, col_names, column_major=True):
    # a file without a header (nichenetpy before 2.1.0): the names (as in _write_old_sparse_file) and the float64
    # values in the given layout
    chunks = [
        "\n".join(row_names).encode("utf-8"),
        "\n".join(col_names).encode("utf-8"),
        mat.astype(np.float64).ravel(order="F" if column_major else "C").tobytes(),
    ]
    with open(filename, "wb") as file:
        for chunk in chunks:
            file.write(len(chunk).to_bytes(8, "big"))
            file.write(chunk)


@pytest.mark.parametrize("column_major", [True, False])
def test_ligand_target_matrix_read_file_without_header(tmp_path, column_major):
    # an older file is read with the layout given by column_major, column-major by default
    filename = str(tmp_path / "old.bin")
    dense = _dense()
    _write_old_dense_file(filename, dense, ROW_NAMES, COL_NAMES, column_major=column_major)
    mat_read, rows, cols = read_ligand_target_matrix(filename, column_major=column_major)
    assert (rows, cols) == (ROW_NAMES, COL_NAMES)
    assert_array_equal(mat_read, dense)
    if column_major:
        assert_array_equal(read_ligand_target_matrix(filename)[0], dense)


def test_ligand_target_matrix_unknown_version_and_layout(tmp_path):
    # the header is an 8-byte marker, the version (1 byte) and the layout (1 byte)
    filename = str(tmp_path / "ltm.bin")
    for position, new, match in ((8, bytes([2]), "version 2"), (9, b"X", "unknown layout")):
        write_ligand_target_matrix(filename, mat=_dense(), row_names=ROW_NAMES, col_names=COL_NAMES)
        _replace_header_byte(filename, position, new)
        with pytest.raises(ValueError, match=f"{match}.*written by a newer version of NicheNetPy"):
            read_ligand_target_matrix(filename)


@pytest.mark.parametrize("reader", [read_ligand_target_matrix, read_csc_matrix, read_csr_matrix])
@pytest.mark.parametrize("sparse", [False, True])
def test_matrix_file_unknown_marker(tmp_path, reader, sparse):
    # a file that starts with 0xFF but has a marker this version doesn't know (a new kind of file) is reported as
    # written by a newer version, instead of being read as a file without a header
    filename = str(tmp_path / "mat.bin")
    if sparse:
        write_sparse_matrix(filename, csc_array(_dense()), ROW_NAMES, COL_NAMES)
    else:
        write_ligand_target_matrix(filename, mat=_dense(), row_names=ROW_NAMES, col_names=COL_NAMES)
    _replace_header_byte(filename, 1, b"NNPYXYZ")
    with pytest.raises(ValueError, match="unknown header.*written by a newer version of NicheNetPy"):
        reader(filename)


@pytest.mark.parametrize("sparse_type", [csc_array, csr_array])
def test_matrix_files_read_with_the_wrong_kind_of_reader(tmp_path, sparse_type):
    # a sparse matrix file read as a ligand-target matrix, and the other way around, raises a ValueError naming the
    # right reader
    filename = str(tmp_path / "mat.bin")
    write_sparse_matrix(filename, sparse_type(_dense()), ROW_NAMES, COL_NAMES)
    with pytest.raises(ValueError, match="contains a sparse matrix, read it with read_csc_matrix or read_csr_matrix"):
        read_ligand_target_matrix(filename)
    write_ligand_target_matrix(filename, mat=_dense(), row_names=ROW_NAMES, col_names=COL_NAMES)
    sparse_reader = read_csc_matrix if sparse_type is csc_array else read_csr_matrix
    with pytest.raises(ValueError, match="contains a ligand-target matrix, read it with read_ligand_target_matrix"):
        sparse_reader(filename)


def test_ligand_target_matrix_names_shape_mismatch(tmp_path):
    with pytest.raises(ValueError):
        write_ligand_target_matrix(
            str(tmp_path / "ltm.bin"), mat=_dense(), row_names=ROW_NAMES, col_names=COL_NAMES[:-1]
        )


def _is_grouped(links):
    # the links of each source gene are next to each other
    seen = set()
    previous = None
    for fr, *_ in links:
        if fr != previous:
            if fr in seen:
                return False
            seen.add(fr)
            previous = fr
    return True


def test_network_round_trip_sources_not_next_to_each_other(tmp_path):
    # read_network returns the links grouped by source gene (see the Notes of write_network): the same links, a source's
    # links next to each other, in their original order within a source
    filename = str(tmp_path / "net.bin")
    links = [("A", "R1"), ("B", "R2"), ("A", "R3"), ("C", "R1"), ("B", "R1"), ("A", "R2")]
    write_network(filename, links)
    links_read = read_network(filename)
    assert sorted(links_read) == sorted(links)
    assert _is_grouped(links_read)
    for source in ("A", "B", "C"):
        assert [to for fr, to in links_read if fr == source] == [to for fr, to in links if fr == source]


def test_weighted_network_round_trip_sources_not_next_to_each_other(tmp_path):
    filename = str(tmp_path / "net.bin")
    links = [("A", "R1", 0.5), ("B", "R2", 0.25), ("A", "R3", 1.0), ("C", "R1", 0.125), ("A", "R2", 2.0)]
    write_weighted_network(filename, links)
    links_read = read_weighted_network(filename)
    assert sorted(links_read) == sorted(links)
    assert _is_grouped(links_read)


def test_network_round_trip_many_genes(tmp_path):
    # more than 256 genes: the gene ids take 2 bytes
    filename = str(tmp_path / "net.bin")
    links = [(f"L{i % 7}", f"R{i}") for i in range(400)]
    write_network(filename, iter(links))
    assert sorted(read_network(filename)) == sorted(links)
