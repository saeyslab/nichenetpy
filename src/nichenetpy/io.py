"""
Read and write ligand-target matrices, sparse matrices and (weighted) networks in a simple binary format.

Each file stores the data together with its row and column names (or gene names), so a matrix is read back with the
names that belong to it. Unlike pickle files, these files only contain names and numbers and don't execute code when
they are read, so files from other sources are safe to read.

File layout: a sequence of chunks, each preceded by its length in bytes (8-byte big-endian integer). Matrix files start
with a header: a marker, a version byte and the layout of the values (column- or row-major for a ligand-target matrix,
CSC or CSR for a sparse matrix), so each reader recognizes its own files.
Names are stored as one UTF-8 chunk, separated by newlines (names can't contain a newline). Matrix values are float64,
sparse indices int32 and network weights float64, in the machine's native byte order (little-endian on common
hardware). A network file starts with the size of its gene ids in bytes (8-byte big-endian integer), and stores each
gene name once; the links are stored as pairs of gene ids.

Size and speed compared with pickle (random data):

- networks: 2-5 times smaller files, written and read somewhat slower (see `write_network` and
  `write_weighted_network`)
- dense and sparse matrices: files of the same size as pickle, `numpy.save` and `scipy.sparse.save_npz` (the raw
  float64 values), written and read about as fast

Files written by older versions of NicheNetPy can still be read.
"""

import os
import struct
from collections.abc import Iterable, Sequence
from io import BufferedReader
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.typing import nichenet_matrix, validate_matrix_type

_INT_SIZE = 8
_DOUBLE_SIZE = 8
# sparse matrix files start with a marker, a version byte and the format (b"CSC" or b"CSR"). The marker takes the place
# of the first length field of the files without a header (the length of the row names): their first byte can't be
# 0xFF (that would be a length of more than 2^63 bytes), so both can be read.
_SPARSE_MARKER = b"\xffNNPYSPM"
_SPARSE_VERSION = 1
# ligand-target matrix (dense) files start the same way: a marker, a version byte and the layout of the values (b"F"
# column-major or b"C" row-major, as numpy's order)
_DENSE_MARKER = b"\xffNNPYLTM"
_DENSE_VERSION = 1
# every marker starts with this byte: a file that starts with it but has an unknown marker, version or format was
# written by a newer version of NicheNetPy
_MARKER_START = b"\xff"
_NEWER_VERSION_HINT = "; it was probably written by a newer version of NicheNetPy, upgrade NicheNetPy to read it"


def _write_chunks(
    filename: str | os.PathLike[str],
    *chunks: bytes | bytearray | np.ndarray[Any, np.dtype[np.floating | np.integer]],
    header: bytes = b"",
) -> None:
    # write the header and then each chunk preceded by its length in bytes; numpy arrays (1-D and contiguous) are written
    # directly from their memory, without first copying them into a bytes object
    with open(filename, "wb") as file:
        file.write(header)
        for chunk in chunks:
            size = chunk.nbytes if isinstance(chunk, np.ndarray) else len(chunk)
            file.write(size.to_bytes(length=_INT_SIZE))
            file.write(chunk)


def _encode_names(names: Sequence[str], arg_name: str) -> bytes:
    # the file formats store gene symbols, a model or network with int gene ids (or combinations of them) can't be written
    for name in names:
        if not isinstance(name, str):
            raise TypeError(
                f"{arg_name} should contain only gene symbols (str), contained {name!r} of type {type(name).__name__}"
            )
    # the names are separated by newlines, so a name can't contain one
    if any("\n" in name for name in names):
        raise ValueError("names can't contain a newline character")
    # a single empty name would be stored as 0 bytes, which are read back as no names at all
    if len(names) == 1 and names[0] == "":
        raise ValueError("a single empty name can't be written: it would be read back as no names")
    return "\n".join(names).encode("utf-8")


def _name_list(names: object, arg_name: str) -> list[str]:
    # any ordered sequence of names (list, tuple, numpy array, pandas Index), not a str or an unordered set
    if isinstance(names, str) or not isinstance(names, (Sequence, np.ndarray, pd.Index)):
        raise TypeError(f"{arg_name} should be a Sequence of strings, had type {type(names)}")
    return list(names)


def _check_names_shape(row_names: list[str], col_names: list[str], shape: tuple[int, ...]) -> None:
    # the shape isn't stored, the readers take it from the names
    if (len(row_names), len(col_names)) != shape:
        raise ValueError(
            f"mat has shape {shape}, but there are {len(row_names)} row names and {len(col_names)} column names"
        )


def _check_remaining(file: BufferedReader, size: int, filename: str | os.PathLike[str]) -> None:
    # the file has at least size bytes left; file.read returns fewer bytes at the end of a file without an error, so a
    # truncated file would give a length of 0 or a part that is cut off (and a corrupt length isn't allocated first)
    if size > os.fstat(file.fileno()).st_size - file.tell():
        raise ValueError(f"{filename} is truncated")


def _read_exact(file: BufferedReader, size: int, filename: str | os.PathLike[str]) -> bytes:
    # the next size bytes of the file
    _check_remaining(file, size, filename)
    return file.read(size)


def _read_chunk(file: BufferedReader, filename: str | os.PathLike[str]) -> bytes:
    # the next chunk: its length in bytes, then the chunk
    return _read_exact(file, int.from_bytes(_read_exact(file, _INT_SIZE, filename)), filename)


def _read_array(
    file: BufferedReader, filename: str | os.PathLike[str], dtype: type[np.floating | np.integer] = np.float64
) -> np.ndarray[Any, np.dtype[np.floating | np.integer]]:
    # read the next chunk into a bytearray: an array on mutable memory is writeable (np.frombuffer on bytes gives a
    # read-only array), without copying the data
    size = int.from_bytes(_read_exact(file, _INT_SIZE, filename))
    _check_remaining(file, size, filename)
    buffer = bytearray(size)
    file.readinto(buffer)
    return np.frombuffer(buffer, dtype=dtype)


def _decode_names(names: bytes) -> list[str]:
    # split on newlines only (names can contain spaces), UTF-8 is a superset of ASCII so older files can still be read
    return names.decode("utf-8").split("\n") if names else []


@overload
def write_ligand_target_matrix(
    filename: str | os.PathLike[str],
    predictor: LigandActivityPredictor[str],
    mat: None = None,
    row_names: None = None,
    col_names: None = None,
    column_major: bool = True,
) -> None: ...


@overload
def write_ligand_target_matrix(
    filename: str | os.PathLike[str],
    predictor: None,
    mat: nichenet_matrix,
    row_names: Sequence[str],
    col_names: Sequence[str],
    column_major: bool = True,
) -> None: ...


@overload
def write_ligand_target_matrix(
    filename: str | os.PathLike[str],
    predictor: None = None,
    *,
    mat: nichenet_matrix,
    row_names: Sequence[str],
    col_names: Sequence[str],
    column_major: bool = True,
) -> None: ...


def write_ligand_target_matrix(
    filename: str | os.PathLike[str],
    predictor: LigandActivityPredictor[str] | None = None,
    mat: nichenet_matrix | None = None,
    row_names: Sequence[str] | None = None,
    col_names: Sequence[str] | None = None,
    column_major: bool = True,
) -> None:
    """
    Writes a ligand-target matrix to a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to write to
    predictor : LigandActvivityPredictor or None
        the predictor which contains the matrix
    mat : nichenet_matrix or None
        the ligand-target matrix
    row_names : Sequence of str or None
        the names of the rows
    col_names : Sequence of str or None
        the names of the columns
    column_major : bool
        whether to store the values column-major or row-major (the file stores which one, `read_ligand_target_matrix`
        returns a matrix in that layout)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
        if a name isn't a gene symbol (str), e.g. an int gene id
    ValueError
        if the number of row or column names doesn't match the shape of the matrix
        if a name contains a newline character
        if the only name is an empty string (it would be read back as no names)
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if type(column_major) is not bool:
        raise TypeError(f"column_major should have type bool, was {type(column_major)}")
    if predictor is None:
        validate_matrix_type(mat, f"mat should have type nichenet_matrix, was {type(mat)}", "mat")
        names_source = ""
    else:
        if not isinstance(predictor, LigandActivityPredictor):
            raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
        mat = predictor.ligand_target_matrix
        row_names = predictor.row_names
        col_names = predictor.col_names  # pyright: ignore[reportAssignmentType] # correct, the argument is replaced by its converted value (pyright keeps the declared type of a parameter)
        names_source = "predictor."
    row_names = _name_list(row_names, "row_names")
    col_names = _name_list(col_names, "col_names")
    _check_names_shape(row_names, col_names, mat.shape)  # type: ignore[union-attr] # mat can't be None at this point
    if not isinstance(mat, np.ndarray):
        mat = mat.toarray(order="F" if column_major else "C")  # type: ignore[union-attr] # mat can't be None at this point
    _write_chunks(
        filename,
        _encode_names(row_names, f"{names_source}row_names"),
        _encode_names(col_names, f"{names_source}col_names"),
        # the reader assumes float64 data (np.frombuffer default), so other float types are converted
        # ravel returns a view (no copy) if the matrix is already in the requested order
        mat.astype(np.float64, copy=False).ravel(order=("F" if column_major else "C")),
        header=_DENSE_MARKER + _DENSE_VERSION.to_bytes(1) + (b"F" if column_major else b"C"),
    )


def read_ligand_target_matrix(
    filename: str | os.PathLike[str], column_major: bool | None = None
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], list[str], list[str]]:
    """
    Reads a ligand-target matrix from a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to read from
    column_major : bool or None
        whether the values in the file are column-major or row-major (the layout of the returned matrix too); None
        takes it from the file. Files written by NicheNetPy 2.1.0 and later store it, so it only needs to be given for
        an older file written row-major (an older file is read column-major by default, the default of
        `write_ligand_target_matrix`)
        Default: None

    Returns
    -------
    numpy.ndarray
        the ligand-target matrix
    list of str
        the names of the rows
    list of str
        the names of the columns

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if column_major doesn't match the layout stored in the file
        if the file contains a sparse matrix (read it with `read_csc_matrix` or `read_csr_matrix`) or has an unknown
        header, version or layout (a file written by a newer version of NicheNetPy)
        if the file is truncated or its number of values doesn't match its names

    Notes
    -----
    NicheNetPy versions before 2.1.0 can't read the files written by 2.1.0 and later (they don't know the header).
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if column_major is not None and type(column_major) is not bool:
        raise TypeError(f"column_major should have type bool or None, was {type(column_major)}")
    with open(filename, "rb") as file:
        first = _read_exact(file, _INT_SIZE, filename)
        if first == _SPARSE_MARKER:
            raise ValueError(f"{filename} contains a sparse matrix, read it with read_csc_matrix or read_csr_matrix")
        if first == _DENSE_MARKER:
            version = int.from_bytes(_read_exact(file, 1, filename))
            if version != _DENSE_VERSION:
                raise ValueError(
                    f"{filename} has ligand-target matrix file version {version}, only {_DENSE_VERSION} can be read"
                    f"{_NEWER_VERSION_HINT}"
                )
            layout = _read_exact(file, 1, filename)
            if layout not in (b"F", b"C"):
                raise ValueError(f"{filename} has an unknown layout {layout!r}{_NEWER_VERSION_HINT}")
            stored_column_major = layout == b"F"
            if column_major is not None and column_major != stored_column_major:
                stored = "column-major" if stored_column_major else "row-major"
                raise ValueError(
                    f"{filename} stores the values {stored}, column_major should be {stored_column_major} (or None)"
                )
            column_major = stored_column_major
            first = _read_exact(file, _INT_SIZE, filename)
        elif first[:1] == _MARKER_START:
            raise ValueError(f"{filename} has an unknown header {first!r}{_NEWER_VERSION_HINT}")
        elif column_major is None:
            # a file without a header (written before nichenetpy 2.1.0) doesn't store its layout: column-major, the
            # default of write_ligand_target_matrix
            column_major = True
        # the first 8 bytes after the header (the first 8 of a file without one) are the length of the row names
        row_names = _read_exact(file, int.from_bytes(first), filename)
        col_names = _read_chunk(file, filename)
        mat = _read_array(file, filename)
    row_names = _decode_names(row_names)
    col_names = _decode_names(col_names)
    if mat.size != len(row_names) * len(col_names):
        raise ValueError(
            f"{filename} is corrupt: it has {mat.size} values for {len(row_names)} rows and {len(col_names)} columns"
        )
    mat = mat.reshape((len(row_names), len(col_names)), order=("F" if column_major else "C"))
    return (mat, row_names, col_names)  # type: ignore[return-value]


def write_sparse_matrix(
    filename: str | os.PathLike[str],
    mat: csc_matrix[np.floating] | csr_matrix[np.floating] | csc_array[np.floating] | csr_array[np.floating],
    row_names: Sequence[str],
    col_names: Sequence[str],
) -> None:
    """
    Writes a sparse matrix to a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to write to
    mat : csc_matrix or csr_matrix or csc_array or csr_array
        the sparse matrix (read it back with `read_csc_matrix` for a csc matrix or array, `read_csr_matrix` for a csr
        matrix or array, the file stores which one it is; they return a sparse array or a sparse matrix depending on
        their `sparse_array` argument, not on the type that was written)
    row_names : Sequence of str
        the names of the rows
    col_names : Sequence of str
        the names of the columns

    Raises
    ------
    TypeError
        if the arguments have the wrong type
        if a name isn't a gene symbol (str), e.g. an int gene id
    ValueError
        if the number of row or column names doesn't match the shape of mat
        if mat is too large for the file format (more than 2^31 - 1 rows, columns or nonzero values)
        if a name contains a newline character
        if the only name is an empty string (it would be read back as no names)
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if not isinstance(mat, (csc_matrix, csr_matrix, csc_array, csr_array)):
        raise TypeError(f"mat should have type csc_matrix, csr_matrix, csc_array or csr_array, was {type(mat)}")
    row_names = _name_list(row_names, "row_names")
    col_names = _name_list(col_names, "col_names")
    _check_names_shape(row_names, col_names, mat.shape)
    # the reader assumes int32 indices and indptr, scipy uses int64 for large matrices (and after some operations)
    int32_max = np.iinfo(np.int32).max
    if max(mat.shape) > int32_max or mat.nnz > int32_max:
        raise ValueError(f"mat is too large to write, it has shape {mat.shape} and {mat.nnz} nonzero values")
    # the format takes 3 ASCII bytes; if options that need only one or a few bits are added (in a new version), the
    # format (row- or column-major) should become 1 bit of a flags byte together with them
    sparse_format = b"CSC" if isinstance(mat, (csc_matrix, csc_array)) else b"CSR"
    _write_chunks(
        filename,
        _encode_names(row_names, "row_names"),
        _encode_names(col_names, "col_names"),
        # the reader assumes float64 data (np.frombuffer default), so other float types are converted
        mat.data.astype(np.float64, copy=False),
        mat.indices.astype(np.int32, copy=False),
        mat.indptr.astype(np.int32, copy=False),
        header=_SPARSE_MARKER + _SPARSE_VERSION.to_bytes(1) + sparse_format,
    )


def _read_sparse_matrix(
    filename: str | os.PathLike[str], sparse_format: bytes
) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.integer]],
    np.ndarray[Any, np.dtype[np.integer]],
    list[str],
    list[str],
]:
    with open(filename, "rb") as file:
        first = _read_exact(file, _INT_SIZE, filename)
        if first == _DENSE_MARKER:
            raise ValueError(f"{filename} contains a ligand-target matrix, read it with read_ligand_target_matrix")
        if first == _SPARSE_MARKER:
            version = int.from_bytes(_read_exact(file, 1, filename))
            if version != _SPARSE_VERSION:
                raise ValueError(
                    f"{filename} has sparse matrix file version {version}, only {_SPARSE_VERSION} can be read"
                    f"{_NEWER_VERSION_HINT}"
                )
            stored_format = _read_exact(file, 3, filename)
            if stored_format not in (b"CSC", b"CSR"):
                raise ValueError(
                    f"{filename} has an unknown sparse matrix format {stored_format!r}{_NEWER_VERSION_HINT}"
                )
            if stored_format != sparse_format:
                reader = "read_csr_matrix" if stored_format == b"CSR" else "read_csc_matrix"
                raise ValueError(f"{filename} contains a {stored_format.decode()} matrix, read it with {reader}")
            first = _read_exact(file, _INT_SIZE, filename)
        elif first[:1] == _MARKER_START:
            raise ValueError(f"{filename} has an unknown header {first!r}{_NEWER_VERSION_HINT}")
        # a file without a header (as written by nichenetpy 1.x): the format isn't known, the first 8 bytes are the
        # length of the row names
        row_names = _read_exact(file, int.from_bytes(first), filename)
        col_names = _read_chunk(file, filename)
        data = _read_array(file, filename)
        indices = _read_array(file, filename, np.int32)
        indptr = _read_array(file, filename, np.int32)
    row_names = _decode_names(row_names)
    col_names = _decode_names(col_names)
    return (data, indices, indptr, row_names, col_names)  # type: ignore[return-value] # the names were decoded to lists of str


@overload
def read_csc_matrix(
    filename: str | os.PathLike[str], sparse_array: Literal[True] = True
) -> tuple[csc_array[np.float64], list[str], list[str]]: ...


@overload
def read_csc_matrix(
    filename: str | os.PathLike[str], sparse_array: Literal[False]
) -> tuple[csc_matrix[np.float64], list[str], list[str]]: ...


@overload
def read_csc_matrix(
    filename: str | os.PathLike[str], sparse_array: bool = True
) -> tuple[csc_array[np.float64] | csc_matrix[np.float64], list[str], list[str]]: ...


def read_csc_matrix(
    filename: str | os.PathLike[str], sparse_array: bool = True
) -> tuple[csc_array[np.float64] | csc_matrix[np.float64], list[str], list[str]]:
    """
    Reads a sparse matrix in compressed sparse column format from a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to read from
    sparse_array : bool
        if True, return a scipy.sparse.csc_array, otherwise a scipy.sparse.csc_matrix (scipy expects to deprecate
        the sparse matrix interface)

    Returns
    -------
    csc_array or csc_matrix
        the sparse matrix
    list of str
        the names of the rows
    list of str
        the names of the columns

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the file contains a matrix in the other format (read it with `read_csr_matrix`)
        if the file has an unknown header, version or format (a file written by a newer version of NicheNetPy)
        if the file contains a ligand-target matrix (read it with `read_ligand_target_matrix`)
        if the file is truncated
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if type(sparse_array) is not bool:
        raise TypeError(f"sparse_array should have type bool, was {type(sparse_array)}")
    data, indices, indptr, row_names, col_names = _read_sparse_matrix(filename, b"CSC")
    sparse_type = csc_array if sparse_array else csc_matrix
    mat = sparse_type((data, indices, indptr), shape=(len(row_names), len(col_names)))
    return (mat, row_names, col_names)


@overload
def read_csr_matrix(
    filename: str | os.PathLike[str], sparse_array: Literal[True] = True
) -> tuple[csr_array[np.float64], list[str], list[str]]: ...


@overload
def read_csr_matrix(
    filename: str | os.PathLike[str], sparse_array: Literal[False]
) -> tuple[csr_matrix[np.float64], list[str], list[str]]: ...


@overload
def read_csr_matrix(
    filename: str | os.PathLike[str], sparse_array: bool = True
) -> tuple[csr_array[np.float64] | csr_matrix[np.float64], list[str], list[str]]: ...


def read_csr_matrix(
    filename: str | os.PathLike[str], sparse_array: bool = True
) -> tuple[csr_array[np.float64] | csr_matrix[np.float64], list[str], list[str]]:
    """
    Reads a sparse matrix in compressed sparse row format from a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to read from
    sparse_array : bool
        if True, return a scipy.sparse.csr_array, otherwise a scipy.sparse.csr_matrix (scipy expects to deprecate
        the sparse matrix interface)

    Returns
    -------
    csr_array or csr_matrix
        the sparse matrix
    list of str
        the names of the rows
    list of str
        the names of the columns

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the file contains a matrix in the other format (read it with `read_csc_matrix`)
        if the file has an unknown header, version or format (a file written by a newer version of NicheNetPy)
        if the file contains a ligand-target matrix (read it with `read_ligand_target_matrix`)
        if the file is truncated
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if type(sparse_array) is not bool:
        raise TypeError(f"sparse_array should have type bool, was {type(sparse_array)}")
    data, indices, indptr, row_names, col_names = _read_sparse_matrix(filename, b"CSR")
    sparse_type = csr_array if sparse_array else csr_matrix
    mat = sparse_type((data, indices, indptr), shape=(len(row_names), len(col_names)))
    return (mat, row_names, col_names)


def _id_size(n_names: int) -> int:
    # number of bytes needed to store the ids 0 to n_names - 1 (at least 1)
    return max(1, ((n_names - 1).bit_length() + 7) // 8)


def write_network(filename: str | os.PathLike[str], mapping: Iterable[tuple[str, str]]) -> None:
    """
    Writes a network to a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to write to
    mapping : Iterable of tuple[str, str]
        the network connections (iterated once, so e.g. a generator or zip is fine)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
        if a gene name isn't a gene symbol (str), e.g. an int gene id
    ValueError
        if a gene name contains a newline character
        if the only gene name is an empty string (it would be read back as no names)

    Notes
    -----
    Each gene name is stored once, the links are stored as pairs of gene ids of 1 byte (up to 256 genes), 2 bytes (up to
    65,536 genes), etc. `read_network` returns the links grouped by source gene, not in the original order.

    Compared with pickle (highest protocol) on random networks, files are about 5 times smaller (2.3 MB vs 12.0 MB for
    15,000 genes and 1 million links, gzip compressed pickle: 5.8 MB). Pickle is somewhat faster (3 million links: write
    0.9 s, read 0.4 s vs write 0.9 s, read 0.6 s), as this function and `read_network` loop over the links in Python.
    Unlike pickle files, these files don't execute code when they are read, so files from other sources are safe to read.
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if isinstance(mapping, str) or not isinstance(mapping, Iterable):
        raise TypeError(f"mapping should be an Iterable of tuple[str, str], was {type(mapping)}")
    grouped_mapping: dict[str, list[str]] = {}
    name2id: dict[str, int] = {}
    for fr, to in mapping:
        if fr in grouped_mapping:
            grouped_mapping[fr].append(to)
        else:
            grouped_mapping[fr] = [to]
        if fr not in name2id:
            name2id[fr] = len(name2id)
        if to not in name2id:
            name2id[to] = len(name2id)
    id_size = _id_size(len(name2id))
    data = bytearray()
    for fr, tos in grouped_mapping.items():
        data.extend(name2id[fr].to_bytes(length=id_size))
        data.extend(len(tos).to_bytes(length=_INT_SIZE))
        for to in tos:
            data.extend(name2id[to].to_bytes(length=id_size))
    _write_chunks(filename, _encode_names(list(name2id), "mapping"), data, header=id_size.to_bytes(_INT_SIZE))


def write_weighted_network(filename: str | os.PathLike[str], mapping: Iterable[tuple[str, str, float]]) -> None:
    """
    Writes a weighted network to a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to write to
    mapping : Iterable of tuple[str, str, float]
        the weighted connections of the network (iterated once, so e.g. a generator or zip is fine)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
        if a gene name isn't a gene symbol (str), e.g. an int gene id
    ValueError
        if a gene name contains a newline character
        if the only gene name is an empty string (it would be read back as no names)

    Notes
    -----
    Each gene name is stored once, the links are stored as pairs of gene ids of 1 byte (up to 256 genes), 2 bytes (up to
    65,536 genes), etc. followed by the weight (8 byte float). `read_weighted_network` returns the links grouped by source
    gene, not in the original order.

    Compared with pickle (highest protocol) on random networks, files are about 2 times smaller (10.3 MB vs 21.0 MB for
    15,000 genes and 1 million links, gzip compressed pickle: 14.5 MB); the weights take up most of the space. Pickle is
    faster (3 million links: write 1.0 s, read 0.5 s vs write 2.6 s, read 1.1 s), as this function and
    `read_weighted_network` loop over the links in Python. Unlike pickle files, these files don't execute code when they
    are read, so files from other sources are safe to read.
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    if isinstance(mapping, str) or not isinstance(mapping, Iterable):
        raise TypeError(f"mapping should be an Iterable of tuple[str, str, float], was {type(mapping)}")
    grouped_mapping: dict[str, list[tuple[str, float]]] = {}
    name2id: dict[str, int] = {}
    for fr, to, w in mapping:
        if fr in grouped_mapping:
            grouped_mapping[fr].append((to, w))
        else:
            grouped_mapping[fr] = [(to, w)]
        if fr not in name2id:
            name2id[fr] = len(name2id)
        if to not in name2id:
            name2id[to] = len(name2id)
    id_size = _id_size(len(name2id))
    data = bytearray()
    for fr, group in grouped_mapping.items():
        data.extend(name2id[fr].to_bytes(length=id_size))
        data.extend(len(group).to_bytes(length=_INT_SIZE))
        for to, w in group:
            data.extend(name2id[to].to_bytes(length=id_size))
            data.extend(struct.pack("d", w))
    _write_chunks(filename, _encode_names(list(name2id), "mapping"), data, header=id_size.to_bytes(_INT_SIZE))


def read_network(filename: str | os.PathLike[str]) -> list[tuple[str, str]]:
    """
    Reads a network from a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to read from

    Returns
    -------
    list of tuples
        the network connections

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the file is truncated
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    with open(filename, "rb") as file:
        id_size = int.from_bytes(_read_exact(file, _INT_SIZE, filename))
        names = _read_chunk(file, filename)
        mapping = _read_chunk(file, filename)
    names = _decode_names(names)
    id2name = dict(enumerate(names))
    output = []
    i = 0
    while i < len(mapping):
        fr = id2name[int.from_bytes(mapping[i : i + id_size])]
        i += id_size
        k = int.from_bytes(mapping[i : i + _INT_SIZE])
        i += _INT_SIZE
        for _ in range(k):
            output.append((fr, id2name[int.from_bytes(mapping[i : i + id_size])]))
            i += id_size
    return output


def read_weighted_network(filename: str | os.PathLike[str]) -> list[tuple[str, str, float]]:
    """
    Reads a weighted network from a file.

    Parameters
    ----------
    filename : str or os.PathLike
        the name of the file to read from

    Returns
    -------
    list of tuples
        the weighted connections of the network

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the file is truncated
    """
    if not isinstance(filename, (str, os.PathLike)):
        raise TypeError(f"filename should have type str or os.PathLike, was {type(filename)}")
    with open(filename, "rb") as file:
        id_size = int.from_bytes(_read_exact(file, _INT_SIZE, filename))
        names = _read_chunk(file, filename)
        mapping = _read_chunk(file, filename)
    names = _decode_names(names)
    id2name = dict(enumerate(names))
    output = []
    i = 0
    while i < len(mapping):
        fr = id2name[int.from_bytes(mapping[i : i + id_size])]
        i += id_size
        k = int.from_bytes(mapping[i : i + _INT_SIZE])
        i += _INT_SIZE
        for _ in range(k):
            output.append(
                (
                    fr,
                    id2name[int.from_bytes(mapping[i : i + id_size])],
                    struct.unpack("d", mapping[i + id_size : i + id_size + _DOUBLE_SIZE])[0],
                )
            )
            i += id_size + _DOUBLE_SIZE
    return output
