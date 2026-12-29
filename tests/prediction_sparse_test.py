# type: ignore

"""
LigandActivityPredictor with sparse ligand-target matrices.

Ground truth: the format of the ligand-target matrix (dense column-major numpy array, CSC or CSR, sparse matrix or
sparse array) must not change any result, so every prediction is compared with the one of the dense matrix. The noise
of replace_zero_col_by_noisy_scores is checked against its definition in the docstring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix, issparse

from nichenetpy.io import read_csr_matrix, write_sparse_matrix
from nichenetpy.prediction import LigandActivityPredictor

N_GENES = 300
N_LIGANDS = 12
GENES = [f"gene{i}" for i in range(N_GENES)]
LIGANDS = [f"lig{i}" for i in range(N_LIGANDS)]
SPARSE_TYPES = [csc_matrix, csc_array, csr_matrix, csr_array]


def _matrix(density=0.3, zero_cols=(), seed=0):
    # a dense column-major ligand-target matrix with scores in (0, 1] at random positions
    rng = np.random.default_rng(seed)
    mat = rng.uniform(0.01, 1, size=(N_GENES, N_LIGANDS)) * (rng.uniform(size=(N_GENES, N_LIGANDS)) < density)
    mat[:, list(zero_cols)] = 0
    return np.asfortranarray(mat)


def _predictor(mat, matrix_type=None):
    # the CSR conversion warning is checked in its own test
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return LigandActivityPredictor(mat if matrix_type is None else matrix_type(mat), GENES, LIGANDS)


def _gene_sets(seed=1):
    rng = np.random.default_rng(seed)
    geneset = rng.choice(GENES, size=30, replace=False).tolist()
    # the background also contains genes that are not in the model
    background = GENES[:250] + [f"unknown{i}" for i in range(20)]
    return geneset, background


def test_csr_is_converted_to_csc_when_sparse():
    mat = _matrix(density=0.3)
    for matrix_type in (csr_matrix, csr_array):
        with pytest.warns(UserWarning, match="extremely slow column indexing"):
            predictor = LigandActivityPredictor(matrix_type(mat), GENES, LIGANDS)
        assert isinstance(predictor.ligand_target_matrix, (csc_matrix, csc_array))
        np.testing.assert_array_equal(predictor.ligand_target_matrix.toarray(), mat)


@pytest.mark.parametrize(("matrix_type", "expected_type"), [(csr_matrix, csc_matrix), (csr_array, csc_array)])
def test_csr_conversion_keeps_array_or_matrix(matrix_type, expected_type):
    # a sparse array stays an array and a sparse matrix a matrix (they differ in e.g. * and sum); the caller's matrix
    # isn't changed
    mat = _matrix(density=0.3)
    sparse = matrix_type(mat)
    with pytest.warns(UserWarning, match="extremely slow column indexing"):
        predictor = LigandActivityPredictor(sparse, GENES, LIGANDS)
    assert type(predictor.ligand_target_matrix) is expected_type
    np.testing.assert_array_equal(predictor.ligand_target_matrix.toarray(), mat)
    assert type(sparse) is matrix_type
    assert sparse.format == "csr"


def test_read_csr_matrix_predictor_keeps_array(tmp_path):
    # io.read_csr_matrix returns a csr_array by default, the predictor keeps it a sparse array
    mat = _matrix(density=0.3)
    filename = str(tmp_path / "mat.bin")
    write_sparse_matrix(filename, csr_array(mat), GENES, LIGANDS)
    read, rows, cols = read_csr_matrix(filename)
    with pytest.warns(UserWarning, match="extremely slow column indexing"):
        predictor = LigandActivityPredictor(read, rows, cols)
    assert type(predictor.ligand_target_matrix) is csc_array
    np.testing.assert_array_equal(predictor.ligand_target_matrix.toarray(), mat)


def test_csr_is_converted_to_dense_column_major_when_dense():
    # a density above 0.5 gives a column-major numpy array
    mat = _matrix(density=0.9)
    for matrix_type in (csr_matrix, csr_array):
        with pytest.warns(UserWarning, match="extremely slow column indexing"):
            predictor = LigandActivityPredictor(matrix_type(mat), GENES, LIGANDS)
        assert isinstance(predictor.ligand_target_matrix, np.ndarray)
        assert predictor.ligand_target_matrix.flags.f_contiguous
        np.testing.assert_array_equal(predictor.ligand_target_matrix, mat)


@pytest.mark.parametrize("matrix_type", [csc_matrix, csc_array])
def test_dense_csc_warns(matrix_type):
    with pytest.warns(UserWarning, match="density"):
        LigandActivityPredictor(matrix_type(_matrix(density=0.9)), GENES, LIGANDS)


@pytest.mark.parametrize("matrix_type", [None, *SPARSE_TYPES])
def test_matrix_density(matrix_type):
    mat = _matrix(density=0.3)
    expected = np.count_nonzero(mat) / mat.size
    assert _predictor(mat, matrix_type).matrix_density() == pytest.approx(expected)


@pytest.mark.parametrize("matrix_type", [None, *SPARSE_TYPES])
@pytest.mark.parametrize(
    ("shape", "rows", "cols"), [((3, 0), GENES[:3], []), ((0, 2), [], LIGANDS[:2]), ((0, 0), [], [])]
)
def test_matrix_density_empty_matrix(matrix_type, shape, rows, cols):
    # the density of an empty matrix is undefined: nan, with numpy's warning about the division by zero
    mat = np.zeros(shape, order="F")
    with warnings.catch_warnings():
        # the constructor computes the density of a sparse matrix, and warns about a CSR matrix
        warnings.simplefilter("ignore")
        predictor = LigandActivityPredictor(mat if matrix_type is None else matrix_type(mat), rows, cols)
    with pytest.warns(RuntimeWarning, match="invalid value encountered in divide"):
        assert np.isnan(predictor.matrix_density())


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
@pytest.mark.filterwarnings("ignore:.*extremely slow column indexing")
def test_matrix_density_explicit_zeros(matrix_type):
    # the density is the ratio of non-zero elements: explicitly stored zeros are not non-zero elements; they're removed
    # from a copy, with a warning, and the caller's matrix keeps them
    mat = _matrix(density=0.3)
    sparse = matrix_type(mat)
    expected = np.count_nonzero(mat) / mat.size
    sparse.data[:10] = 0
    expected -= 10 / mat.size
    with pytest.warns(UserWarning, match="explicitly stored zeros"):
        predictor = LigandActivityPredictor(sparse, GENES, LIGANDS)
    assert predictor.matrix_density() == pytest.approx(expected)
    assert predictor.ligand_target_matrix.nnz == np.count_nonzero(mat) - 10
    np.testing.assert_array_equal(predictor.ligand_target_matrix.toarray(), sparse.toarray())
    assert (sparse.data == 0).sum() == 10


@pytest.mark.parametrize("matrix_type", [csc_matrix, csc_array])
def test_matrix_density_explicit_zeros_assigned_after_creation(matrix_type):
    # a matrix assigned to the attribute isn't checked for explicit zeros, matrix_density doesn't count them
    mat = _matrix(density=0.3)
    predictor = _predictor(mat, matrix_type)
    sparse = matrix_type(mat)
    sparse.data[:10] = 0
    predictor.ligand_target_matrix = sparse
    assert predictor.matrix_density() == pytest.approx((np.count_nonzero(mat) - 10) / mat.size)


@pytest.mark.parametrize("matrix_type", [csr_matrix, csr_array])
def test_csr_with_explicit_zeros_is_converted_by_its_non_zero_density(matrix_type):
    # a sparse matrix (density 0.3) with every other entry stored as an explicit zero is converted to CSC, not to a
    # dense array, and without stored zeros
    mat = _matrix(density=0.3)
    full = matrix_type(np.ones_like(mat))
    full.data[:] = mat.ravel()
    assert full.nnz == mat.size
    with pytest.warns(UserWarning):
        predictor = LigandActivityPredictor(full, GENES, LIGANDS)
    assert isinstance(predictor.ligand_target_matrix, (csc_matrix, csc_array))
    assert predictor.ligand_target_matrix.nnz == np.count_nonzero(mat)
    np.testing.assert_array_equal(predictor.ligand_target_matrix.toarray(), mat)


@pytest.mark.parametrize("matrix_type", [None, *SPARSE_TYPES])
def test_no_explicit_zeros_no_copy(matrix_type):
    # without explicit zeros a dense or CSC matrix is used as it is (no copy, no warning about stored zeros)
    mat = _matrix(density=0.3)
    m = mat if matrix_type is None else matrix_type(mat)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predictor = LigandActivityPredictor(m, GENES, LIGANDS)
    assert not any("explicitly stored zeros" in str(w.message) for w in caught)
    if matrix_type in (None, csc_matrix, csc_array):
        assert predictor.ligand_target_matrix is m


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
def test_get_col_same_as_dense(matrix_type):
    mat = _matrix()
    predictor = _predictor(mat, matrix_type)
    for i, ligand in enumerate(LIGANDS):
        col = predictor.get_col(i)
        assert isinstance(col, np.ndarray)
        assert col.shape == (N_GENES,)
        np.testing.assert_array_equal(col, mat[:, i])
        np.testing.assert_array_equal(predictor.get_col(ligand, is_index=False), mat[:, i])
        np.testing.assert_array_equal(predictor.get_col(ligand), mat[:, i])


@pytest.mark.parametrize("matrix_type", [None, *SPARSE_TYPES])
def test_get_col_negative_index(matrix_type):
    # a negative index counts from the last column, as for a list
    mat = _matrix()
    predictor = _predictor(mat, matrix_type)
    for i in range(1, N_LIGANDS + 1):
        np.testing.assert_array_equal(predictor.get_col(-i), mat[:, N_LIGANDS - i])


@pytest.mark.parametrize("matrix_type", [None, *SPARSE_TYPES])
@pytest.mark.parametrize("index", [N_LIGANDS, N_LIGANDS + 1, -N_LIGANDS - 1, -2 * N_LIGANDS])
def test_get_col_index_out_of_bounds(matrix_type, index):
    predictor = _predictor(_matrix(), matrix_type)
    with pytest.raises(IndexError, match="column index out of bounds"):
        predictor.get_col(index)


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
@pytest.mark.filterwarnings("ignore:It is recommended", "ignore:The background set")
def test_predict_ligand_activities_same_as_dense(matrix_type):
    mat = _matrix()
    geneset, background = _gene_sets()
    expected = _predictor(mat).predict_ligand_activities(geneset, background, LIGANDS)
    result = _predictor(mat, matrix_type).predict_ligand_activities(geneset, background, LIGANDS)
    assert list(result) == list(expected)
    for ligand in LIGANDS:
        assert result[ligand].keys() == expected[ligand].keys()
        for metric, value in expected[ligand].items():
            assert result[ligand][metric] == pytest.approx(value, rel=1e-12)


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
def test_evaluate_target_prediction_same_as_dense(matrix_type):
    mat = _matrix()
    geneset, background = _gene_sets()
    response = {gene: int(gene in geneset) for gene in background}
    dense = _predictor(mat)
    sparse = _predictor(mat, matrix_type)
    for ligand in LIGANDS:
        expected = dense.evaluate_target_prediction(ligand, response)
        result = sparse.evaluate_target_prediction(ligand, response)
        assert result == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
@pytest.mark.parametrize("n", [0, 10, 100, N_GENES, N_GENES + 5])
def test_get_weighted_ligand_target_links_same_as_dense(matrix_type, n):
    mat = _matrix()
    geneset, _ = _gene_sets()
    dense = _predictor(mat)
    sparse = _predictor(mat, matrix_type)
    for ligand in LIGANDS:
        expected = dense.get_weighted_ligand_target_links(ligand, geneset, n=n)
        result = sparse.get_weighted_ligand_target_links(ligand, geneset, n=n)
        assert result["ligand"] == expected["ligand"]
        assert result["target"] == expected["target"]
        if expected["weight"] is None:
            assert result["weight"] is None
        else:
            np.testing.assert_array_equal(np.asarray(result["weight"], dtype=float), expected["weight"])


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
def test_predict_single_cell_ligand_activities_same_as_dense(matrix_type):
    mat = _matrix()
    rng = np.random.default_rng(2)
    cells = [f"cell{i}" for i in range(6)]
    # the expression matrix has genes that aren't in the model and misses some model genes
    expression_genes = GENES[50:] + [f"unknown{i}" for i in range(10)]
    expression = rng.normal(size=(len(cells), len(expression_genes)))
    expected = _predictor(mat).predict_single_cell_ligand_activities(
        cells, expression, cells, expression_genes, LIGANDS
    )
    result = _predictor(mat, matrix_type).predict_single_cell_ligand_activities(
        cells, expression, cells, expression_genes, LIGANDS
    )
    pd.testing.assert_frame_equal(result, expected, rtol=1e-12)


def _check_noise(original, result, zero_cols):
    # the non-zero columns are unchanged, every value of a zero column is in [0, smallest positive score) and not all
    # of them are 0
    smallest = original[original > 0].min()
    other = [i for i in range(original.shape[1]) if i not in zero_cols]
    np.testing.assert_array_equal(result[:, other], original[:, other])
    noise = result[:, zero_cols]
    assert np.all(noise >= 0)
    assert np.all(noise < smallest)
    assert np.all(noise.any(axis=0))


def test_replace_zero_col_by_noisy_scores_dense():
    zero_cols = [2, 7]
    mat = _matrix(zero_cols=zero_cols)
    original = mat.copy()
    predictor = _predictor(mat)
    predictor.replace_zero_col_by_noisy_scores(random_state=0)
    result = predictor.ligand_target_matrix
    _check_noise(original, result, zero_cols)
    # the dense matrix is changed in place (see the Notes of the docstring) and stays column-major
    assert result is mat
    assert result.flags.f_contiguous


@pytest.mark.parametrize("matrix_type", [csc_matrix, csc_array])
def test_replace_zero_col_by_noisy_scores_sparse(matrix_type):
    zero_cols = [2, 7]
    mat = _matrix(zero_cols=zero_cols)
    sparse = matrix_type(mat)
    sparse_before = sparse.copy()
    predictor = _predictor(sparse)
    predictor.replace_zero_col_by_noisy_scores(random_state=0)
    result = predictor.ligand_target_matrix
    assert issparse(result)
    assert result.format == "csc"
    _check_noise(mat, result.toarray(), zero_cols)
    # the caller's sparse matrix is left unchanged
    assert (sparse != sparse_before).nnz == 0
    assert sparse.nnz == sparse_before.nnz


@pytest.mark.parametrize("matrix_type", [csr_matrix, csr_array])
def test_replace_zero_col_by_noisy_scores_csr_attribute(matrix_type):
    # a row-major matrix assigned to the attribute after creation is converted to column-major, with a warning
    zero_cols = [3]
    mat = _matrix(zero_cols=zero_cols)
    predictor = _predictor(mat, csc_matrix)
    predictor.ligand_target_matrix = matrix_type(mat)
    with pytest.warns(UserWarning, match="column-major"):
        predictor.replace_zero_col_by_noisy_scores(random_state=0)
    assert predictor.ligand_target_matrix.format == "csc"
    _check_noise(mat, predictor.ligand_target_matrix.toarray(), zero_cols)


@pytest.mark.parametrize("matrix_type", [csc_matrix, csc_array])
def test_replace_zero_col_by_noisy_scores_sparse_explicit_zeros(matrix_type):
    # explicitly stored zeros don't count as the smallest positive score, and a column of only stored zeros is a zero
    # column
    zero_cols = [4]
    mat = _matrix(zero_cols=zero_cols)
    rows, cols = np.nonzero(mat)
    data = mat[rows, cols]
    # the stored value of the first entry becomes an explicit zero (it's no longer a score of the matrix)
    data[0] = 0
    mat[rows[0], cols[0]] = 0
    # column 4 gets an explicitly stored zero in every row
    rows = np.concatenate([rows, np.arange(N_GENES)])
    cols = np.concatenate([cols, np.full(N_GENES, 4)])
    data = np.concatenate([data, np.zeros(N_GENES)])
    sparse = matrix_type((data, (rows, cols)), shape=mat.shape)
    assert (sparse.data == 0).sum() == N_GENES + 1
    predictor = _predictor(sparse)
    predictor.replace_zero_col_by_noisy_scores(random_state=0)
    _check_noise(mat, predictor.ligand_target_matrix.toarray(), zero_cols)


@pytest.mark.parametrize("matrix_type", [None, csc_matrix, csc_array])
def test_replace_zero_col_by_noisy_scores_reproducible(matrix_type):
    zero_cols = [1, 5, 9]

    def noisy(random_state):
        mat = _matrix(zero_cols=zero_cols)
        predictor = _predictor(mat, matrix_type)
        predictor.replace_zero_col_by_noisy_scores(random_state=random_state)
        result = predictor.ligand_target_matrix
        return result.toarray() if issparse(result) else result

    np.testing.assert_array_equal(noisy(3), noisy(3))
    np.testing.assert_array_equal(noisy(np.random.default_rng(3)), noisy(np.random.default_rng(3)))
    assert not np.array_equal(noisy(3), noisy(4))
    # None uses numpy's global random state
    np.random.seed(5)
    first = noisy(None)
    np.random.seed(5)
    np.testing.assert_array_equal(noisy(None), first)


@pytest.mark.parametrize("matrix_type", SPARSE_TYPES)
@pytest.mark.parametrize("random_state", [3, "generator", None])
def test_replace_zero_col_by_noisy_scores_same_as_dense(matrix_type, random_state):
    # with the same seed a sparse matrix gets the same noise as the dense matrix, also with several zero columns
    zero_cols = [1, 5, 9]

    def noisy(matrix_type):
        mat = _matrix(zero_cols=zero_cols)
        predictor = _predictor(mat, matrix_type)
        if random_state is None:
            np.random.seed(5)
        predictor.replace_zero_col_by_noisy_scores(
            random_state=np.random.default_rng(3) if random_state == "generator" else random_state
        )
        result = predictor.ligand_target_matrix
        return result.toarray() if issparse(result) else result

    np.testing.assert_array_equal(noisy(matrix_type), noisy(None))


@pytest.mark.parametrize("matrix_type", [None, csc_matrix])
def test_replace_zero_col_by_noisy_scores_no_zero_cols(matrix_type):
    mat = _matrix()
    assert np.all(mat.any(axis=0))
    predictor = _predictor(mat.copy(), matrix_type)
    predictor.replace_zero_col_by_noisy_scores(random_state=0)
    result = predictor.ligand_target_matrix
    np.testing.assert_array_equal(result.toarray() if issparse(result) else result, mat)


@pytest.mark.parametrize("matrix_type", [None, csc_matrix])
def test_gene_and_ligand_presence(matrix_type):
    predictor = _predictor(_matrix(), matrix_type)
    assert predictor.gene_presence(["gene0", "gene1", "unknown"]) == pytest.approx(2 / 3)
    assert predictor.gene_presence(GENES) == 1
    assert predictor.gene_presence(["unknown"]) == 0
    assert predictor.ligand_presence(["lig0", "x", "y", "lig11"]) == pytest.approx(0.5)
    assert predictor.ligand_presence(LIGANDS) == 1


@pytest.mark.parametrize("collection", [list, tuple, set, np.array, pd.Index, pd.Series, dict.fromkeys])
def test_gene_and_ligand_presence_collection_types(collection):
    predictor = _predictor(_matrix())
    assert predictor.gene_presence(collection(["gene0", "gene1", "unknown"])) == pytest.approx(2 / 3)
    assert predictor.ligand_presence(collection(["lig0", "x", "y", "lig11"])) == pytest.approx(0.5)


def test_gene_and_ligand_presence_duplicates():
    # the ratio of the distinct names: a name that occurs more than once is counted once
    predictor = _predictor(_matrix())
    assert predictor.gene_presence(["gene0", "gene0"]) == 1
    assert predictor.gene_presence(["gene0", "gene0", "unknown"]) == pytest.approx(0.5)
    assert predictor.ligand_presence(["lig0", "lig0", "x"]) == pytest.approx(0.5)


@pytest.mark.parametrize("method", ["gene_presence", "ligand_presence"])
@pytest.mark.parametrize("empty", [[], set(), np.array([], dtype=str), pd.Index([])])
def test_gene_and_ligand_presence_empty(method, empty):
    predictor = _predictor(_matrix())
    with pytest.raises(ValueError, match="is empty"):
        getattr(predictor, method)(empty)


@pytest.mark.parametrize("method", ["gene_presence", "ligand_presence"])
@pytest.mark.parametrize("names", ["gene0", "lig0", iter(["gene0"]), (name for name in ["lig0"]), 1, None])
def test_gene_and_ligand_presence_wrong_type(method, names):
    # a single str would be read as a collection of characters, an iterator has no length
    predictor = _predictor(_matrix())
    with pytest.raises(TypeError, match="should be a Collection"):
        getattr(predictor, method)(names)


@pytest.mark.parametrize("matrix_type", [np.asarray, csc_matrix, csc_array])
def test_replace_zero_col_by_noisy_scores_all_zero(matrix_type):
    # without a positive score there is no range for the noise
    predictor = _predictor(matrix_type(np.zeros((len(GENES), len(LIGANDS)))))
    with pytest.raises(ValueError, match="the ligand-target matrix has no positive score"):
        predictor.replace_zero_col_by_noisy_scores(random_state=0)
