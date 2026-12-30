from __future__ import annotations  # Index[T] typehint can throw an Error at runtime

import warnings
from collections.abc import Collection, Iterable, Sequence
from itertools import chain, repeat
from typing import Any, Generic, Literal, overload

import numpy as np
import pandas as pd
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from nichenetpy.exception import NotInModelError
from nichenetpy.metrics import calculate_aupr, calculate_auroc, calculate_evaluation_metrics
from nichenetpy.typing import (
    GeneCombination,
    GeneSymbol,
    _as_ligand,
    _as_metrics,
    _check_iterable,
    _is_float,
    _is_int,
    nichenet_matrix,
    target_eval_metric_t,
)
from nichenetpy.utils import _count_nonzero, _ligand_sort_key, subset_matrix

_NO_POSITIVE_SCORE = (
    "the ligand-target matrix has no positive score, so there is no range for the noise of the all-zero columns "
    "(the noise is drawn between 0 and the smallest positive score)"
)


class LigandActivityPredictor(Generic[GeneSymbol]):
    """
    LigandActivityPredictor facilitates the computation of ligand activities using a ligand-target matrix.

    Parameters
    ----------
    ligand_target_matrix : nichenet_matrix
        a (ngenes X nligands) matrix describing the potential that a ligand may regulate a target gene
    row_names : Sequence of gene_t, numpy.ndarray of gene_t or pandas.Index of gene_t
        names of the rows/genes
    col_names : Sequence of gene_t, numpy.ndarray of gene_t or pandas.Index of gene_t
        names of the columns/ligands

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the number of row or column names doesn't match the shape of the matrix, or if the names contain duplicates

    Attributes
    ----------
    ligand_target_matrix : nichenet_matrix
        a (ngenes X nligands) matrix describing the potential that a ligand may regulate a target gene
    _ligand2index : dict
        mapping of ligand names to indices
    _gene2index : dict
        mapping of gene names to indices

    Notes
    -----
    since a NicheNet analysis needs to index the columns of the ligand-target matrix many times, it is recommended to use a column-major memory layout

    explicitly stored zeros of a sparse ligand-target matrix are removed from a copy of the matrix, with a warning (the
    caller's matrix is not changed)
    """

    def __init__(
        self,
        ligand_target_matrix: nichenet_matrix,
        row_names: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol],
        col_names: Sequence[GeneSymbol | GeneCombination[GeneSymbol]]
        | np.ndarray[Any, np.dtype[np.str_ | np.integer]]
        | pd.Index[GeneSymbol],
    ) -> None:
        self.ligand_target_matrix: nichenet_matrix = ligand_target_matrix
        if (
            isinstance(self.ligand_target_matrix, (csc_matrix, csc_array, csr_matrix, csr_array))
            and (self.ligand_target_matrix.data == 0).any()
        ):
            # explicitly stored zeros take memory as if they were scores and would make the matrix look denser than it
            # is, remove them from a copy (the caller's matrix is not changed)
            warnings.warn(
                "the ligand-target matrix contains explicitly stored zeros, they are removed from a copy of the matrix "
                "(call eliminate_zeros() on the matrix beforehand to avoid the copy)",
                stacklevel=2,
            )
            self.ligand_target_matrix = self.ligand_target_matrix.copy()
            self.ligand_target_matrix.eliminate_zeros()
        if isinstance(self.ligand_target_matrix, (csr_matrix, csr_array)):
            warnings.warn(
                f"a {type(self.ligand_target_matrix)} was passed, this will result in extremely slow column indexing and is therefore not supported, the matrix is automatically converted to column-major format",
                stacklevel=2,
            )
            if self.matrix_density() > 0.5:
                self.ligand_target_matrix = self.ligand_target_matrix.toarray(order="F")
            else:
                # tocsc keeps a sparse array an array and a sparse matrix a matrix (they differ in e.g. * and sum)
                self.ligand_target_matrix = self.ligand_target_matrix.tocsc()
        elif isinstance(self.ligand_target_matrix, (csc_matrix, csc_array)):
            density = self.matrix_density()
            if density > 0.5:
                warnings.warn(
                    f"a {type(self.ligand_target_matrix)} was passed with a density of {density}, the reduction in memory consumption may not be worth the increased time to index columns, consider using a column-major numpy.ndarray in stead",
                    stacklevel=2,
                )
        elif isinstance(self.ligand_target_matrix, np.ndarray):
            # a matrix with a single row or column is both row- and column-major, so no warning is needed
            if self.ligand_target_matrix.flags.c_contiguous and not self.ligand_target_matrix.flags.f_contiguous:
                warnings.warn(
                    "a row-major numpy.ndarray was passed, consider converting to a column-major numpy.ndarray for faster column indexing",
                    stacklevel=2,
                )
        else:
            raise TypeError(f"ligand_target_matrix should have type nichenet_matrix, was {type(ligand_target_matrix)}")
        # any ordered sequence of names (list, tuple, numpy array, pandas Index), not a str (one name per character)
        if isinstance(row_names, str) or not isinstance(row_names, (Sequence, np.ndarray, pd.Index)):
            raise TypeError(
                f"row_names should be a Sequence, numpy.ndarray or pandas.Index of gene_t (not a str), was {type(row_names)}"
            )
        if isinstance(col_names, str) or not isinstance(col_names, (Sequence, np.ndarray, pd.Index)):
            raise TypeError(
                f"col_names should be a Sequence, numpy.ndarray or pandas.Index of gene_t (not a str), was {type(col_names)}"
            )
        if (len(row_names), len(col_names)) != self.ligand_target_matrix.shape:
            raise ValueError(
                f"ligand_target_matrix has shape {self.ligand_target_matrix.shape}, but there are {len(row_names)} "
                f"row names and {len(col_names)} column names"
            )
        # copies (with Python str/int names for an array or Index), so changing the caller's object afterwards doesn't
        # make the names and the name -> index mappings inconsistent
        self._row_names: list[GeneSymbol] = (
            row_names.tolist() if isinstance(row_names, (np.ndarray, pd.Index)) else list(row_names)
        )
        self._col_names: list[GeneSymbol | GeneCombination[GeneSymbol]] = list(
            col_names.tolist() if isinstance(col_names, (np.ndarray, pd.Index)) else col_names
        )
        self._ligand2index: dict[GeneSymbol | GeneCombination[GeneSymbol], int] = dict(
            zip(self._col_names, range(len(self._col_names)), strict=True)
        )
        self._gene2index: dict[GeneSymbol, int] = dict(zip(self._row_names, range(len(self._row_names)), strict=True))
        # a duplicate name would make all but its last row/column unreachable
        if len(self._gene2index) != len(self._row_names):
            raise ValueError("row_names contains duplicates")
        if len(self._ligand2index) != len(self._col_names):
            raise ValueError("col_names contains duplicates")

    @property
    def row_names(self) -> tuple[GeneSymbol, ...]:
        """
        The names of the rows/genes (read-only, the mapping of names to indices is built when the predictor is created).

        Returns
        -------
        tuple of gene_t
            the names of the rows/genes
        """
        return tuple(self._row_names)

    @property
    def col_names(self) -> tuple[GeneSymbol | GeneCombination[GeneSymbol], ...]:
        """
        The names of the columns/ligands (read-only, the mapping of names to indices is built when the predictor is
        created).

        Returns
        -------
        tuple of gene_t or gene_combination_t
            the names of the columns/ligands
        """
        return tuple(self._col_names)

    gene_names = row_names
    ligand_names = col_names

    def __setstate__(self, state: dict[str, Any]) -> None:
        # predictors pickled before row_names and col_names became properties store them as attributes
        for name in ("row_names", "col_names"):
            if name in state:
                names = state.pop(name)
                state[f"_{name}"] = names.tolist() if isinstance(names, (np.ndarray, pd.Index)) else list(names)
        self.__dict__.update(state)

    def matrix_density(self) -> float:
        """
        Compute the ratio of non-zero elements in the ligand-target matrix

        Returns
        -------
        float
            the ratio of non-zero elements in the ligand-target matrix, nan for an empty matrix (0 rows or 0 columns),
            whose density is undefined (numpy warns about the division by zero with a RuntimeWarning)
        """
        # the stored entries of a sparse matrix can be explicit zeros (e.g. in a matrix assigned to ligand_target_matrix
        # after creation), they're not non-zero elements; np.divide gives nan for an empty matrix
        return float(
            np.divide(
                _count_nonzero(self.ligand_target_matrix),
                self.ligand_target_matrix.shape[0] * self.ligand_target_matrix.shape[1],
            )
        )

    def ligand2index(self, ligand: GeneSymbol | GeneCombination[GeneSymbol]) -> int:
        """
        Get the index of the ligand in the ligand-target matrix

        Parameters
        ----------
        ligand : gene_t or gene_combination_t
            the ligand, or a combination of ligands as a tuple

        Returns
        -------
        int
            the index

        Raises
        ------
        TypeError
            if the ligand isn't a gene or a non-empty tuple of genes
        nichenetpy.exception.NotInModelError
            if the ligand is not present in the ligand-target matrix
        """
        ligand = _as_ligand(ligand, "ligand")
        if ligand not in self._ligand2index:
            raise NotInModelError(f"{ligand} not in ligand_target_matrix")
        return self._ligand2index[ligand]

    def gene2index(self, gene: GeneSymbol) -> int:
        """
        Get the index of the gene in the ligand-target matrix

        Returns
        -------
        int
            the index

        Raises
        ------
        nichenetpy.exception.NotInModelError
            if the gene is not present in the ligand-target matrix
        """
        if gene not in self._gene2index:
            raise NotInModelError(f"{gene} not in ligand_target_matrix")
        return self._gene2index[gene]

    def get_ligands(self) -> set[GeneSymbol | GeneCombination[GeneSymbol]]:
        """
        Get the ligands from the ligand-target matrix.

        Returns
        -------
        set
            all ligands in the ligand-target matrix
        """
        return set(self._ligand2index.keys())

    def get_genes(self) -> set[GeneSymbol]:
        """
        Get the genes from the ligand-target matrix.

        Returns
        -------
        set
            all genes in the ligand-target matrix
        """
        return set(self._gene2index.keys())

    @overload
    def get_col(self, index: int, is_index: Literal[True] = True) -> np.ndarray[Any, np.dtype[np.floating]]: ...

    @overload
    def get_col(
        self, index: GeneSymbol | GeneCombination[GeneSymbol], is_index: Literal[False]
    ) -> np.ndarray[Any, np.dtype[np.floating]]: ...

    @overload
    def get_col(
        self, index: int | GeneSymbol | GeneCombination[GeneSymbol], is_index: bool = True
    ) -> np.ndarray[Any, np.dtype[np.floating]]: ...

    def get_col(
        self, index: int | GeneSymbol | GeneCombination[GeneSymbol], is_index: bool = True
    ) -> np.ndarray[Any, np.dtype[np.floating]]:
        """
        Index the columns of the ligand-target matrix, the key may also be a gene symbol

        Parameters
        ----------
        index : int, gene_t or gene_combination_t
            the index (a negative index counts from the last column, as for a list), gene symbol or combination of gene
            symbols
        is_index : bool
            whether index is an index or gene symbol, not used if index is a str or a tuple (a combination)

        Returns
        -------
        numpy.ndarray
            the corresponding column

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        IndexError
            if the index is out of bounds
        nichenetpy.exception.NotInModelError
            if the gene symbol is not a ligand (column) of the ligand-target matrix
        """
        if isinstance(index, (str, tuple)):
            is_index = False
        if not is_index:
            # raises a NotInModelError for an unknown gene symbol
            index = self.ligand2index(index)  # type: ignore[arg-type] # if is_index == False then index has type GeneSymbol
        elif not _is_int(index):
            raise TypeError(f"index should have type int if is_index, was {type(index)}")
        index = int(index)  # type: ignore[arg-type] # index is an int or a numpy integer at this point
        n_cols = self.ligand_target_matrix.shape[1]
        if not -n_cols <= index < n_cols:
            raise IndexError(
                f"column index out of bounds, {index} for ligand-target matrix of shape {self.ligand_target_matrix.shape}"
            )
        # a negative index counts from the last column, as for a list (the sparse indexing below needs index >= 0)
        if index < 0:
            index += n_cols
        if isinstance(self.ligand_target_matrix, np.ndarray):
            return self.ligand_target_matrix[:, index]  # pyright: ignore[reportArgumentType, reportCallIssue] # index is an int at this point
        else:  # csc_matrix or csc_array
            # the stored values of the column are data[start:end], in the rows indices[start:end]
            start = self.ligand_target_matrix.indptr[index]  # pyright: ignore[reportArgumentType, reportCallIssue] # index is an int at this point
            end = self.ligand_target_matrix.indptr[index + 1]  # pyright: ignore[reportOperatorIssue] # index is an int at this point
            col = np.zeros(shape=(self.ligand_target_matrix.shape[0],))
            col[self.ligand_target_matrix.indices[start:end]] = self.ligand_target_matrix.data[start:end]
            return col

    def evaluate_target_prediction(
        self,
        ligand: GeneSymbol | GeneCombination[GeneSymbol],
        response: dict[GeneSymbol, int],
        target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    ) -> dict[target_eval_metric_t, float]:
        """
        Evaluate how well the model (i.e. the inferred ligand-target probability scores) is able to predict the observed response
        to a ligand (e.g. the set of DE genes after treatment of cells by a ligand). It shows several classification evaluation
        metrics for the prediction.

        Parameters
        ----------
        ligand : gene_t
            the ligand of interest
        response : dict[gene_t, int]
            a dictionary indicating whether a target is a true target (1) of the possibly active ligand or not (0 or -1)
        target_evaluation_metrics : Iterable of string
            the target prediction evaluation metrics to compute

        Returns
        -------
        dict
            the evaluation metrics

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        nichenetpy.exception.NotInModelError
            if a ligand is not in the ligand-target matrix
        """
        _check_iterable(target_evaluation_metrics, "target_evaluation_metrics", "metric names")
        ligand = _as_ligand(ligand, "ligand")
        return self._evaluate_target_predictions((ligand,), response, target_evaluation_metrics)[0]

    def _evaluate_target_predictions(
        self,
        ligands: Iterable[GeneSymbol | GeneCombination[GeneSymbol]],
        response: dict[GeneSymbol, int],
        target_evaluation_metrics: Iterable[target_eval_metric_t],
    ) -> list[dict[target_eval_metric_t, float]]:
        # evaluate_target_prediction for several ligands and one response: the genes of the response are matched to
        # the ligand-target matrix once, instead of once per ligand (the results are the same)
        if not isinstance(response, dict):
            raise TypeError(f"response should have type dict, was {type(response)}")
        genes, rows = self._shared_genes(response.keys())
        resp = np.array([response[gene] for gene in genes], dtype=np.float64)
        rows = np.asarray(rows, dtype=np.intp)
        return [
            calculate_evaluation_metrics(
                self.get_col(_as_ligand(ligand, "ligand"), is_index=False)[rows], resp, target_evaluation_metrics
            )
            for ligand in ligands
        ]

    def _shared_genes(self, genes: Iterable[GeneSymbol]) -> tuple[list[GeneSymbol], list[int]]:
        # the genes that are both in genes and in the ligand-target matrix, sorted (predictions and responses are matched
        # in this order), and their rows in the ligand-target matrix
        shared = sorted(self._gene2index.keys() & genes)
        return shared, [self._gene2index[gene] for gene in shared]

    def predict_ligand_activities(
        self,
        geneset: Collection[GeneSymbol],
        background_expressed_genes: Collection[GeneSymbol],
        potential_ligands: Iterable[GeneSymbol | GeneCombination[GeneSymbol]],
        target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    ) -> dict[GeneSymbol | GeneCombination[GeneSymbol], dict[target_eval_metric_t, float]]:
        """
        Predict activities of ligands in regulating expression of a gene set of interest.
        Ligand activities are defined as how well they predict the observed transcriptional response (i.e. gene set) according
        to the NicheNet model.

        Parameters
        ----------
        geneset : Collection of gene_t
            the genes of which the expression is potentially affected by ligands from the interacting cell
        background_expressed_genes : Collection of gene_t
            the background, non-affected, genes (can contain the symbols of the affected genes as well)
        potential_ligands : Iterable of gene_t
            the potentially active ligands for which you want to compute ligand activities (the output is in this order,
            a set is sorted)
        target_evaluation_metrics : Iterable of string
            the target prediction evaluation metrics to compute

        Returns
        -------
        dict
            the ligand activity for each ligand

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        nichenetpy.exception.NotInModelError
            if a ligand is not in the ligand-target matrix
        """
        # used for every ligand
        target_evaluation_metrics = _as_metrics(target_evaluation_metrics, "target_evaluation_metrics")
        if not isinstance(geneset, Collection):
            raise TypeError(f"geneset should have type Collection, was {type(geneset)}")
        if not isinstance(background_expressed_genes, Collection):
            raise TypeError(
                f"background_expressed_genes should have type Collection, was {type(background_expressed_genes)}"
            )
        _check_iterable(potential_ligands, "potential_ligands", "ligands")
        if len(geneset) < 20 or len(geneset) > 2000:
            warnings.warn(
                f"It is recommended that the size of the gene set of interest is between 20 and 2000, was {len(geneset)}",
                stacklevel=2,
            )
        if len(background_expressed_genes) < 10 * len(geneset):
            warnings.warn(
                f"The background set is small compared to the geneset of interest, a background size of at least {10 * len(geneset)} is recommended, was {len(background_expressed_genes)}",
                stacklevel=2,
            )
        output: dict[GeneSymbol | GeneCombination[GeneSymbol], dict[target_eval_metric_t, float]] = {}
        # create the expected gene expression response vector
        response = {gene: 0 for gene in background_expressed_genes if gene not in geneset}
        for gene in geneset:
            response[gene] = 1
        # the genes are matched once (the same for every ligand), then the metrics are computed for each ligand
        genes, rows = self._shared_genes(response.keys())
        resp = np.array([response[gene] for gene in genes], dtype=np.float64)
        # a set is sorted: its order changes between Python processes, and the order of the output decides the order of
        # tied ligands when they're sorted by activity
        if isinstance(potential_ligands, (set, frozenset)):
            potential_ligands = sorted(potential_ligands, key=_ligand_sort_key)
        for ligand in potential_ligands:
            ligand = _as_ligand(ligand, "ligand")
            output[ligand] = calculate_evaluation_metrics(
                self.get_col(ligand, is_index=False)[rows], resp, target_evaluation_metrics
            )
        return output

    def predict_single_cell_ligand_activities(
        self,
        cells: Collection[str],
        expression_scaled: np.ndarray[Any, np.dtype[np.floating]],
        expression_scaled_rows: Collection[str],
        expression_scaled_cols: Collection[GeneSymbol],
        potential_ligands: Collection[GeneSymbol | GeneCombination[GeneSymbol]],
        quantile_cutoff: float = 0.975,
        calc_aupr: bool = True,
        calc_auroc: bool = True,
        calc_pearson: bool = True,
    ) -> pd.DataFrame:
        """
        Predict activities of ligands in regulating expression of a gene set of interest.
        Ligand activities are defined as how well they predict the observed transcriptional response (i.e. gene set) according
        to the NicheNet model.

        Parameters
        ----------
        cells : Collection of str
            the cells for which the ligand activities should be calculated
        expression_scaled : np.ndarray
            scaled expression matrix of single-cells
            (scaled such that high values indicate that a gene is stronger expressed in that cell compared to others)
        expression_scaled_rows : Iterable of str
            the names of the rows of expression_scaled
        expression_scaled_cols : Iterable of gene_t
            the names of the columns of expression_scaled
        potential_ligands : Collection of gene_t
            the genes of the potentially active ligands for which you want to define ligand activities (the rows of each
            cell are in this order, a set is sorted)
        quantile_cutoff : float
            the cutoff value used to compute the response vector
        calc_aupr : bool
            whether or not to compute the aupr score
        calc_auroc : bool
            whether or not to compute the auroc score
        calc_pearson : bool
            whether or not to compute the pearson score

        Returns
        -------
        pandas.DataFrame
            the ligand activities: a row per cell and ligand, with the columns "cell", "ligand" and the computed
            metrics ("aupr" and "aupr_corrected", "auroc", "pearson")

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        nichenetpy.exception.NotInModelError
            if a ligand is not in the ligand-target matrix
        """
        if not isinstance(cells, Collection):
            raise TypeError(f"cells should have type Collection[str], was {type(cells)}")
        if type(expression_scaled) is not np.ndarray:
            raise TypeError(f"expression_scaled should have type numpy.ndarray, was {type(expression_scaled)}")
        if not isinstance(expression_scaled_rows, Collection):
            raise TypeError(
                f"expression_scaled_rows should have type Collection[str], was {type(expression_scaled_rows)}"
            )
        if not isinstance(expression_scaled_cols, Collection):
            raise TypeError(
                f"expression_scaled_cols should have type Collection[gene_t], was {type(expression_scaled_cols)}"
            )
        if not isinstance(potential_ligands, Collection):
            raise TypeError(f"potential_ligands should have type Collection[gene_t], was {type(potential_ligands)}")
        if not _is_float(quantile_cutoff):
            raise TypeError(f"quantile_cutoff should have type float, was {type(quantile_cutoff)}")
        if type(calc_aupr) is not bool:
            raise TypeError(f"calc_aupr should have type bool, was {type(calc_aupr)}")
        if type(calc_auroc) is not bool:
            raise TypeError(f"calc_auroc should have type bool, was {type(calc_auroc)}")
        if type(calc_pearson) is not bool:
            raise TypeError(f"calc_pearson should have type bool, was {type(calc_pearson)}")
        # the names must describe the matrix: a name is looked up as a row or column of expression_scaled
        if (len(expression_scaled_rows), len(expression_scaled_cols)) != expression_scaled.shape:
            raise ValueError(
                f"expression_scaled has shape {expression_scaled.shape}, but there are {len(expression_scaled_rows)} "
                f"row names and {len(expression_scaled_cols)} column names"
            )
        row2id = dict(zip(expression_scaled_rows, range(len(expression_scaled_rows)), strict=True))
        # the genes shared by the expression matrix and the model are the same for every cell and ligand, so they're
        # matched once: their rows in the ligand-target matrix and their columns in the expression matrix
        col2id = dict(zip(expression_scaled_cols, range(len(expression_scaled_cols)), strict=True))
        # a duplicated name would point to only one of its rows or columns
        if len(row2id) != len(expression_scaled_rows) or len(col2id) != len(expression_scaled_cols):
            raise ValueError("expression_scaled_rows and expression_scaled_cols should not contain duplicates")
        genes, model_rows = self._shared_genes(col2id.keys())
        expression_cols = [col2id[gene] for gene in genes]
        # a set is sorted: its order changes between Python processes
        if isinstance(potential_ligands, (set, frozenset)):
            potential_ligands = sorted(potential_ligands, key=_ligand_sort_key)
        predictions = {ligand: self.get_col(ligand, is_index=False)[model_rows] for ligand in potential_ligands}
        # only the lists of the computed metrics are filled and returned
        aupr: list[float] = []
        aupr_corrected: list[float] = []
        auroc: list[float] = []
        pearson: list[float] = []
        for cell in cells:
            if cell not in row2id:
                raise ValueError(f"the cell {cell!r} is not in expression_scaled_rows")
            expression = np.asarray(expression_scaled[row2id[cell], :]).ravel()
            # the response: whether the gene is in the top (1 - quantile_cutoff) of the cell's expression
            qt = np.quantile(expression, quantile_cutoff)
            resp = (expression[expression_cols] >= qt).astype(int)
            for ligand in potential_ligands:
                pred = predictions[ligand]
                if calc_aupr:
                    aupr.append(calculate_aupr(resp, pred))
                    aupr_corrected.append(aupr[-1] - sum(resp) / len(resp))
                if calc_auroc:
                    auroc.append(calculate_auroc(resp, pred))
                if calc_pearson:
                    pearson.append(pearsonr(resp, pred).statistic)
        output: dict[str, Iterable[Any]] = {
            "cell": chain(*(repeat(cell, len(potential_ligands)) for cell in cells)),
            "ligand": chain(*repeat(potential_ligands, len(cells))),
        }
        if calc_aupr:
            output["aupr"] = aupr
            output["aupr_corrected"] = aupr_corrected
        if calc_auroc:
            output["auroc"] = auroc
        if calc_pearson:
            output["pearson"] = pearson
        return pd.DataFrame(output)

    def get_weighted_ligand_target_links(
        self, ligand: GeneSymbol | GeneCombination[GeneSymbol], geneset: Iterable[GeneSymbol], n: int = 250
    ) -> dict[str, Any]:
        """
        Infer active ligand target links between possible ligands and genes belonging to a gene set of interest: consider the intersect between the top n targets of a ligand and the gene set.

        Parameters
        ----------
        ligand : gene_t
            the gene symbol of the potentially active ligand for which you want to find target genes
        geneset : Iterable of gene_t
            the genes for which the expression is potentially affected by ligands from the interacting cell
        n : int
            the top n of targets per ligand that will be considered (0 gives no targets), defaults to 250

        Returns
        -------
        dict
            dictionary which contains:
            the input ligand, the target genes and the regulatory potential scores between the ligand and each target

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        nichenetpy.exception.NotInModelError
            if a ligand is not in the ligand-target matrix
        """
        ligand = _as_ligand(ligand, "ligand")
        _check_iterable(geneset, "geneset", "gene symbols")
        if not _is_int(n):
            raise TypeError(f"n should have type int, was {type(n)}")
        n = int(n)
        if n < 0:
            raise ValueError(f"n should be at least 0, was {n}")
        slc = self.ligand_target_matrix[:, self.ligand2index(ligand)]
        if not isinstance(slc, np.ndarray):
            slc = np.ravel(slc.toarray())
        if n == 0:
            targets = []
        elif n < self.ligand_target_matrix.shape[0]:
            k = self.ligand_target_matrix.shape[0] - n
            top_n_score = np.partition(slc, k)[k]
            targets = sorted(
                {e[0] for e in zip(self._row_names, slc, strict=True) if e[1] >= top_n_score}.intersection(geneset)
            )
        else:
            targets = sorted({e[0] for e in zip(self._row_names, slc, strict=True)}.intersection(geneset))
        if len(targets) == 0:
            return {"ligand": ligand, "target": None, "weight": None}
        else:
            return {
                "ligand": ligand,
                "target": targets,
                "weight": [
                    self.ligand_target_matrix[self.gene2index(target), self.ligand2index(ligand)] for target in targets
                ],
            }

    def replace_zero_col_by_noisy_scores(self, random_state: int | np.random.Generator | None = None) -> None:
        """
        Replace zero columns with a very low noisy random score.
        The noise is uniform between 0 and the smallest positive score of the matrix (as in NicheNetR).

        Parameters
        ----------
        random_state : int or numpy.random.Generator or None
            seed or generator for the noise; with the same seed the noise is reproducible, and the same for a dense and
            a sparse ligand-target matrix.
            If None, numpy's global random state is used (`numpy.random.seed`).

        Raises
        ------
        TypeError
            if random_state has the wrong type
        ValueError
            if the ligand-target matrix has no positive score (the noise has no range to be drawn from)

        Notes
        -----
        A dense ligand-target matrix (numpy.ndarray) is changed in place: the predictor doesn't copy the matrix it was
        created with, so the zero columns of the caller's array are filled as well. A sparse matrix is replaced by a
        new matrix, the caller's matrix is left unchanged.
        """
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer, np.random.Generator))
        ):
            raise TypeError(
                f"random_state should have type int, numpy.random.Generator or None, was {type(random_state)}"
            )
        # np.random.uniform draws from the global random state, a Generator has the same uniform method
        uniform = np.random.uniform if random_state is None else np.random.default_rng(random_state).uniform
        if isinstance(self.ligand_target_matrix, np.ndarray):
            mat = self.ligand_target_matrix
            # smallest positive score, the noise stays below every real score
            positive = mat[mat > 0]
            if positive.size == 0:
                raise ValueError(_NO_POSITIVE_SCORE)
            m = positive.min()
            # indices of the all-zero columns (no non-zero value)
            zero_cols = np.flatnonzero(_count_nonzero(mat, axis=0) == 0)
            if zero_cols.size > 0:
                # in place, keeps the memory order (column-major) of the matrix
                mat[:, zero_cols] = uniform(0, m, size=(mat.shape[0], zero_cols.size))
        else:
            if isinstance(self.ligand_target_matrix, (csr_matrix, csr_array)):
                # column operations are slow on row-major matrices (and the ligand-target matrix should be column-major)
                warnings.warn(
                    "Converted ligand-target matrix to column-major sparse matrix. (NicheNet analysis is faster in column-major format)",
                    stacklevel=2,
                )
            mat = self.ligand_target_matrix.tocsc()
            # smallest positive score: explicitly stored zeros must not lower the noise range to 0
            positive = mat.data[mat.data > 0]
            if positive.size == 0:
                raise ValueError(_NO_POSITIVE_SCORE)
            m = positive.min()
            # all-zero columns have no (non-zero) stored values, so they have to be added as new entries
            zero_cols = np.flatnonzero(_count_nonzero(mat, axis=0) == 0)
            if zero_cols.size > 0:
                # build a sparse noise matrix in coordinate form ((values, (rows, cols))) with an entry for every
                # (row, zero column) combination, row by row as the dense case fills them, so the same seed gives the
                # same noise for every matrix type; e.g. n_rows = 3 and zero_cols = [1, 4]:
                #   rows = [0, 0, 1, 1, 2, 2]  (np.repeat: each row index, once per zero column)
                #   cols = [1, 4, 1, 4, 1, 4]  (np.tile: the zero column indices, once per row)
                n_rows = mat.shape[0]
                rows = np.repeat(np.arange(n_rows), zero_cols.size)
                cols = np.tile(zero_cols, n_rows)
                noise = uniform(0, m, size=rows.size)
                # the noise matrix only has entries in the zero columns, so the other columns are left unchanged
                mat = mat + type(mat)((noise, (rows, cols)), shape=mat.shape)
            self.ligand_target_matrix = mat

    def gene_presence(self, genes: Collection[GeneSymbol]) -> float:
        """
        Calculate the ratio of genes that are present in the ligand-target matrix

        Parameters
        ----------
        genes : Collection of gene_t
            the genes to check for (a gene that occurs more than once is counted once)

        Returns
        -------
        float
            the ratio of the distinct genes that are present in the ligand-target matrix

        Raises
        ------
        TypeError
            if genes is a str or not a Collection
        ValueError
            if genes is empty
        """
        return _presence(self.get_genes(), genes, "genes")

    def ligand_presence(self, ligands: Collection[GeneSymbol]) -> float:
        """
        Calculate the ratio of ligands that are present in the ligand-target matrix

        Parameters
        ----------
        ligands : Collection of gene_t
            the ligands to check for (a ligand that occurs more than once is counted once)

        Returns
        -------
        float
            the ratio of the distinct ligands that are present in the ligand-target matrix

        Raises
        ------
        TypeError
            if ligands is a str or not a Collection
        ValueError
            if ligands is empty
        """
        return _presence(self.get_ligands(), ligands, "ligands")


def _presence(known: set, names: Collection, name: str) -> float:
    # the ratio of the distinct names that are in known, see LigandActivityPredictor.gene_presence and ligand_presence
    if isinstance(names, str) or not isinstance(names, Collection):
        raise TypeError(f"{name} should be a Collection of gene_t (not a str), was {type(names)}")
    # Python str/int names for a numpy array or pandas object, as the names of the predictor
    distinct = set(names.tolist() if isinstance(names, (np.ndarray, pd.Index, pd.Series)) else names)
    # the ratio of an empty collection has no meaning
    if len(distinct) == 0:
        raise ValueError(f"{name} is empty")
    return len(known.intersection(distinct)) / len(distinct)


def assess_rf_class_probabilities(
    folds: int,
    geneset: Collection[GeneSymbol],
    background_expressed_genes: Collection[GeneSymbol],
    ligands_oi: Iterable[GeneSymbol],
    predictor: LigandActivityPredictor[GeneSymbol],
    ntrees: int = 1000,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Assess probability that a target gene belongs to the geneset based on a multi-ligand random forest model (with cross-validation).
    Target genes and background genes will be split in different groups in a stratified way.

    Parameters
    ----------
    folds : int
        how many folds should be used
    geneset : set of gene_t
        the genes for which the expression is potentially affected by ligands from the interacting cell
    background_expressed_genes : set of gene_t
        the background, non-affected, genes (can contain the symbols of the affected genes as well)
    ligands_oi : Iterable of gene_t
        the ligands you want to build the multi-ligand random forest with (a set is sorted, the order of the ligands
        is the order of the features of the random forests)
    predictor : LigandActivityPredictor
        the ligand-activity predictor which contains the ligand-target matrix
    ntrees : int
        the amount of trees in the random forest
    random_state : int or None
        seed for the fold splits and the random forests; with the same seed the results are reproducible

    Returns
    -------
    pandas.DataFrame
        A dataframe with columns: "gene", "response", "prediction".
        Response indicates whether the gene belongs to the geneset of interest, prediction gives the probability this gene
        belongs to the geneset according to the random forest model.

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid
    nichenetpy.exception.NotInModelError
        if a ligand is not in the ligand-target matrix
    """
    if not _is_int(folds):
        raise TypeError(f"folds should have type int, was {type(folds)}")
    folds = int(folds)
    if not isinstance(geneset, Collection):
        raise TypeError(f"geneset should have type Collection[gene_t], was {type(geneset)}")
    if not isinstance(background_expressed_genes, Collection):
        raise TypeError(
            f"background_expressed_genes should have type Collection[gene_t], was {type(background_expressed_genes)}"
        )
    _check_iterable(ligands_oi, "ligands_oi", "ligands")
    if not isinstance(predictor, LigandActivityPredictor):
        raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
    if not _is_int(ntrees):
        raise TypeError(f"ntrees should have type int, was {type(ntrees)}")
    ntrees = int(ntrees)
    if random_state is not None and not _is_int(random_state):
        raise TypeError(f"random_state should have type int or None, was {type(random_state)}")
    if random_state is not None:
        random_state = int(random_state)
    # new sets, so the caller's sets aren't modified
    known_genes = predictor.get_genes()
    geneset_known = set(geneset) & known_genes
    background_known = (set(background_expressed_genes) & known_genes) - geneset_known
    # the ligand columns are the same in every fold (ligands_oi may be a generator, which can only be used once); a set
    # is sorted: the order of the features changes the random forests, and a set of strings has a different order in
    # every Python process, which would change the results even with the same random_state
    if isinstance(ligands_oi, (set, frozenset)):
        ligands_oi = sorted(ligands_oi)
    ligand_ids = [predictor.ligand2index(ligand) for ligand in ligands_oi]
    # sorted: a set of strings has a different order in every Python session, which would change the folds even with
    # the same random_state
    background_expressed_genes = np.array([[e] for e in sorted(background_known)])
    geneset = np.array([[e] for e in sorted(geneset_known)])
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    geneset_predictions_all = []
    for beg_split, geneset_split in zip(kf.split(background_expressed_genes), kf.split(geneset), strict=True):
        geneset_train, geneset_test = geneset_split
        beg_train, beg_test = beg_split
        row_names, res = zip(
            *chain(
                ((geneset[id][0], 1) for id in geneset_train),
                ((background_expressed_genes[id][0], 0) for id in beg_train),
            ),
            strict=True,
        )
        pred_mat = subset_matrix(
            predictor.ligand_target_matrix,
            rows=[predictor.gene2index(gene) for gene in row_names],
            cols=ligand_ids,
        )
        # random forest trained on some genes
        # predicts if the gene is differentially expressed based on the regulatory potential scores of the ligands of interest
        rf = RandomForestClassifier(n_estimators=ntrees, random_state=random_state)
        rf.fit(X=pred_mat, y=res)  # TODO: test this
        row_names, res = zip(
            *chain(
                ((geneset[id][0], 1) for id in geneset_test),
                ((background_expressed_genes[id][0], 0) for id in beg_test),
            ),
            strict=True,
        )
        pred_mat = subset_matrix(
            predictor.ligand_target_matrix,
            rows=[predictor.gene2index(gene) for gene in row_names],
            cols=ligand_ids,
        )
        # prediction for the remaining genes
        pred = rf.apply(pred_mat)  # TODO: test this
        # the amount of trees that predict that the gene is differentially expressed (for each gene)
        score = [
            sum(
                rf.estimators_[j].classes_[np.argmax(rf.estimators_[j].tree_.value[pred[i, j]])]
                for j in range(pred.shape[1])
            )
            / pred.shape[1]
            for i in range(pred.shape[0])
        ]
        geneset_predictions_all.append(pd.DataFrame({"gene": row_names, "response": res, "prediction": score}))
    return pd.concat(geneset_predictions_all)
