from __future__ import annotations  # Series[T] typehint can throw an Error at runtime

import warnings
from collections.abc import Iterable, Sequence
from math import erfc, sqrt
from typing import Any, Literal, overload

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csc_array, csc_matrix
from scipy.stats import rankdata, t

from nichenetpy.ann_utils import _gene2index
from nichenetpy.typing import GeneSymbol, _is_float, nichenet_matrix, validate_matrix_type
from nichenetpy.utils import subset_matrix


def _rank_cells(
    mat: nichenet_matrix, cell_groups: Sequence[str] | pd.Series[str], tie_correction: bool = True
) -> tuple[list[list[float]], Sequence[Sequence[str]], list[int]]:
    if type(cell_groups) is pd.Series:
        # indexing series is slow and deprecated (warning is thrown)
        cell_groups = cell_groups.tolist()
    if not isinstance(mat, (csc_matrix, csc_array)):
        mat = csc_array(mat)
    if (mat.data == 0).any():
        # explicitly stored zeros would be ranked above the implicit zeros, remove them from a copy (the caller's
        # matrix is not changed)
        warnings.warn(
            "the matrix contains explicitly stored zeros, they are removed from a copy of the matrix before ranking "
            "(call eliminate_zeros() on the matrix beforehand to avoid the copy)",
            stacklevel=3,
        )
        mat = mat.copy()
        mat.eliminate_zeros()
    output = []
    group_mat = []
    nrows, ncols = mat.shape
    # the sum of t^3 - t over the groups of t tied values, per gene; Python ints, so it is exact at any number of cells
    # (a float can't represent n^3 exactly from about 208,000 cells on)
    tie_stat = [0] * ncols
    # for each gene
    for ci in range(ncols):
        ranks = []
        # the row indices of non-zero elements
        indices_non_zero = mat.indices[mat.indptr[ci] : mat.indptr[ci + 1]]
        values_non_zero = mat.data[mat.indptr[ci] : mat.indptr[ci + 1]]
        # reorder the groups of the cells so it matches the ranking
        groups_sorted: Sequence[str]
        non_zero: Sequence[float]
        if len(values_non_zero) > 0:
            groups_sorted, non_zero = zip(
                *sorted(
                    zip((cell_groups[int(i)] for i in indices_non_zero), values_non_zero, strict=True),
                    key=lambda x: x[1],
                ),
                strict=True,
            )
        else:
            non_zero = []
            groups_sorted = []
        n_zero = int(nrows - (mat.indptr[ci + 1] - mat.indptr[ci]))
        if tie_correction:
            tie_stat[ci] += (n_zero**2 - 1) * n_zero
        n_neg = 0
        while n_neg < len(non_zero) and non_zero[n_neg] < 0:
            n_neg += 1
        indices_non_zero = set(indices_non_zero)
        group_mat.append(groups_sorted)
        # original rank for a value of 0 (ranks will be translated to get a 0-rank for 0-values)
        # compute average using gaussian summation (the +1 has been moved into the division)
        zero_rank = 0 if n_zero == 0 else n_neg + (n_zero + 1) / 2
        # compute the rank of each cell
        # negative
        i = 0
        while i < n_neg:
            n_tied = 1
            while i + n_tied < n_neg and non_zero[i] == non_zero[i + n_tied]:
                n_tied += 1
            if tie_correction and n_tied > 1:
                tie_stat[ci] += (n_tied**2 - 1) * n_tied
            # compute average using gaussian summation
            rank = i + 1 + (n_tied - 1) / 2 - zero_rank
            for _ in range(n_tied):
                ranks.append(rank)
            i += n_tied
        # positive
        i = n_neg
        while i < len(non_zero):
            n_tied = 1
            while i + n_tied < len(non_zero) and non_zero[i] == non_zero[i + n_tied]:
                n_tied += 1
            if tie_correction and n_tied > 1:
                tie_stat[ci] += (n_tied**2 - 1) * n_tied
            # compute average using gaussian summation
            rank = n_zero + i + 1 + (n_tied - 1) / 2 - zero_rank
            for _ in range(n_tied):
                ranks.append(rank)
            i += n_tied
        output.append(ranks)
    return (output, group_mat, tie_stat)


@overload
def wilcoxon_rank_sum_test(
    ann: AnnData,
    groupby: str,
    as_dataframe: Literal[False] = False,
    tie_correction: bool = True,
    layer: str | None = "data",
    genes: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol] | None = None,
) -> dict[str, list[float]]: ...


@overload
def wilcoxon_rank_sum_test(
    ann: AnnData,
    groupby: str,
    as_dataframe: Literal[True],
    tie_correction: bool = True,
    layer: str | None = "data",
    genes: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol] | None = None,
) -> pd.DataFrame: ...


@overload
def wilcoxon_rank_sum_test(
    ann: AnnData,
    groupby: str,
    as_dataframe: bool = False,
    tie_correction: bool = True,
    layer: str | None = "data",
    genes: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol] | None = None,
) -> pd.DataFrame | dict[str, list[float]]: ...


def wilcoxon_rank_sum_test(
    ann: AnnData,
    groupby: str,
    as_dataframe: bool = False,
    tie_correction: bool = True,
    layer: str | None = "data",
    genes: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol] | None = None,
) -> pd.DataFrame | dict[str, list[float]]:
    """
    Perform the wilcoxon rank sum test and return the p-values

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    groupby : str
        the column to group by; cells without a value (NaN) are left out, with a warning
    as_dataframe : bool
        if True, a pandas DataFrame is returned
    tie_correction : bool
        if True, tie correction is performed
    layer : str or None
        the layer of the AnnData object to use
    genes : Sequence of gene_t, numpy.ndarray of gene_t, pandas.Index of gene_t or None
        if provided, only consider these genes; a gene whose name occurs more than once in the var_names can't be
        selected

    Returns
    -------
    pandas.DataFrame or dict
        the p-value (float) for each gene (rows) and group (columns), or a dict with for each group the list of
        p-values (in the order of the genes); a gene with the same value in every cell (e.g. 0 everywhere) and a group
        that contains every cell get p-value 1

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid
        if a gene of genes occurs more than once in the var_names

    Notes
    -----
    implementation based on https://github.com/bnprks/BPCells

    a gene with the same value in every cell has no difference between the groups: the statistic equals its mean and
    its variance is 0 (with tie correction), so the p-value is 1, as in limma's rankSumTestWithCorrelation (and
    `wilcoxon_rank_sum_test_with_correlation`); scipy.stats.mannwhitneyu gives NaN there

    please make sure the optional "genes" argument does not contain duplicates
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should have type AnnData, was {type(ann)}")
    if not isinstance(groupby, str):
        raise TypeError(f"groupby should have type str, was {type(groupby)}")
    if type(as_dataframe) is not bool:
        raise TypeError(f"as_dataframe should have type bool, was {type(as_dataframe)}")
    if type(tie_correction) is not bool:
        raise TypeError(f"tie_correction should have type bool, was {type(tie_correction)}")
    if layer is not None:
        if not isinstance(layer, str):
            raise TypeError(f"layer should have type str, was {type(layer)}")
        if layer not in ann.layers:
            raise ValueError(f"There is no layer '{layer}' in the AnnData object")
    if groupby not in ann.obs.columns:
        raise ValueError(f"There is no column '{groupby}' in the AnnData object")
    cell_groups = ann.obs[groupby]
    # cells without a group (NaN) are left out: they're in no group and not in the other cells of a group either
    missing = cell_groups.isna().to_numpy()
    if missing.any():
        warnings.warn(
            f"{int(missing.sum())} cells without a value in the column '{groupby}' are left out", stacklevel=2
        )
        cell_groups = cell_groups[~missing]
    group_sizes = dict(cell_groups.value_counts())
    n_total = len(cell_groups)
    # the p-values per group, as a dataframe when as_dataframe
    pvals: dict[str, list[float]] | pd.DataFrame
    pvals = {}
    if layer is None:
        validate_matrix_type(ann.X, f"ann.X should be of type nichenet_matrix, was {type(ann.X)}", "ann.X")
        mat = ann.X
    else:
        mat = ann.layers[layer]
        validate_matrix_type(
            mat, f"the selected layer should be of type nichenet_matrix, was {type(mat)}", "the selected layer"
        )
    if genes is None:
        genes = ann.var_names
    else:
        # any ordered sequence of genes (list, tuple, numpy array, pandas Index), not a str (one gene per character)
        if isinstance(genes, str) or not isinstance(genes, (Sequence, np.ndarray, pd.Index)):
            raise TypeError(f"genes should be a Sequence, numpy.ndarray or pandas.Index of gene_t, was {type(genes)}")
        genes = genes.tolist() if isinstance(genes, (np.ndarray, pd.Index)) else list(genes)
        gene2index = _gene2index(ann.var_names, genes)  # pyright: ignore[reportArgumentType] # correct, genes is a list here (pyright keeps the declared type of a parameter)
        mat = subset_matrix(mat, cols=[gene2index[gene] for gene in genes])  # type: ignore[arg-type] # mat is type checked
    if missing.any():
        mat = subset_matrix(mat, rows=np.flatnonzero(~missing))  # type: ignore[arg-type] # mat is type checked
    ranks, sorted_groups, tie_stats = _rank_cells(mat, cell_groups, tie_correction=tie_correction)  # type: ignore[arg-type] # mat is type checked
    rank_sums = {}
    # for each gene
    for ranking, groups, tie_stat in zip(ranks, sorted_groups, tie_stats, strict=True):
        for group in group_sizes.keys():
            rank_sums[group] = 0.0
        for rank, group in zip(ranking, groups, strict=True):
            rank_sums[group] += rank
        total_rank = sum(rank_sums.values())
        # for each group
        for group in rank_sums.keys():
            # test statistic
            n_group = group_sizes[group]
            n_other = n_total - n_group
            rank_offset = (n_total + 1) / 2 - (total_rank / n_total)
            u_group = rank_sums[group] + n_group * (rank_offset - (n_group + 1) / 2)
            u_other = total_rank - rank_sums[group] + n_other * (rank_offset - (n_other + 1) / 2)
            u = max(u_group, u_other)
            u_mean = n_group * n_other / 2
            # (n + 1 - tie_stat / (n (n - 1))) computed exactly in integers before dividing, so it is exactly 0 for a
            # gene with the same value in every cell
            # (a single cell: the group contains every cell, the variance is 0)
            tie_term = (
                ((n_total + 1) * n_total * (n_total - 1) - tie_stat) / (n_total * (n_total - 1)) if n_total > 1 else 0.0
            )
            u_std = sqrt(u_mean / 6 * tie_term)
            continuity_correction = 0.5 if u > u_mean else 0
            # variance 0: every cell has the same value, or the group contains every cell (there are no other cells)
            if u_std == 0:
                pval = 1.0
            else:
                z_score = (u - continuity_correction - u_mean) / u_std
                pval = erfc(z_score / sqrt(2))
            if group in pvals:
                pvals[group].append(pval)
            else:
                pvals[group] = [pval]
    if as_dataframe:
        pvals = pd.DataFrame(pvals, index=genes)  # pyright: ignore[reportArgumentType] # this behaves as expected
        pvals.index.name = "gene"
    return pvals


def wilcoxon_rank_sum_test_with_correlation(
    index: Iterable[int] | Iterable[bool],
    statistics: Sequence[float] | np.ndarray[tuple[int], np.dtype[np.floating]],
    correlation: float = 0,
    df: float = np.inf,
) -> tuple[float, float]:
    """
    Rank sum test as for two-sample Wilcoxon-Mann-Whitney test, but allowing for correlation between members of test set.

    Parameters
    ----------
    index : Iterable of int or Iterable of bool
        indices or mask of the test group
    statistics : Sequence of float or 1-D numpy.ndarray of float
        the values of the test statistic
    correlation : float
        The average correlation between cases in the test group.
        Cases in the second group are assumed independent of each other and other the first group.
    df : float
        the degrees of freedom which the correlation has been estimated

    Returns
    -------
    float
        lower tail p-value (alternative: the statistics of the test group are smaller), "less" in limma
    float
        upper tail p-value (alternative: the statistics of the test group are larger), "greater" in limma

    Raises
    ------
    TypeError
        if the arguments have the wrong type

    Notes
    -----
    implementation based on https://github.com/gangwug/limma/blob/master/R/rankSumTestWithCorrelation.R
    """
    if not isinstance(index, Iterable):
        raise TypeError(f"index should have type Iterable[int] or Iterable[bool], was {type(index)}")
    if not isinstance(statistics, Iterable):
        raise TypeError(f"statistics should have type Iterable[float], was {type(statistics)}")
    if not _is_float(correlation):
        raise TypeError(f"correlation should have type float, was {type(correlation)}")
    if not _is_float(df):
        raise TypeError(f"df should have type float, was {type(df)}")
    # a numpy array is used as it is (no copy per call), anything else (a list, tuple or generator) is converted once;
    # the dtype tells a mask (bool) from positions (int)
    index = np.asarray(index if isinstance(index, (list, tuple, np.ndarray)) else list(index))
    ranks, adjustment = _ranks_and_tie_adjustment(statistics)
    return _rank_sum_test_with_correlation(ranks, adjustment, index, correlation, df)


def _ranks_and_tie_adjustment(
    statistics: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], float]:
    # the ranks of the statistics (ties get their average rank) and the tie adjustment of the variance; they only depend
    # on the statistics, so they're computed once when several groups are tested against the same statistics
    n = len(statistics)
    ranks = rankdata(statistics, method="average")
    # the size of each group of tied values (tied values have the same average rank)
    ties = np.unique(ranks, return_counts=True)[1].astype(float)
    adjustment = float(np.sum(ties * (ties + 1) * (ties - 1))) / (n * (n + 1) * (n - 1))
    return ranks, adjustment


def _rank_sum_test_with_correlation(
    ranks: np.ndarray[Any, np.dtype[np.floating]],
    adjustment: float,
    index: np.ndarray[Any, np.dtype[np.bool_ | np.integer]],
    correlation: float = 0,
    df: float = np.inf,
) -> tuple[float, float]:
    # the test of the group given by index (a mask or positions) with the ranks and the tie adjustment of
    # _ranks_and_tie_adjustment, see wilcoxon_rank_sum_test_with_correlation
    # all statistics tied (adjustment 1): limma's variance is 0 and the rank sum equals its mean, so the continuity
    # correction gives z = +inf and -inf, and both tails are 1
    if adjustment >= 1:
        return (1.0, 1.0)
    n = len(ranks)
    r1 = ranks[index]
    n1 = len(r1)
    n2 = n - n1
    u = n1 * n2 + n1 * (n1 + 1) / 2 - float(np.sum(r1))
    mu = n1 * n2 / 2
    if correlation == 0 or n1 == 1:
        sigma2 = n1 * n2 * (n + 1) / 12
    else:
        sigma2 = (
            1.57079633 * n1 * n2
            + 0.523598776 * n1 * n2 * (n2 - 1)
            + np.arcsin(correlation / 2) * n1 * (n1 - 1) * n2 * (n2 - 1)
            + np.arcsin((correlation + 1) / 2) * n1 * (n1 - 1) * n2
        ) / (2 * np.pi)
    sigma2 *= 1 - adjustment
    zlowertail = (u + 0.5 - mu) / sqrt(sigma2)
    zuppertail = (u - 0.5 - mu) / sqrt(sigma2)
    # as limma: less = pt(zuppertail, lower.tail = FALSE), greater = pt(zlowertail);
    # t.sf is 1 - t.cdf without the loss of precision for small p-values
    return (t.sf(zuppertail, df), t.cdf(zlowertail, df))
