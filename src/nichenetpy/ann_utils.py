from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, overload

import numpy as np
import pandas as pd
from anndata import AnnData

from nichenetpy.typing import GeneSymbol, _as_gene, _check_iterable, nichenet_matrix, validate_matrix_type
from nichenetpy.utils import subset_matrix


def _as_gene_sequence(genes: Iterable[GeneSymbol]) -> Sequence[GeneSymbol]:
    # the genes are used more than once and as a sequence (their order, len, a pandas index): a set is sorted (it has
    # no fixed order), anything else that isn't a sequence (e.g. a generator) is stored in a list
    if isinstance(genes, (set, frozenset)):
        return sorted(genes)
    if isinstance(genes, (Sequence, np.ndarray, pd.Index)):
        return genes  # type: ignore[return-value] # a numpy array or pandas Index of genes behaves as a Sequence
    return list(genes)


def _gene2index(var_names: pd.Index[GeneSymbol], genes: Iterable[GeneSymbol]) -> dict[GeneSymbol, int]:
    # the position of each gene in var_names; a name that occurs more than once in var_names is ambiguous, so a gene of
    # genes with such a name raises a ValueError (other genes can be selected)
    gene2index = dict(zip(var_names.tolist(), range(len(var_names)), strict=True))
    if len(gene2index) < len(var_names):
        duplicated = set(var_names[var_names.duplicated()].tolist())
        genes = genes.tolist() if isinstance(genes, (np.ndarray, pd.Index)) else genes
        ambiguous = sorted({gene for gene in genes if gene in duplicated}, key=str)
        if len(ambiguous) > 0:
            raise ValueError(
                f"the genes {ambiguous} occur more than once in the var_names of the AnnData object (e.g. "
                "ann.var_names_make_unique() makes them unique)"
            )
    return gene2index


def _subset_layer(
    ann: AnnData, layer: str, features: Iterable[GeneSymbol], gene2index: dict[GeneSymbol, int] | None = None
) -> tuple[nichenet_matrix, Sequence[GeneSymbol]]:
    sel_layer = ann.layers[layer]
    validate_matrix_type(
        sel_layer, f"the selected layer should be of type nichenet_matrix, was {type(sel_layer)}", "the selected layer"
    )
    features = _as_gene_sequence(features)
    if gene2index is None:
        gene2index = _gene2index(ann.var_names, features)
    ids = [gene2index[gene] for gene in features]
    return (subset_matrix(sel_layer, cols=ids), features)  # type: ignore[arg-type] # sel_layer is type checked


@overload
def subset_ann(
    ann: AnnData,
    val: str | Iterable[str],
    genes: Iterable[GeneSymbol] | None = None,
    layers: Iterable[str | None] | None = None,
    val_col: str = "celltype",
    subset_X: bool = True,
) -> AnnData: ...


@overload
def subset_ann(
    ann: AnnData,
    val: str | Iterable[str] | None = None,
    *,
    genes: Iterable[GeneSymbol],
    layers: Iterable[str | None] | None = None,
    val_col: str = "celltype",
    subset_X: bool = True,
) -> AnnData: ...


@overload
def subset_ann(  # if val and genes are not provided, it should be this overload
    ann: AnnData,
    val: None = None,
    genes: None = None,
    layers: Iterable[str | None] | None = None,
    val_col: str = "celltype",
    subset_X: bool = True,
) -> None: ...


def subset_ann(
    ann: AnnData,
    val: str | Iterable[str] | None = None,
    genes: Iterable[GeneSymbol] | None = None,
    layers: Iterable[str | None] | None = None,
    val_col: str = "celltype",
    subset_X: bool = True,
) -> AnnData | None:
    """
    Subsets the cells and/or genes of an AnnData object.

    Parameters
    ----------
    ann : AnnData
        the AnnData object to subset
    val : str or Iterable of str or None
        the values to subset by
    genes : Iterable of gene_t or None
        the genes to select; a gene whose name occurs more than once in the var_names can't be selected
    layers : Iterable of str or None
        the layers to subset, if None all layers are subsetted
        layers that aren't subsetted won't be present in the output
    val_col : str
        the name of the column in obs that contains the values to subset by
    subset_X : bool
        whether or not to subset X; if False, the output has no X (this saves the time and memory of subsetting X when
        only the layers are needed)

    Returns
    -------
    AnnData or None
        the subsetted AnnData object

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid
        if a gene of genes occurs more than once in the var_names
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    if not isinstance(ann.obs, pd.DataFrame):
        raise TypeError(f"ann.obs should be of type pandas.DataFrame, was {type(ann.obs)}")
    if val_col is not None and not isinstance(val_col, str):
        raise TypeError(f"val_col should be of type str, was {type(val_col)}")
    if genes is not None:
        _check_iterable(genes, "genes", "gene symbols")
    if layers is None:
        layers = [key for key in ann.layers.keys() if key is not None]
    else:
        _check_iterable(layers, "layers", "layer names")
    # the selected cells (None if the cells aren't subsetted) and the selected values of val_col
    cells_oi: pd.DataFrame | None = None
    selected_vals: set[Any] = set()
    if val is None:
        row_ids = None
    else:
        # a single value or an Iterable of values
        if isinstance(val, str) or not isinstance(val, Iterable):
            selected_vals = {_as_gene(val, "val")}
        else:
            selected_vals = set(val)
        try:
            # the positions of the selected cells (by position, a cell name can occur more than once)
            row_ids = np.flatnonzero(ann.obs[val_col].isin(selected_vals).to_numpy())
        except KeyError as error:
            raise ValueError(f"There is no column '{val_col}' in the AnnData object") from error
        if len(row_ids) == 0:
            raise ValueError(f"'{val}' not present in the column '{val_col}' of the AnnData object")
        # copy, the categories of val_col are changed below (on a view this would change ann.obs or give a warning)
        cells_oi = ann.obs.iloc[row_ids].copy()
    if genes is None:
        col_ids = None
    else:
        # used twice: for the columns and the var_names
        genes = _as_gene_sequence(genes)
        gene2index = _gene2index(ann.var_names, genes)
        try:
            col_ids = [gene2index[gene] for gene in genes]
        except KeyError as error:
            raise ValueError(f"The gene '{error.args[0]}' is not present in the AnnData object") from error
    if row_ids is None and col_ids is None:
        return None
    new_layers = {}
    for layer in layers:
        mat = ann.layers[layer]
        validate_matrix_type(
            mat, f"the layer '{layer}' should be of type nichenet_matrix, was {type(mat)}", f"the layer '{layer}'"
        )
        new_layers[layer] = subset_matrix(mat, rows=row_ids, cols=col_ids)  # type: ignore[arg-type] # mat is type checked
    # X is only kept if it's subsetted (the original X doesn't fit the subsetted shape)
    new_X = None
    if ann.X is not None and subset_X:
        validate_matrix_type(ann.X, f"ann.X should be of type nichenet_matrix, was {type(ann.X)}", "ann.X")
        new_X = subset_matrix(ann.X, rows=row_ids, cols=col_ids)  # type: ignore[arg-type] # ann.X is type checked
    # subset categories if the column is categorical
    if cells_oi is not None and cells_oi[val_col].dtype.name == "category":
        # keep the selected categories in their original order (val is a set, which has no fixed order)
        categories = [cat for cat in cells_oi[val_col].cat.categories.tolist() if cat in selected_vals]
        cells_oi[val_col] = cells_oi[val_col].cat.set_categories(categories)
    if len(new_layers) > 0:
        # the shape of one of the subsetted layers (layers itself is only iterated once, it can be a generator)
        new_shape = next(iter(new_layers.values())).shape
    elif new_X is not None:
        new_shape = new_X.shape
    else:
        raise ValueError("if layers=[] then X must be defined and subset_X must be True")
    output = AnnData(obs=ann.obs if cells_oi is None else cells_oi, layers=new_layers, shape=new_shape)
    if genes is None:
        output.var_names = ann.var_names
    else:
        output.var_names = pd.Index(genes)
    output.var_names.name = "gene"
    if new_X is not None:
        output.X = new_X
    return output


def prepare_ann(ann: AnnData) -> None:
    """
    Makes sure the AnnData object is suitable for a nichenet analysis: the gene names (var_names) are copied to a
    "gene" column of var if there is none.

    Parameters
    ----------
    ann : AnnData
        the AnnData object to prepare

    Raises
    ------
    TypeError
        if the AnnData object has the wrong type
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should have type anndata.AnnData, was {type(ann)}")
    if "gene" not in ann.var:
        ann.var["gene"] = ann.var_names
