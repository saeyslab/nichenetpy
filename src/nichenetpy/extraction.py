from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from nichenetpy.ann_utils import subset_ann
from nichenetpy.metrics import gene_expression_pct, log_fold_change
from nichenetpy.network import LigandReceptorNetwork, WeightedNetwork
from nichenetpy.typing import GeneSymbol, _check_iterable, _is_float, gene_t, nichenet_matrix, validate_matrix_type
from nichenetpy.utils import subset_matrix


def _get_expressed_features(
    celltype: str | Iterable[str],
    ann: AnnData,
    pct: float,
    celltype_col: str,
    layer: str | None,
    exp_func: Callable[[nichenet_matrix], list[float]],
) -> list[gene_t]:
    if isinstance(celltype, str):
        celltype = [celltype]
    elif not isinstance(celltype, Iterable):
        raise TypeError(f"celltype should be a string or an Iterable of strings, was {type(celltype)}")
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    if not isinstance(ann.obs, pd.DataFrame):
        raise TypeError(f"ann.obs should be of type pandas.DataFrame, was {type(ann.obs)}")
    if layer is None:
        validate_matrix_type(ann.X, f"ann.X should be of type nichenet_matrix, was {type(ann.X)}", "ann.X")
    else:
        if not isinstance(layer, str):
            raise TypeError(f"layer should be of type str, was {type(layer)}")
        sel_layer = ann.layers[layer]
        validate_matrix_type(
            sel_layer,
            f"the selected layer should be of type nichenet_matrix, was {type(sel_layer)}",
            "the selected layer",
        )
    if not _is_float(pct):
        raise TypeError(f"pct should be of type float, was {type(pct)}")
    if not isinstance(celltype_col, str):
        raise TypeError(f"celltype_col should be of type str, was {type(celltype_col)}")
    if not 0 <= pct <= 1:
        raise ValueError(f"pct should be between 0 and 1, was {pct}")
    try:
        # the positions of the cells of the cell types (by position, a cell name can occur more than once)
        rows = np.flatnonzero(ann.obs[celltype_col].isin(celltype).to_numpy())
    except KeyError as error:
        raise ValueError(f"There is no column '{celltype_col}' in the AnnData object") from error
    if len(rows) == 0:
        raise ValueError(f"There are no cells of types {celltype} in the AnnData object")
    # ncells x ngenes
    mat = ann.X if layer is None else sel_layer  # pyright: ignore[reportPossiblyUnboundVariable] # bound when layer is not None
    # select rows corresponding to cells of interest
    exprs_m = subset_matrix(mat, rows=rows)  # type: ignore[arg-type] # sel_layer and ann.X are type checked
    exps = exp_func(exprs_m)
    return [ann.var_names[gene] for gene, val in enumerate(exps) if val >= pct]


def get_expressed_genes(
    celltype: str | Iterable[str],
    ann: AnnData,
    pct: float = 0.1,
    celltype_col: str = "celltype",
    layer: str | None = "data",
) -> list[gene_t]:
    """
    Gets the expressed genes from an AnnData object.

    Parameters
    ----------
    celltype : str or Iterable of str
        the cell types to consider
    ann : AnnData
        the AnnData object to extract expressed genes from
    pct : float
        We consider genes expressed if they are expressed in at least a specific fraction of cells of the given cluster(s).
        This number indicates this fraction.
    celltype_col : str
        the name of the column in obs which contains the celltypes
    layer : str or None
        the name of the layer which contains the data matrix, if None use the X attribute

    Returns
    -------
    list
        list of expressed genes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid
    """
    return _get_expressed_features(celltype, ann, pct, celltype_col, layer, gene_expression_pct)


def get_weighted_ligand_receptor_links(
    best_upstream_ligands: Iterable[GeneSymbol],
    expressed_receptors: Iterable[GeneSymbol],
    lr_network: LigandReceptorNetwork[GeneSymbol],
    lr_sig: WeightedNetwork[GeneSymbol],
) -> WeightedNetwork[GeneSymbol]:
    """
    Get the weighted ligand-receptor links between a possible ligand and its receptors.

    Parameters
    ----------
    best_upstream_ligands : Iterable of gene_t
        the ligands of interest
    expressed_receptors : Iterable of gene_t
        the receptors expressed in the cell type of interest
    lr_network : LigandReceptorNetwork
        the ligand-receptor network containing the ligand-receptor interactions
    lr_sig : WeightedNetwork
        a weighted network containing the ligand-receptor interactions and their weights

    Returns
    -------
    WeightedNetwork
        the weighted ligand-receptor links

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    _check_iterable(best_upstream_ligands, "best_upstream_ligands", "gene symbols")
    _check_iterable(expressed_receptors, "expressed_receptors", "gene symbols")
    # sets: used for membership tests (once per link of the ligand-receptor network)
    if not isinstance(best_upstream_ligands, (set, frozenset)):
        best_upstream_ligands = set(best_upstream_ligands)
    if not isinstance(expressed_receptors, (set, frozenset)):
        expressed_receptors = set(expressed_receptors)
    if type(lr_network) is not LigandReceptorNetwork:
        raise TypeError(f"lr_network should have type LigandReceptorNetwork, was {type(lr_network)}")
    if type(lr_sig) is not WeightedNetwork:
        raise TypeError(f"lr_sig should have type WeightedNetwork, was {type(lr_sig)}")
    lr_sig = lr_sig.subset(set(lr_network))
    best_upstream_receptors = {to for fr, to in lr_network if fr in best_upstream_ligands and to in expressed_receptors}
    # from best upstream ligand to best upstream receptor
    return lr_sig.subset_sep(best_upstream_ligands.intersection({e[0] for e in lr_network}), best_upstream_receptors)


def _check_lfc_conditions(
    ann: AnnData, celltype: str, celltype_col: str, condition_col: str, condition_oi: str, condition_ref: str
) -> None:
    # the log fold changes of a cell type compare its cells of condition_oi with its cells of condition_ref, so both
    # conditions need cells of the cell type (without, the log fold changes are infinite or NaN) and they must differ;
    # only obs is read, so the check is cheap enough to run for every sender cell type before an analysis
    if condition_ref == condition_oi:
        raise ValueError(f"condition_ref should be another condition than condition_oi, both were {condition_oi!r}")
    for col in (celltype_col, condition_col):
        if col not in ann.obs.columns:
            raise ValueError(f"There is no column '{col}' in the AnnData object")
    in_celltype = ann.obs[celltype_col].to_numpy() == celltype
    if not in_celltype.any():
        raise ValueError(f"'{celltype}' not present in the column '{celltype_col}' of the AnnData object")
    conditions = set(ann.obs[condition_col].to_numpy()[in_celltype].tolist())
    for name, condition in (("condition_oi", condition_oi), ("condition_ref", condition_ref)):
        if condition not in conditions:
            raise ValueError(
                f"{name} should be a condition of the cells of {celltype!r} (in obs[{condition_col!r}]), was "
                f"{condition!r}"
            )


def get_lfc_celltype(
    ann: AnnData,
    celltype: str,
    condition_col: str,
    condition_oi: str,
    condition_ref: str,
    layer: str,
    celltype_col: str = "celltype",
    features: Iterable[GeneSymbol] | None = None,
    scanpy_lfc: bool = False,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> tuple[list[GeneSymbol], list[float]]:
    """
    Get log fold change of genes between two conditions in cell type of interest from an AnnData object.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    celltype : str
        the cell type of interest
    condition_col : str
        the name of the column in obs that contains the condition
    condition_oi : str
        the condition of interest
    condition_ref : str
        the condition of reference
    layer : str
        the name of the data layer
    celltype_col : str
        the name of the column in obs that contains the cell types
    features : Iterable of gene_t or None
        the genes to consider, consider all genes if None
    scanpy_lfc : bool
        if true, use scanpy.rank_genes_groups to compute the logfoldchanges
    denormalize : Callable or None
        the function that undoes the log of the layer before the log fold changes are computed (see
        `metrics.log_fold_change`); the default, expm1, is for natural-log data (as Seurat's FindMarkers, which
        nichenetr uses), None if the layer isn't log-transformed. Not used if scanpy_lfc is True.

    Returns
    -------
    list
        list of genes
    list
        list of log fold changes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if celltype_col or condition_col isn't a column of ann.obs, celltype has no cells, condition_oi or
        condition_ref has no cells of celltype, or condition_ref is condition_oi
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    if not isinstance(ann.obs, pd.DataFrame):
        raise TypeError(f"ann.obs should be of type pandas.DataFrame, was {type(ann.obs)}")
    if not isinstance(celltype, str):
        raise TypeError(f"celltype should be of type str, was {type(celltype)}")
    if not isinstance(condition_col, str):
        raise TypeError(f"condition_col should be of type str, was {type(condition_col)}")
    if not isinstance(condition_oi, str):
        raise TypeError(f"condition_oi should be of type str, was {type(condition_oi)}")
    if not isinstance(condition_ref, str):
        raise TypeError(f"condition_ref should be of type str, was {type(condition_ref)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should be of type str, was {type(layer)}")
    if not isinstance(celltype_col, str):
        raise TypeError(f"celltype_col should be of type str, was {type(celltype_col)}")
    if features is not None and (isinstance(features, str) or not isinstance(features, Iterable)):
        raise TypeError(f"features should be an Iterable of gene_t (not a str), was {type(features)}")
    if type(scanpy_lfc) is not bool:
        raise TypeError(f"scanpy_lfc should have type bool, was {type(scanpy_lfc)}")
    if denormalize is not None and not callable(denormalize):
        raise TypeError(f"denormalize should be a Callable or None, was {type(denormalize)}")
    _check_lfc_conditions(ann, celltype, celltype_col, condition_col, condition_oi, condition_ref)
    # select celltype of interest
    ann_sender = subset_ann(ann, celltype, layers=[layer], val_col=celltype_col, genes=features)
    if scanpy_lfc:
        # compute lfc through scanpy
        sc.tl.rank_genes_groups(
            ann_sender,
            groupby=condition_col,
            method="wilcoxon",
            layer=layer,
            groups=[condition_oi],
            reference=condition_ref,
        )
        res = ann_sender.uns["rank_genes_groups"]
        return ([e[0] for e in res["names"]], [e[0] for e in res["logfoldchanges"]])
    else:
        # compute lfc through custom function which returns the same output as seurat v3; ann_sender only has the
        # genes of features (in the order of features)
        mat = ann_sender.layers[layer]
        genes = ann_sender.var_names.tolist()
        validate_matrix_type(
            mat, f"the selected layer should be of type nichenet_matrix, was {type(mat)}", "the selected layer"
        )
        # the positions of the cells of both conditions (by position, a cell name can occur more than once)
        conditions = ann_sender.obs[condition_col].to_numpy()
        lfc = log_fold_change(
            subset_matrix(mat, rows=np.flatnonzero(conditions == condition_oi)),  # type: ignore[arg-type] # mat is type checked
            subset_matrix(mat, rows=np.flatnonzero(conditions == condition_ref)),  # type: ignore[arg-type] # mat is type checked
            denormalize,
        )
        return (genes, lfc.tolist())


def average_expression(
    ann: AnnData,
    groupby: str,
    keys: Iterable[str] | None = None,
    layer: str = "counts",
    norm_f: Callable[[nichenet_matrix], nichenet_matrix] | None = None,
) -> pd.DataFrame:
    """
    Computes averaged expression values for each group. Similar to seurat's AverageExpression.

    Parameters
    ----------
    ann : AnnData
        the AnnData object for which to compute averaged expression values
    groupby : str
        the column in ann.obs to group by; cells without a value (NaN) are left out
    keys : Iterable of str or None
        the values to group by, all values in the groupby column by default; keys that aren't values of the groupby
        column are left out
    layer : str
        the layer to compute average expression values from, this layer should contain counts
    norm_f : Callable or None
        the normalization function (normalization prior to the computation)

    Returns
    -------
    pandas.DataFrame
        Averaged expression values for each group.

    Raises
    ------
    TypeError
        if the arguments have the wrong type or norm_f doesn't return a nichenet_matrix
    ValueError
        if the arguments are invalid, e.g. there is no groupby column or none of the keys are values of it
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    if not isinstance(ann.obs, pd.DataFrame):
        raise TypeError(f"ann.obs should be of type pandas.DataFrame, was {type(ann.obs)}")
    if not isinstance(groupby, str):
        raise TypeError(f"groupby should be of type str, was {type(groupby)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should be of type str, was {type(layer)}")
    data = ann.layers[layer]
    validate_matrix_type(
        data, f"the selected layer should be of type nichenet_matrix, was {type(data)}", "the selected layer"
    )
    if norm_f is not None:
        if not callable(norm_f):
            raise TypeError(f"norm_f should be of type Callable, was {type(norm_f)}")
        data = norm_f(data)  # type: ignore[arg-type] # data is type checked
        validate_matrix_type(
            data, f"norm_f should return a nichenet_matrix, returned {type(data)}", "the result of norm_f"
        )
    if keys is not None:
        _check_iterable(keys, "keys", "values of the groupby column")
    try:
        groups = ann.obs[groupby].to_numpy()
    except KeyError as error:
        raise ValueError(f"There is no column '{groupby}' in the AnnData object") from error
    # the keys that are values of the groupby column (all values by default), in the order of first appearance in the
    # column or in the order of keys (the order of a set changes between Python processes); a missing value (NaN) isn't
    # a group: no cell is equal to it, so its average would be NaN
    values = dict.fromkeys(groups[~pd.isna(groups)].tolist())
    keys = list(values) if keys is None else [key for key in dict.fromkeys(keys) if key in values]
    if len(keys) == 0:
        raise ValueError(f"none of the keys are values of the column '{groupby}' of the AnnData object")
    # the rows of each group are found with one comparison per group (instead of looking up each cell's group with
    # ann.obs.loc for every group); np.asarray(...).ravel() works for dense and sparse means
    col_names, cols = zip(
        *(
            (key, np.asarray(data[np.flatnonzero(groups == key), :].mean(axis=0)).ravel())  # type: ignore[index, union-attr] # data is type checked
            for key in keys
        ),
        strict=True,
    )
    df = pd.DataFrame(np.column_stack(cols))
    df.index = ann.var_names
    df.columns = col_names
    return df
