from collections.abc import Callable, Collection, Iterable
from typing import overload

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData

from nichenetpy.ann_utils import subset_ann
from nichenetpy.extraction import average_expression
from nichenetpy.metrics import group_metrics
from nichenetpy.network import LigandReceptorNetwork
from nichenetpy.normalization import relative_counts, scale_quantile_adapted, scaling_zscore
from nichenetpy.typing import GeneSymbol, _check_iterable, _is_float, nichenet_matrix, target_eval_metric_t
from nichenetpy.utils import ligand_activities_df, rank_genes_groups_to_dataframe


def calculate_de(
    ann: AnnData,
    celltype_col: str,
    condition_oi: str,
    condition_col: str,
    layer: str = "data",
    features: Iterable[GeneSymbol] | None = None,
    min_abs_lfc: float = 0,
    min_pct: float = 0,
    pval_thresh: float = 1,
    use_scanpy: bool = False,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> pd.DataFrame:
    """
    Calculate differential expression of one cell type versus all other cell types.
    If condition_oi is provided, only consider cells from that condition.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    celltype_col : str
        the column in ann.obs which contains the celltypes
    condition_oi : str
        The condition of interest
    condition_col : str
        the column in ann.obs which contains the conditions
    layer : str
        the layer of the AnnData object to use
    features : Iterable of gene_t or None
        the genes to consider
    min_abs_lfc : float
        a gene is only tested in a comparison if its absolute log fold change is at least this value
        (see `metrics.group_metrics`)
    min_pct : float
        a gene is only tested in a comparison if it's expressed in at least this fraction of the cells of the cell type
        or of the other cells (see `metrics.group_metrics`)
    pval_thresh : float
        upper bound for the p-values: only genes with a p-value smaller than this threshold are kept (as Seurat's
        return.thresh)
    use_scanpy : bool
        if True, use scanpy.rank_genes_groups; it tests all genes, features, min_abs_lfc (with scanpy's log fold
        changes), min_pct and pval_thresh are applied to its results. As with group_metrics, the adjusted p-values
        are computed over all genes.
    lfc_denormalize : Callable or None
        the function that undoes the log of the layer before the log fold changes are computed (see
        `metrics.group_metrics`); the default, expm1, is for natural-log data (as Seurat's FindAllMarkers, which
        nichenetr uses), None if the layer isn't log-transformed. Not used if use_scanpy is True.

    Returns
    -------
    pandas.DataFrame
        the differential expression

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    KeyError
        if a gene of features is not in the AnnData object
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should have type AnnData, was {type(ann)}")
    if not isinstance(celltype_col, str):
        raise TypeError(f"celltype_col should have type str, was {type(celltype_col)}")
    if not isinstance(condition_oi, str):
        raise TypeError(f"condition_oi should have type str, was {type(condition_oi)}")
    if not isinstance(condition_col, str):
        raise TypeError(f"condition_col should have type str, was {type(condition_col)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should have type str, was {type(layer)}")
    if features is not None:
        _check_iterable(features, "features", "gene symbols")
    if not _is_float(min_abs_lfc):
        raise TypeError(f"min_abs_lfc should have type float, was {type(min_abs_lfc)}")
    if not _is_float(min_pct):
        raise TypeError(f"min_pct should have type float, was {type(min_pct)}")
    if not _is_float(pval_thresh):
        raise TypeError(f"pval_thresh should have type float, was {type(pval_thresh)}")
    if type(use_scanpy) is not bool:
        raise TypeError(f"use_scanpy should have type bool, was {type(use_scanpy)}")
    if lfc_denormalize is not None and not callable(lfc_denormalize):
        raise TypeError(f"lfc_denormalize should be a Callable or None, was {type(lfc_denormalize)}")
    ann = subset_ann(ann, condition_oi, layers=[layer], val_col=condition_col)
    if use_scanpy:
        sc.tl.rank_genes_groups(ann, groupby=celltype_col, method="wilcoxon", layer=layer, pts=True)
        output = rank_genes_groups_to_dataframe(ann, groupby=celltype_col)
        # the filters of group_metrics, applied to the results of the test of all genes
        if features is not None:
            # a set: used to check the genes and to select the rows
            features = set(features)
            missing = features.difference(ann.var_names.tolist())
            if missing:
                raise KeyError(f"features contains genes that are not in the AnnData object: {sorted(missing)}")
            output = output[output["gene"].isin(features)]
        keep = (
            (np.maximum(output["pct"], output["pct_ref"]) >= min_pct)
            & (output["lfc"].abs() >= min_abs_lfc)
            & (output["pval"] < pval_thresh)
        )
        return output[keep].reset_index(drop=True)
    else:
        group_metrics(
            ann,
            groupby=celltype_col,
            layer=layer,
            min_abs_lfc=min_abs_lfc,
            min_pct=min_pct,
            pval_thresh=pval_thresh,
            features=features,
            lfc_denormalize=lfc_denormalize,
        )
        return ann.uns["group_metrics"]


@overload
def get_avg_exp(
    ann: AnnData,
    celltype_col: str,
    condition_oi: str,
    condition_col: str,
    layer: str = "counts",
    features: Iterable[GeneSymbol] | None = None,
    log_normalized: bool = False,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> pd.DataFrame: ...


@overload
def get_avg_exp(
    ann: AnnData,
    celltype_col: str,
    condition_oi: None = None,
    condition_col: None = None,
    layer: str = "counts",
    features: Iterable[GeneSymbol] | None = None,
    log_normalized: bool = False,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> pd.DataFrame: ...


def get_avg_exp(
    ann: AnnData,
    celltype_col: str,
    condition_oi: str | None = None,
    condition_col: str | None = None,
    layer: str = "counts",
    features: Iterable[GeneSymbol] | None = None,
    log_normalized: bool = False,
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> pd.DataFrame:
    """
    Calculate the average gene expression per cell type.
    If condition_oi is provided, only consider cells from that condition.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    celltype_col : str
        the column in ann.obs which contains the celltypes; cells without a celltype (NaN) are left out
    condition_oi : str or None
        The condition of interest, given together with condition_col; None uses the cells of all conditions
    condition_col : str or None
        the column in ann.obs which contains the conditions, given together with condition_oi
    layer : str
        the layer of the AnnData object to use (counts, or log-normalized data if log_normalized is True)
    features : Iterable[gene_t] or None
        the genes to use (in this order, a set is sorted), if None, use all genes from the AnnData object
    log_normalized : bool
        if False, the layer contains counts, which are normalized per cell (divided by the library size and multiplied
        by 10000) before averaging; if True, the layer contains log-normalized data (log1p of such normalized counts),
        which is averaged after denormalize, expm1 by default, as Seurat's AverageExpression does. For log-normalized
        data computed from the counts this gives the same result.
    denormalize : Callable or None
        if log_normalized is True, the function that undoes the log of the layer before averaging; the default, expm1,
        is for natural-log data and is what Seurat's AverageExpression (used by nichenetr) always does, None averages
        the layer as it is. Not used if log_normalized is False.

    Returns
    -------
    pandas.DataFrame
        the average gene expression per cell type

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if only one of condition_oi and condition_col is given
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should have type AnnData, was {type(ann)}")
    if not isinstance(celltype_col, str):
        raise TypeError(f"celltype_col should have type str, was {type(celltype_col)}")
    if condition_oi is not None and not isinstance(condition_oi, str):
        raise TypeError(f"condition_oi should have type str, was {type(condition_oi)}")
    if condition_col is not None and not isinstance(condition_col, str):
        raise TypeError(f"condition_col should have type str, was {type(condition_col)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should have type str, was {type(layer)}")
    if features is not None:
        _check_iterable(features, "features", "gene symbols")
    if type(log_normalized) is not bool:
        raise TypeError(f"log_normalized should have type bool, was {type(log_normalized)}")
    if denormalize is not None and not callable(denormalize):
        raise TypeError(f"denormalize should be a Callable or None, was {type(denormalize)}")
    # if condition_col is provided, condition_col must also be provided, condition_col is a dead argument if condition_oi is None
    if (condition_oi is None) != (condition_col is None):
        raise ValueError(
            "condition_oi and condition_col should be given together (or both be None), "
            f"got condition_oi={condition_oi!r} and condition_col={condition_col!r}"
        )
    if condition_oi is not None and condition_col is not None:
        ann = subset_ann(ann, condition_oi, layers=[layer], val_col=condition_col)
    # in the order of first appearance (the order of a set changes between Python processes), without a missing value
    # (NaN): average_expression leaves out cells without a celltype
    celltypes = list(dict.fromkeys(ann.obs[celltype_col].dropna().tolist()))
    # normalize on all genes (library sizes must include every gene), select features afterwards
    norm_f = denormalize if log_normalized else relative_counts
    avg_celltype: pd.DataFrame = average_expression(
        ann,
        celltype_col,
        keys=celltypes,
        layer=layer,
        norm_f=norm_f,
    )
    avg_celltype.index.name = "gene"
    if features is not None:
        # a list: pandas selects rows with a list (not with a set or a generator); a set is sorted, its order changes
        # between Python processes
        features = sorted(features) if isinstance(features, (set, frozenset)) else list(features)
        avg_celltype = avg_celltype.loc[features]
    avg_celltype = avg_celltype.reset_index()
    return pd.melt(
        avg_celltype, id_vars=["gene"], value_vars=list(celltypes), var_name=celltype_col, value_name="avg_exp"
    )


def process_table_to_ic(
    tab: pd.DataFrame,
    table_type: str,
    lr_network: LigandReceptorNetwork[GeneSymbol],
    senders_oi: Collection[str] | None = None,
    receivers_oi: Collection[str] | None = None,
    celltype_col: str = "celltype",
) -> pd.DataFrame:
    """
    First, only keep information of ligands for senders_oi, and information of receptors for receivers_oi.
    Then, combine information for senders and receivers by linking ligands to receptors based on the prior knowledge ligand-receptor network.

    Parameters
    ----------
    tab : pandas.DataFrame
        the table to process
    table_type : str
        "expression", "celltype_DE", or "group_DE"
        indicates whether the table contains expression, celltype markers, or condition-specific information
    lr_network : LigandReceptorNetwork
        prior knowledge Ligand-Receptor network
    senders_oi : Collection of str or None
        the sender celltypes of interest
    receivers_oi : Collection of str or None
        the receiver celltypes of interest
    celltype_col : str
        the column which contains the celltype

    Returns
    -------
    pandas.DataFrame
        the processed table

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if table_type isn't 'expression', 'celltype_DE' or 'group_DE'
    """
    if type(tab) is not pd.DataFrame:
        raise TypeError(f"tab should have type pandas.DataFrame, was {type(tab)}")
    if not isinstance(table_type, str):
        raise TypeError(f"table_type should have type str, was {type(table_type)}")
    if not isinstance(lr_network, LigandReceptorNetwork):
        raise TypeError(f"lr_network should have type LigandReceptorNetwork, was {type(lr_network)}")
    if senders_oi is not None and not isinstance(senders_oi, Collection):
        raise TypeError(f"senders_oi should have type Collection[str], was {type(senders_oi)}")
    if receivers_oi is not None and not isinstance(receivers_oi, Collection):
        raise TypeError(f"receivers_oi should have type Collection[str], was {type(receivers_oi)}")
    if table_type == "expression":
        sender_table = tab.rename(columns={celltype_col: "sender", "gene": "ligand", "avg_exp": "avg_ligand"})
        receiver_table = tab.rename(columns={celltype_col: "receiver", "gene": "receptor", "avg_exp": "avg_receptor"})
        columns_reorder = [
            "sender",
            "receiver",
            "ligand",
            "receptor",
            "avg_ligand",
            "avg_receptor",
            "ligand_receptor_prod",
        ]
    elif table_type == "celltype_DE":
        sender_table = tab.rename(
            columns={
                celltype_col: "sender",
                "gene": "ligand",
                "lfc": "lfc_ligand",
                "pval": "pval_ligand",
                "pval_adj": "pval_adj_ligand",
                "pct": "pct_expressed_sender",
            }
        )
        receiver_table = tab.rename(
            columns={
                celltype_col: "receiver",
                "gene": "receptor",
                "lfc": "lfc_receptor",
                "pval": "pval_receptor",
                "pval_adj": "pval_adj_receptor",
                "pct": "pct_expressed_receiver",
            }
        )
        columns_reorder = [
            "sender",
            "receiver",
            "ligand",
            "receptor",
            "lfc_ligand",
            "lfc_receptor",
            "ligand_receptor_lfc_avg",
            "pval_ligand",
            "pval_adj_ligand",
            "pval_receptor",
            "pval_adj_receptor",
            "pct_expressed_sender",
            "pct_expressed_receiver",
        ]
    elif table_type == "group_DE":
        sender_table = tab.rename(
            columns={"gene": "ligand", "lfc": "lfc_ligand", "pval": "pval_ligand", "pval_adj": "pval_adj_ligand"}
        )
        receiver_table = tab.rename(
            columns={
                "gene": "receptor",
                "lfc": "lfc_receptor",
                "pval": "pval_receptor",
                "pval_adj": "pval_adj_receptor",
            }
        )
        columns_reorder = [
            "ligand",
            "receptor",
            "lfc_ligand",
            "lfc_receptor",
            "ligand_receptor_lfc_avg",
            "pval_ligand",
            "pval_adj_ligand",
            "pval_receptor",
            "pval_adj_receptor",
        ]
    else:
        raise ValueError("table_type argument should be 'expression', 'celltype_DE' or 'group_DE'")
    if senders_oi is not None:
        sender_table = sender_table[sender_table["sender"].isin(senders_oi)]
    if receivers_oi is not None:
        receiver_table = receiver_table[receiver_table["receiver"].isin(receivers_oi)]
    sender_receiver_table = (
        pd.DataFrame(lr_network)
        .rename(columns={0: "ligand", 1: "receptor"})
        .merge(sender_table, on="ligand", how="inner")
        .merge(receiver_table, on="receptor", how="inner")
    )
    if table_type == "expression":
        sender_receiver_table["ligand_receptor_prod"] = (
            sender_receiver_table["avg_ligand"] * sender_receiver_table["avg_receptor"]
        )
        sender_receiver_table = sender_receiver_table.sort_values(by="ligand_receptor_prod", ascending=False)
    else:
        sender_receiver_table["ligand_receptor_lfc_avg"] = (
            sender_receiver_table["lfc_ligand"] + sender_receiver_table["lfc_receptor"]
        ) / 2
        sender_receiver_table = sender_receiver_table.sort_values(by="ligand_receptor_lfc_avg", ascending=False)
    return sender_receiver_table[columns_reorder]


def _prioritization(de: pd.DataFrame, lig_rec: str, send_rcvr: str | None = None) -> pd.DataFrame:
    # drop_duplicates returns a new dataframe, so the columns below aren't added to a view of de
    output = de[
        [lig_rec, f"lfc_{lig_rec}", f"pval_{lig_rec}"]
        if send_rcvr is None
        else [send_rcvr, lig_rec, f"lfc_{lig_rec}", f"pval_{lig_rec}"]
    ].drop_duplicates()
    temp = -np.log10(output[f"pval_{lig_rec}"])
    output[f"lfc_pval_{lig_rec}"] = temp * output[f"lfc_{lig_rec}"]
    output[f"pval_adapted_{lig_rec}"] = temp * np.sign(output[f"lfc_{lig_rec}"])
    temp = output[f"lfc_{lig_rec}"].rank(method="average", na_option="top")
    output[f"scaled_lfc_{lig_rec}"] = temp / temp.max()
    temp = output[f"pval_{lig_rec}"].rank(method="average", na_option="top", ascending=False)
    output[f"scaled_pval_{lig_rec}"] = temp / temp.max()
    temp = output[f"lfc_pval_{lig_rec}"].rank(method="average", na_option="top")
    output[f"scaled_lfc_pval_{lig_rec}"] = temp / temp.max()
    temp = output[f"pval_adapted_{lig_rec}"].rank(method="average", na_option="top")
    output[f"scaled_pval_adapted_{lig_rec}"] = temp / temp.max()
    output = output.sort_values(by=f"lfc_pval_{lig_rec}", ascending=False)
    return output


def _scale_per_group(df: pd.DataFrame, groupby: str, column: str, dest: str) -> pd.DataFrame:
    # scale_quantile_adapted (cutoff 0) of column within each group of groupby, for all groups at once: the minimum and
    # maximum of a group are its quantiles 0 and 1 (NaN values left out, a group of only NaN stays NaN), the values are
    # scaled to (value - minimum) / (maximum - minimum), divided by 1 if all values are equal, plus the pseudocount
    # 0.001; the rows are sorted by group (a missing value last), the rows of a group stay in their order
    values = df[column].astype(np.float64)
    grouped = values.groupby(df[groupby], sort=False, dropna=False, observed=True)
    low = grouped.transform("min")
    high = grouped.transform("max")
    div = (high - low).where(high != low, 1.0)
    df = df.assign(**{dest: ((values - low) / div).clip(0, 1) + 0.001})
    return df.sort_values(by=groupby, kind="stable", na_position="last")


def generate_prioritization_table(
    sender_receiver_info: pd.DataFrame,
    sender_receiver_de: pd.DataFrame,
    ligand_activities: pd.DataFrame | dict[GeneSymbol, dict[str, float]] | list[tuple[GeneSymbol, dict[str, float]]],
    lr_condition_de: pd.DataFrame | None = None,
    prioritizing_weights: dict[str, float] | None = None,
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> pd.DataFrame:
    """
    User can choose the importance attached to each of the following prioritization criteria:
    differential expression of ligand and receptor,
    cell-type specificity of expression of ligand and receptor,
    NicheNet ligand activity

    Parameters
    ----------
    sender_receiver_info : pandas.DataFrame
        processed output of get_avg_exp
    sender_receiver_de : pandas.DataFrame
        processed output of calculate_de
    ligand_activities : pandas.DataFrame
        output of predict_ligand_activities
    lr_condition_de : pandas.DataFrame or None
        processed output of group_metrics
    prioritizing_weights : dict or None
        a dictionary indicating the relative weights of each prioritization criterion
        If provided, the dictionary must contain the following names:
        "de_ligand",
        "de_receptor",
        "activity_scaled",
        "exprs_ligand",
        "exprs_receptor",
        "ligand_condition_specificity",
        "receptor_condition_specificity"
    target_evaluation_metric : string
        the target prediction evaluation metric to compute (ligands are ranked based on this metric)

    Returns
    -------
    pandas.DataFrame
        Data frames of prioritized sender-ligand-receiver-receptor interactions.
        The resulting dataframe contains columns from the input dataframes, but columns from lr_condition_de are suffixed with _group
        (some columns from lr_condition_de are also not present).
        Additionally, the following columns are added:

            `lfc_pval_*`: product of -log10(pval) and the LFC of the ligand/receptor

            `pval_adapted_*`: p-value adapted to the sign of the LFC to only consider interactions where the ligand/receptor is upregulated in the sender/receiver

            `activity_zscore`: z-score of the ligand activity

            `prioritization_score`: The prioritization score for each interaction, calculated as a weighted sum of the prioritization criteria.

            Moreover, `scaled_*` columns are scaled using the corresponding column's ranking or the scale_quantile_adapted function.
            The columns used for prioritization are `scaled_pval_adapted_ligand`, `scaled_pval_adapted_receptor`, `scaled_activity`,
            `scaled_avg_exprs_ligand`, `scaled_avg_exprs_receptor`, `scaled_pval_adapted_ligand_group`, `scaled_pval_adapted_receptor_group`

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if prioritizing weigths does not contain the correct keys
        if lr_condition_de is None and the weight of ligand_condition_specificity or receptor_condition_specificity
        is larger than 0
    """
    if type(sender_receiver_info) is not pd.DataFrame:
        raise TypeError(f"sender_receiver_info should be of type pandas.DataFrame, was {type(sender_receiver_info)}")
    if type(sender_receiver_de) is not pd.DataFrame:
        raise TypeError(f"sender_receiver_de should be of type pandas.DataFrame, was {type(sender_receiver_de)}")
    if lr_condition_de is not None and type(lr_condition_de) is not pd.DataFrame:
        raise TypeError(f"lr_condition_de should be of type pandas.DataFrame, was {type(lr_condition_de)}")
    if isinstance(ligand_activities, (dict, list)):
        ligand_activities = ligand_activities_df(ligand_activities)
    elif type(ligand_activities) is not pd.DataFrame:
        raise TypeError(
            f"ligand_activities should be of type pandas.DataFrame, dict or list, was {type(ligand_activities)}"
        )
    if prioritizing_weights is None:
        prioritizing_weights = (
            {
                "de_ligand": 1,
                "de_receptor": 1,
                "activity_scaled": 1,
                "exprs_ligand": 1,
                "exprs_receptor": 1,
                "ligand_condition_specificity": 0,
                "receptor_condition_specificity": 0,
            }
            if lr_condition_de is None
            else {
                "de_ligand": 1,
                "de_receptor": 1,
                "activity_scaled": 1,
                "exprs_ligand": 1,
                "exprs_receptor": 1,
                "ligand_condition_specificity": 1,
                "receptor_condition_specificity": 1,
            }
        )
    else:
        if not isinstance(prioritizing_weights, dict):
            raise TypeError(f"prioritizing_weights should have type dict, was {type(prioritizing_weights)}")
        for key in (
            "de_ligand",
            "de_receptor",
            "activity_scaled",
            "exprs_ligand",
            "exprs_receptor",
            "ligand_condition_specificity",
            "receptor_condition_specificity",
        ):
            if key not in prioritizing_weights:
                raise ValueError(f"{key} key missing in prioritizing_weights")
    if lr_condition_de is None and (
        prioritizing_weights["ligand_condition_specificity"] > 0
        or prioritizing_weights["receptor_condition_specificity"] > 0
    ):
        raise ValueError(
            "lr_condition_de is None, yet the condition specificity weights are nonzero: either set the weights of"
            " 'ligand_condition_specificity' and 'receptor_condition_specificity' to 0 or provide lr_condition_de"
        )
    if "rank" not in ligand_activities.columns:
        # assign returns a new dataframe, so no "rank" column is added to the caller's ligand_activities
        ligand_activities = ligand_activities.assign(
            rank=ligand_activities[target_evaluation_metric].rank(method="average", na_option="bottom", ascending=False)
        )
    sender_ligand_prioritization = _prioritization(sender_receiver_de, "ligand", "sender")
    receiver_receptor_prioritization = _prioritization(sender_receiver_de, "receptor", "receiver")
    # copies, the in-place operations below would otherwise change a view of the input dataframes
    if "receiver" in ligand_activities.columns:
        ligand_activity_prioritization = ligand_activities[[target_evaluation_metric, "rank", "receiver"]].copy()
    else:
        ligand_activity_prioritization = ligand_activities[[target_evaluation_metric, "rank"]].copy()
    ligand_activity_prioritization.index.name = "ligand"
    ligand_activity_prioritization = ligand_activity_prioritization.reset_index()
    ligand_activity_prioritization = ligand_activity_prioritization.rename(
        columns={target_evaluation_metric: "activity"}
    )
    ligand_activity_prioritization["activity_zscore"] = scaling_zscore(ligand_activity_prioritization["activity"])
    ligand_activity_prioritization["scaled_activity"] = scale_quantile_adapted(
        ligand_activity_prioritization["activity"].transpose(), cutoff=0.01, by_row=True
    ).transpose()
    ligand_activity_prioritization = ligand_activity_prioritization.sort_values(by="activity_zscore", ascending=False)
    ligand_celltype_specificity_prioritization = sender_receiver_info[
        ["sender", "ligand", "avg_ligand"]
    ].drop_duplicates()
    ligand_celltype_specificity_prioritization = _scale_per_group(
        ligand_celltype_specificity_prioritization, "ligand", "avg_ligand", "scaled_avg_exprs_ligand"
    )
    ligand_celltype_specificity_prioritization = ligand_celltype_specificity_prioritization.sort_values(
        by="scaled_avg_exprs_ligand", ascending=False
    )
    receptor_celltype_specificity_prioritization = sender_receiver_info[
        ["receiver", "receptor", "avg_receptor"]
    ].drop_duplicates()
    receptor_celltype_specificity_prioritization = _scale_per_group(
        receptor_celltype_specificity_prioritization, "receptor", "avg_receptor", "scaled_avg_exprs_receptor"
    )
    receptor_celltype_specificity_prioritization = receptor_celltype_specificity_prioritization.sort_values(
        by="scaled_avg_exprs_receptor", ascending=False
    )
    if lr_condition_de is not None:
        ligand_condition_prioritization = _prioritization(lr_condition_de, "ligand")
        ligand_condition_prioritization.index = ligand_condition_prioritization["ligand"]
        ligand_condition_prioritization = ligand_condition_prioritization.drop(columns=["ligand"])
        ligand_condition_prioritization = ligand_condition_prioritization.rename(columns=lambda x: f"{x}_group")
        ligand_condition_prioritization = ligand_condition_prioritization.reset_index()
        receptor_condition_prioritization = _prioritization(lr_condition_de, "receptor")
        receptor_condition_prioritization.index = receptor_condition_prioritization["receptor"]
        receptor_condition_prioritization = receptor_condition_prioritization.drop(columns=["receptor"])
        receptor_condition_prioritization = receptor_condition_prioritization.rename(columns=lambda x: f"{x}_group")
        receptor_condition_prioritization = receptor_condition_prioritization.reset_index()
    group_prioritization = sender_receiver_de.merge(sender_receiver_info, how="inner")
    if prioritizing_weights["de_ligand"] > 0:
        group_prioritization = group_prioritization.merge(sender_ligand_prioritization, how="inner")
    if prioritizing_weights["activity_scaled"] > 0:
        group_prioritization = group_prioritization.merge(ligand_activity_prioritization, how="inner")
    if prioritizing_weights["de_receptor"] > 0:
        group_prioritization = group_prioritization.merge(receiver_receptor_prioritization, how="inner")
    if prioritizing_weights["exprs_ligand"] > 0:
        group_prioritization = group_prioritization.merge(ligand_celltype_specificity_prioritization, how="inner")
    if prioritizing_weights["exprs_receptor"] > 0:
        group_prioritization = group_prioritization.merge(receptor_celltype_specificity_prioritization, how="inner")
    # the condition tables exist here: nonzero condition weights without lr_condition_de are refused above
    if prioritizing_weights["ligand_condition_specificity"] > 0:
        group_prioritization = group_prioritization.merge(
            ligand_condition_prioritization,  # pyright: ignore[reportPossiblyUnboundVariable]
            how="inner",
        )
    if prioritizing_weights["receptor_condition_specificity"] > 0:
        group_prioritization = group_prioritization.merge(
            receptor_condition_prioritization,  # pyright: ignore[reportPossiblyUnboundVariable]
            how="inner",
        )
    sum_prioritization_weights = (
        (
            prioritizing_weights["de_ligand"]
            + prioritizing_weights["de_receptor"]
            + prioritizing_weights["exprs_ligand"]
            + prioritizing_weights["exprs_receptor"]
        )
        / 2
        + prioritizing_weights["activity_scaled"]
        + prioritizing_weights["ligand_condition_specificity"]
        + prioritizing_weights["receptor_condition_specificity"]
    )
    score = 0
    if "scaled_pval_adapted_ligand" in group_prioritization.columns:
        score += prioritizing_weights["de_ligand"] * group_prioritization["scaled_pval_adapted_ligand"] / 2
    if "scaled_pval_adapted_receptor" in group_prioritization.columns:
        score += prioritizing_weights["de_receptor"] * group_prioritization["scaled_pval_adapted_receptor"] / 2
    if "scaled_activity" in group_prioritization.columns:
        score += prioritizing_weights["activity_scaled"] * group_prioritization["scaled_activity"]
    if "scaled_avg_exprs_ligand" in group_prioritization.columns:
        score += prioritizing_weights["exprs_ligand"] * group_prioritization["scaled_avg_exprs_ligand"] / 2
    if "scaled_avg_exprs_receptor" in group_prioritization.columns:
        score += prioritizing_weights["exprs_receptor"] * group_prioritization["scaled_avg_exprs_receptor"] / 2
    if "scaled_pval_adapted_ligand_group" in group_prioritization.columns:
        score += (
            prioritizing_weights["ligand_condition_specificity"]
            * group_prioritization["scaled_pval_adapted_ligand_group"]
        )
    if "scaled_pval_adapted_receptor_group" in group_prioritization.columns:
        score += (
            prioritizing_weights["receptor_condition_specificity"]
            * group_prioritization["scaled_pval_adapted_receptor_group"]
        )
    score /= sum_prioritization_weights
    group_prioritization["prioritization_score"] = score
    group_prioritization = group_prioritization.sort_values(by="prioritization_score", ascending=False)
    group_prioritization["prioritization_rank"] = group_prioritization[["prioritization_score"]].rank(
        method="average", na_option="bottom", ascending=False
    )
    return group_prioritization
