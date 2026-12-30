import warnings
from collections.abc import Callable, Collection, Iterable, Sequence
from itertools import chain, cycle, repeat
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData
from matplotlib.axes import Axes
from matplotlib.colors import Colormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pycirclize import Circos
from scipy.stats import fisher_exact

from nichenetpy.ann_utils import subset_ann
from nichenetpy.extraction import (
    _check_lfc_conditions,
    get_expressed_genes,
    get_lfc_celltype,
    get_weighted_ligand_receptor_links,
)
from nichenetpy.metrics import group_metrics
from nichenetpy.network import LigandReceptorNetwork, WeightedNetwork
from nichenetpy.normalization import scaling_modified_zscore
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.prioritization import calculate_de, generate_prioritization_table, get_avg_exp, process_table_to_ic
from nichenetpy.typing import GeneSymbol, _check_iterable, _is_float, _is_int, nichenet_matrix, target_eval_metric_t
from nichenetpy.utils import (
    _descending_nan_last,
    combine_by_key,
    combine_dicts,
    df_grouped_apply,
    rank_genes_groups_to_dataframe,
)
from nichenetpy.visualization import (
    heatmap_1d,
    heatmap_2d,
    prepare_ligand_receptor_visualization,
    prepare_ligand_target_visualization,
)

if TYPE_CHECKING:
    # the type of the result of scipy.stats.fisher_exact, which scipy only defines in a private module
    from scipy.stats._stats_py import SignificanceResult


def get_geneset_oi(
    ann: AnnData,
    receiver: str,
    condition_col: str,
    condition_oi: str,
    condition_ref: str | None,
    layer: str = "data",
    max_pval_adj: float = 0.05,
    min_abs_lfc: float = 0.25,
    min_pct: float = 0.05,
    use_scanpy: bool = False,
    scanpy_corr_method: Literal["bonferroni"] | Literal["benjamini-hochberg"] = "benjamini-hochberg",
    scanpy_tie_correct: bool = False,
    celltype_col: str = "celltype",
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> set[str]:
    """
    Gets the geneset of interest from an AnnData object. The gene set of interest are genes within the receiver cell type that are likely to be influenced by ligands from the CCC event.

    Parameters
    ----------
    ann : AnnData
        the AnnData object to extract expressed genes from
    receiver : str
        the receiver cell type
    condition_col : str
        the name of the column in obs which contains the conditions
    condition_oi : str
        the condition of interest
    condition_ref : str or None
        the reference condition: the condition of interest is compared with the cells of this condition (as
        NicheNetR's FindMarkers(ident.1 = condition_oi, ident.2 = condition_reference)), or with the cells of all
        other conditions if None
    layer : str
        the name of the layer which contains the data matrix
    max_pval_adj : float
        the upper bound for pval_adj
    min_abs_lfc : float
        the lower bound for the absolute log fold change
    min_pct : float
        genes are only considered if they're expressed in at least this fraction of the cells of the condition of
        interest or of the reference cells
    use_scanpy : bool
        if true, use scanpy.tl.rank_genes_groups to compute the metrics
    scanpy_corr_method : str
        corr_method argument passed to scanpy.tl.rank_genes_groups
    scanpy_tie_correct : bool
        tie_correct argument passed to scanpy.tl.rank_genes_groups
    celltype_col : str
        the column in the anndata object which contains the celltype
    lfc_denormalize : Callable or None
        a denormalization function to apply prior to the calculation of the log fold changes

        only used with use_scanpy=False

    Returns
    -------
    set
        the geneset of interest

    Raises
    ------
    ValueError
        if condition_oi or condition_ref is not a condition of the receiver cells, or condition_ref is condition_oi

    Notes
    -----
    With use_scanpy=True, scanpy_corr_method="bonferroni" and scanpy_tie_correct=True
    only the log fold changes will be different compared to use_scanpy=False
    """
    ann_receiver = subset_ann(ann, val=receiver, layers=[layer], val_col=celltype_col)
    conditions = set(ann_receiver.obs[condition_col].tolist())
    for name, condition in (("condition_oi", condition_oi), ("condition_ref", condition_ref)):
        if condition is not None and condition not in conditions:
            raise ValueError(
                f"{name} should be a condition of the receiver cells (in obs[{condition_col!r}]), was {condition!r}"
            )
    if condition_ref == condition_oi:
        raise ValueError(f"condition_ref should be another condition than condition_oi, both were {condition_oi!r}")
    if use_scanpy:  # lfc will be different
        sc.tl.rank_genes_groups(
            ann_receiver,
            groupby=condition_col,
            groups="all" if condition_ref is None else [condition_oi],
            reference="rest" if condition_ref is None else condition_ref,
            layer=layer,
            pts=True,
            method="wilcoxon",
            corr_method=scanpy_corr_method,
            tie_correct=scanpy_tie_correct,
        )
        DE_table = rank_genes_groups_to_dataframe(ann_receiver, condition_col)
        DE_table = DE_table[
            (DE_table["pval_adj"] <= max_pval_adj)
            & (abs(DE_table["lfc"]) >= min_abs_lfc)
            & (np.maximum(DE_table["pct"], DE_table["pct_ref"]) >= min_pct)
        ]
    else:
        group_metrics(
            ann_receiver,
            groupby=condition_col,
            layer=layer,
            min_pct=min_pct,
            min_abs_lfc=min_abs_lfc,
            lfc_denormalize=lfc_denormalize,
            group_oi=condition_oi,
            group_ref=condition_ref,
        )
        DE_table = ann_receiver.uns["group_metrics"]
    return set(DE_table[(DE_table[condition_col] == condition_oi) & (DE_table["pval_adj"] <= max_pval_adj)]["gene"])


def combine_weighted_ligand_target_links(
    active_ligand_target_links: Iterable[dict],
) -> list[tuple[GeneSymbol, GeneSymbol, float]]:
    """
    Combines weighted ligand-target links of different ligands.

    Parameters
    ----------
    active_ligand_target_links : list
        list of ligand-target links as returned by LigandActivityPredictor.get_weighted_ligand_target_links

    Returns
    -------
    list
        list of (ligand, target, weight) tuples representing the combined ligand-target links
    """
    return list(
        chain(
            *(
                zip(cycle([e["ligand"]]), e["target"], e["weight"], strict=False)
                for e in active_ligand_target_links
                if e["target"] is not None
            )
        )
    )


def _senders(sender_celltypes: Iterable[str] | str | None) -> Iterable[str] | None:
    # a single str is one cell type (iterating over it would give its characters)
    if sender_celltypes is None:
        return None
    if isinstance(sender_celltypes, str):
        return [sender_celltypes]
    if not isinstance(sender_celltypes, Iterable):
        raise TypeError(f"sender_celltypes should be an Iterable of str or None, was {type(sender_celltypes)}")
    return sender_celltypes


def _check_common_arguments(
    predictor: LigandActivityPredictor[str],
    lr_network: LigandReceptorNetwork[str],
    max_pval_adj: float,
    expression_pct: float,
    targets_top_n: int,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None,
    target_evaluation_metric: target_eval_metric_t,
) -> None:
    # the arguments that run_nichenet and run_nichenet_cluster_de share, checked before the analysis starts so that a
    # message names the argument as the caller passed it (and not the parameter of an inner function)
    if not isinstance(predictor, LigandActivityPredictor):
        raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
    if not isinstance(lr_network, LigandReceptorNetwork):
        raise TypeError(f"lr_network should have type LigandReceptorNetwork, was {type(lr_network)}")
    if not _is_float(max_pval_adj):
        raise TypeError(f"max_pval_adj should have type float, was {type(max_pval_adj)}")
    if not _is_float(expression_pct):
        raise TypeError(f"expression_pct should have type float, was {type(expression_pct)}")
    if not 0 <= expression_pct <= 1:
        raise ValueError(f"expression_pct should be between 0 and 1, was {expression_pct}")
    if not _is_int(targets_top_n):
        raise TypeError(f"targets_top_n should have type int, was {type(targets_top_n)}")
    if targets_top_n < 0:
        raise ValueError(f"targets_top_n should be at least 0, was {targets_top_n}")
    if lfc_denormalize is not None and not callable(lfc_denormalize):
        raise TypeError(f"lfc_denormalize should be a Callable or None, was {type(lfc_denormalize)}")
    if not isinstance(target_evaluation_metric, str):
        raise TypeError(f"target_evaluation_metric should have type str, was {type(target_evaluation_metric)}")
    if target_evaluation_metric not in ("aupr", "aupr_corrected", "auroc", "pearson"):
        raise ValueError(
            "target_evaluation_metric should be 'aupr', 'aupr_corrected', 'auroc' or 'pearson', "
            f"was {target_evaluation_metric!r}"
        )


def _ligands_in_model(
    potential_ligands: set[GeneSymbol], predictor: LigandActivityPredictor[GeneSymbol]
) -> set[GeneSymbol]:
    # ligands of the ligand-receptor network that aren't in the ligand-target matrix can't be scored (predicting their
    # activity raises a ValueError), they're left out with a warning
    in_model = potential_ligands & predictor.get_ligands()
    missing = potential_ligands - in_model
    if len(missing) > 0:
        warnings.warn(
            f"{len(missing)} potential ligands are not in the ligand-target matrix and are left out, "
            f"e.g. {sorted(missing, key=str)[:5]}",
            stacklevel=3,
        )
    return in_model


def run_nichenet(
    ann: AnnData,
    predictor: LigandActivityPredictor[str],
    lr_network: LigandReceptorNetwork[str],
    receiver: str,
    condition_col: str,
    condition_oi: str,
    condition_ref: str,
    sender_celltypes: Iterable[str] | str | None = None,
    layer: str = "data",
    celltype_col: str = "celltype",
    max_pval_adj: float = 0.05,
    min_abs_lfc: float = 0.25,
    expression_pct: float = 0.1,
    ligands_top_n: int = 30,
    targets_top_n: int = 200,
    lr_sig: WeightedNetwork[str] | None = None,
    get_ltl: bool = False,
    get_lfc: bool = False,
    get_prioritization_table: bool = False,
    case_control: bool = True,
    use_scanpy: bool = False,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> dict[str, Any]:
    """
    Runs a standard nichenet analysis.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    predictor : LigandActivityPredictor
        the predictor which contains the ligand-target matrix
    lr_network : LigandReceptorNetwork
        the ligand-receptor network containing the ligand-receptor interactions (ligands that aren't in the
        ligand-target matrix are left out with a warning)
    receiver : str
        the receiver cell type
    condition_col : str
        the name of the column in obs which contains the conditions
    condition_oi : str
        the condition of interest
    condition_ref : str
        the reference condition
    sender_celltypes : Iterable[str] or str or None
        the sender cell types for the sender-focused approach, if None only the sender-agnostic analysis is performed
    layer : str
        the layer in the AnnData object which contains the (log-normalized) data matrix
    celltype_col : str
        the name of the column in obs which contains the celltypes
    max_pval_adj : float
        the upper bound for pval_adj
    min_abs_lfc : float
        the lower bound for the absolute log fold change of the genes of interest
    expression_pct : float
        the minimum fraction of the cells of a cell type that must express a gene for it to be considered expressed
        (receiver and sender genes); also used as `min_pct` for the differential expression: genes are only tested if
        they're expressed in at least this fraction of the cells of one of the compared groups
    ligands_top_n : int
        the amount of ligands that are considered to be the best upstream ligands
    targets_top_n : int
        the number of target genes to consider per ligand when performing the target gene inference
    lr_sig : WeightedNetwork or None
        a weighted network containing the ligand-receptor interactions and their weights
        if None, the ligand receptor links are not computed
    get_ltl : bool
        if true, the active ligand-target links are computed and returned
    get_lfc : bool
        if true, the log fold changes are computed and returned
    get_prioritization_table : bool
        if true, the prioritization table is computed and returned
    case_control : bool
        the case_control argument for generate_info_tables
    use_scanpy : bool
        if true, use scanpy.tl.rank_genes_groups to compute the metrics (lfc, p-values, pct)
    lfc_denormalize : Callable or None
        the function that undoes the log of the layer, None if the layer isn't log-transformed. It is applied before
        the log fold changes are computed (of the gene set of interest, of lfcs and of the prioritization table) and
        before the average expression of the prioritization table is computed. The default, expm1, is for natural-log
        data and gives nichenetr's results (see generate_info_tables).
    target_evaluation_metric : string
        the target prediction evaluation metric to compute (ligands are ranked based on this metric)

    Returns
    -------
    dict
        a dictionary which contains the output of the analysis, it contains the following objects (depending on certain arguments)

        for the sender-agnostic approach:

            best_upstream_ligands : list of gene_t
                the top scoring ligands in the sender-agnostic approach
            ligand_activities_sorted : list of tuple
                (ligand, dict of metric -> value) tuples with the computed metrics for each ligand in the
                sender-agnostic approach, sorted from the most to the least active ligand
            active_ligand_target_links : list of tuple
                list of (ligand, target, weight) tuples representing the ligand-target
                links in the sender-agnostic approach
            ligand_receptor_links : WeightedNetwork
                the weighted ligand-receptor links in the sender-agnostic approach
            expressed_receptors : set of gene_t
                the expressed receptors
            expressed_genes_receiver : set of gene_t
                expressed genes in the receiver
            background_expressed_genes : set of gene_t
                the background expressed genes
            prioritization_table : pandas.DataFrame
                Data frame of prioritized sender-ligand-receiver-receptor interactions
            geneset_oi : set of gene_t
                the geneset of interest

        and the following additional objects for the sender-focused approach:

            best_upstream_ligands_focused : list of gene_t
                the top scoring ligands in the sender-focused approach
            ligand_activities_sorted_focused : list of tuple
                (ligand, dict of metric -> value) tuples with the computed metrics for each ligand in the
                sender-focused approach, sorted from the most to the least active ligand
            active_ligand_target_links_focused : list of tuple
                list of (ligand, target, weight) tuples representing the ligand-target links
                in the sender-focused approach
            ligand_receptor_links_focused : WeightedNetwork
                the weighted ligand-receptor links in the sender-focused approach
            ann_focused : AnnData
                the AnnData object used in the sender-focused approach (new object derived from ann)
            lfcs : list of tuple
                the log fold changes as a list of tuples of lists where the first list of each tuple contains
                the ligands and second list contains the values
            expressed_ligands : set of gene_t
                the expressed ligands

        if get_prioritization_table is True, additionally

            prioritization_table : pandas.DataFrame
                Data frame of prioritized sender-ligand-receiver-receptor interactions, based on the sender-focused
                ligand activities (as in NicheNetR)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if get_prioritization_table is True and sender_celltypes is not provided, if expression_pct isn't between 0 and
        1, if ligands_top_n or targets_top_n is negative, if target_evaluation_metric isn't 'aupr', 'aupr_corrected',
        'auroc' or 'pearson', or if get_lfc is True and a cell type of sender_celltypes has no cells of condition_oi or
        of condition_ref
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should be of type AnnData, was {type(ann)}")
    _check_common_arguments(
        predictor, lr_network, max_pval_adj, expression_pct, targets_top_n, lfc_denormalize, target_evaluation_metric
    )
    for name, value in (
        ("receiver", receiver),
        ("condition_col", condition_col),
        ("condition_oi", condition_oi),
        ("condition_ref", condition_ref),
        ("celltype_col", celltype_col),
    ):
        if not isinstance(value, str):
            raise TypeError(f"{name} should have type str, was {type(value)}")
    if not _is_float(min_abs_lfc):
        raise TypeError(f"min_abs_lfc should have type float, was {type(min_abs_lfc)}")
    if not _is_int(ligands_top_n):
        raise TypeError(f"ligands_top_n should have type int, was {type(ligands_top_n)}")
    ligands_top_n = int(ligands_top_n)
    if ligands_top_n < 0:
        raise ValueError(f"ligands_top_n should be at least 0, was {ligands_top_n}")
    for name, value in (
        ("get_ltl", get_ltl),
        ("get_lfc", get_lfc),
        ("get_prioritization_table", get_prioritization_table),
        ("case_control", case_control),
        ("use_scanpy", use_scanpy),
    ):
        if type(value) is not bool:
            raise TypeError(f"{name} should have type bool, was {type(value)}")
    if lr_sig is not None and not isinstance(lr_sig, WeightedNetwork):
        raise TypeError(f"lr_sig should have type WeightedNetwork or None, was {type(lr_sig)}")
    sender_celltypes = _senders(sender_celltypes)
    # iterated up to four times and passed to generate_info_tables, which needs a Sequence: anything else (e.g. a
    # generator or a set) is stored in a list
    if sender_celltypes is not None and not isinstance(sender_celltypes, Sequence):
        sender_celltypes = list(sender_celltypes)
    # checked first, so the analysis doesn't run for nothing
    if get_prioritization_table and sender_celltypes is None:
        raise ValueError("sender_celltypes needs to be provided if get_prioritization_table is True")
    # the log fold changes compare the conditions within each sender cell type (checked first as well)
    if get_lfc and sender_celltypes is not None:
        for celltype in sender_celltypes:
            _check_lfc_conditions(ann, celltype, celltype_col, condition_col, condition_oi, condition_ref)
    # the results of the steps, each of its own type
    output: dict[str, Any] = {}
    expressed_genes_receiver = set(
        get_expressed_genes(receiver, ann, pct=expression_pct, celltype_col=celltype_col, layer=layer)
    )
    output["expressed_genes_receiver"] = expressed_genes_receiver
    expressed_receptors = lr_network.get_receptors().intersection(expressed_genes_receiver)
    output["expressed_receptors"] = expressed_receptors
    background_expressed_genes = predictor.get_genes().intersection(expressed_genes_receiver)
    output["background_expressed_genes"] = background_expressed_genes
    potential_ligands = _ligands_in_model(
        {key for key, group in lr_network.item_iter() if len(group.intersection(expressed_receptors)) > 0}, predictor
    )
    geneset = get_geneset_oi(
        ann,
        receiver=receiver,
        condition_oi=condition_oi,
        layer=layer,
        condition_col=condition_col,
        max_pval_adj=max_pval_adj,
        min_abs_lfc=min_abs_lfc,
        min_pct=expression_pct,
        use_scanpy=use_scanpy,
        celltype_col=celltype_col,
        lfc_denormalize=lfc_denormalize,
        condition_ref=condition_ref,
    )
    geneset.intersection_update(predictor.get_genes())
    output["geneset_oi"] = geneset
    background_expressed_genes = predictor.get_genes().intersection(expressed_genes_receiver)
    ligand_activities = predictor.predict_ligand_activities(
        geneset=geneset,
        background_expressed_genes=background_expressed_genes,
        potential_ligands=potential_ligands,
        target_evaluation_metrics=(target_evaluation_metric,),
    )
    # from the highest to the lowest activity, NaN last (e.g. pearson of a ligand without targets among the genes)
    ligand_activities_sorted = sorted(
        ligand_activities.items(), key=lambda x: (_descending_nan_last(x[1][target_evaluation_metric]), x[0])
    )
    output["ligand_activities_sorted"] = ligand_activities_sorted
    best_upstream_ligands = [e[0] for e in ligand_activities_sorted[:ligands_top_n]]
    output["best_upstream_ligands"] = best_upstream_ligands
    if get_ltl:
        output["active_ligand_target_links"] = combine_weighted_ligand_target_links(
            predictor.get_weighted_ligand_target_links(ligand, geneset, n=targets_top_n)
            for ligand in best_upstream_ligands
        )
    if lr_sig is not None:
        # a combination of ligands isn't in the ligand-receptor network
        output["ligand_receptor_links"] = get_weighted_ligand_receptor_links(
            [ligand for ligand in best_upstream_ligands if not isinstance(ligand, tuple)],
            expressed_receptors,
            lr_network,
            lr_sig,
        )
    if sender_celltypes is not None:
        expressed_genes_sender = {
            gene
            for ct in sender_celltypes
            for gene in get_expressed_genes(ct, ann, pct=expression_pct, celltype_col=celltype_col, layer=layer)
        }
        expressed_ligands = lr_network.get_ligands().intersection(expressed_genes_sender)
        output["expressed_ligands"] = expressed_ligands
        potential_ligands_focused = potential_ligands.intersection(expressed_genes_sender)
        ligand_activities_focused = {
            key: val for key, val in ligand_activities.items() if key in potential_ligands_focused
        }
        ligand_activities_sorted_focused = sorted(
            ligand_activities_focused.items(),
            key=lambda x: (_descending_nan_last(x[1][target_evaluation_metric]), x[0]),
        )
        output["ligand_activities_sorted_focused"] = ligand_activities_sorted_focused
        best_upstream_ligands_focused = [e[0] for e in ligand_activities_sorted_focused[:ligands_top_n]]
        output["best_upstream_ligands_focused"] = best_upstream_ligands_focused
        if get_ltl:
            output["active_ligand_target_links_focused"] = combine_weighted_ligand_target_links(
                predictor.get_weighted_ligand_target_links(ligand, geneset, n=targets_top_n)
                for ligand in best_upstream_ligands_focused
            )
        if lr_sig is not None:
            output["ligand_receptor_links_focused"] = get_weighted_ligand_receptor_links(
                best_upstream_ligands_focused, expressed_receptors, lr_network, lr_sig
            )
        ann_focused = subset_ann(ann, val=sender_celltypes, layers=[layer], val_col=celltype_col)
        ann_focused.X = ann_focused.layers[layer]
        output["ann_focused"] = ann_focused
        if get_lfc:
            output["lfcs"] = [
                get_lfc_celltype(
                    ann,
                    celltype,
                    condition_col=condition_col,
                    condition_oi=condition_oi,
                    condition_ref=condition_ref,
                    layer=layer,
                    celltype_col=celltype_col,
                    features=best_upstream_ligands_focused,
                    denormalize=lfc_denormalize,
                )
                for celltype in sender_celltypes
            ]
        if get_prioritization_table:
            lr_network_filtered = lr_network.subset_sep(expressed_ligands, expressed_receptors)
            info_tables = generate_info_tables(
                ann,
                celltype_col,
                sender_celltypes,
                [receiver],
                lr_network_filtered,
                condition_col,
                condition_oi,
                condition_ref,
                case_control,
                use_scanpy=use_scanpy,
                layer=layer,
                denormalize=lfc_denormalize,
            )
            # the sender-focused activities, as in NicheNetR (the activities of the ligands expressed by the senders)
            output["prioritization_table"] = generate_prioritization_table(
                info_tables["sender_receiver_info"],
                info_tables["sender_receiver_de"],
                ligand_activities_sorted_focused,  # type: ignore[arg-type] # false positive
                info_tables["lr_condition_de"] if case_control else None,
                target_evaluation_metric=target_evaluation_metric,
            )
    return output


def run_nichenet_cluster_de(
    ann: AnnData,
    predictor: LigandActivityPredictor[str],
    lr_network: LigandReceptorNetwork[str],
    receiver_affected: str,
    receiver_reference: str,
    sender_celltypes: Iterable[str] | str | None = None,
    layer: str = "data",
    celltype_col: str = "celltype",
    max_pval_adj: float = 0.05,
    lfc_cutoff: float = 0.25,
    expression_pct: float = 0.1,
    ligands_top_n: int | None = 30,
    targets_top_n: int = 200,
    lfc_denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
    geneset: Literal["DE"] | Literal["up"] | Literal["down"] = "DE",
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> dict[str, Any]:
    """
    Runs a standard nichenet analysis.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    predictor : LigandActivityPredictor
        the predictor which contains the ligand-target matrix
    lr_network : LigandReceptorNetwork
        the ligand-receptor network containing the ligand-receptor interactions
    receiver_affected : str
        Name of cluster identity/identities of "affected" cells that were presumably affected by intercellular communication with other cells
    receiver_reference : str
        Name of cluster identity/identities of "steady-state" cells, before they are affected by intercellular communication with other cells
    sender_celltypes : Iterable[str] or str or None
        the sender cell types: the potential ligands are those expressed by at least one of them. If None, the ligands
        aren't filtered on their expression by senders (all genes of the data and the model count as expressed by the
        senders, as sender = "undefined" in NicheNetR, e.g. when the sender cells aren't profiled). Note that NicheNetR's
        default is sender = "all"; to get that, pass all cell types (e.g. ann.obs[celltype_col].unique()).
    layer : str
        the layer in the AnnData object which contains the data matrix
    celltype_col : str
        the name of the column in obs which contains the celltypes
    max_pval_adj : float
        the upper bound for pval_adj
    lfc_cutoff: float
        the cutoff for the logfold change
    expression_pct : float
        the minimum fraction of the cells of a cell type that must express a gene for it to be considered expressed
        (receiver and sender genes); also used as `min_pct` for the differential expression: genes are only tested if
        they're expressed in at least this fraction of the cells of one of the compared groups
    ligands_top_n : int or None
        the amount of ligands that are considered to be the best upstream ligands (None: all ligands)
    targets_top_n : int
        the number of target genes to consider per ligand when performing the target gene inference
    lfc_denormalize : Callable or None
        a denormalization function to apply prior to the calculation of the log fold changes
    geneset : str
        geneset Indicate whether to consider all DE genes between condition 1 and 2 ("DE"), or only genes upregulated in condition 1 ("up"), or only genes downregulad in condition 1 ("down").
    target_evaluation_metric : string
        the target prediction evaluation metric to compute (ligands are ranked based on this metric)

    Returns
    -------
    dict
        a dictionary which contains the output of the analysis, it contains the following objects

        for the sender-agnostic approach:

            best_upstream_ligands : list of gene_t
                the top scoring ligands in the sender-agnostic approach
            ligand_activities : dict
                the computed metrics for each ligand
            active_ligand_target_links : list of tuple
                list of (ligand, target, weight) tuples representing the ligand-target
                links in the sender-agnostic approach
            expressed_genes_sender : set of gene_t
                expressed genes in the sender
            expressed_genes_receiver_ref : set of gene_t
                expressed genes in the reference receiver
            expressed_genes_receiver_aff : set of gene_t
                expressed genes in the affected receiver
            background_expressed_genes : set of gene_t
                the background expressed genes
            geneset_oi : set of gene_t
                the geneset of interest

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if geneset is not "DE", "up" or "down", if expression_pct isn't between 0 and 1, if ligands_top_n or
        targets_top_n is negative or if target_evaluation_metric isn't 'aupr', 'aupr_corrected', 'auroc' or 'pearson'
    """
    _check_common_arguments(
        predictor, lr_network, max_pval_adj, expression_pct, targets_top_n, lfc_denormalize, target_evaluation_metric
    )
    for name, value in (("receiver_affected", receiver_affected), ("receiver_reference", receiver_reference)):
        if not isinstance(value, str):
            raise TypeError(f"{name} should have type str, was {type(value)}")
    if not _is_float(lfc_cutoff):
        raise TypeError(f"lfc_cutoff should have type float, was {type(lfc_cutoff)}")
    if ligands_top_n is not None and not _is_int(ligands_top_n):
        raise TypeError(f"ligands_top_n should have type int or None, was {type(ligands_top_n)}")
    if ligands_top_n is not None:
        ligands_top_n = int(ligands_top_n)
        if ligands_top_n < 0:
            raise ValueError(f"ligands_top_n should be at least 0, was {ligands_top_n}")
    if not isinstance(geneset, str):
        raise TypeError(f"geneset should have type str, was {type(geneset)}")
    elif geneset not in ("DE", "up", "down"):
        raise ValueError(f"geneset should be 'DE', 'up' or 'down', was {geneset}")
    # iterated once
    sender_celltypes = _senders(sender_celltypes)
    expressed_genes_receiver_ref = set(
        get_expressed_genes(receiver_reference, ann, pct=expression_pct, celltype_col=celltype_col, layer=layer)
    )
    expressed_genes_receiver_aff = set(
        get_expressed_genes(receiver_affected, ann, pct=expression_pct, celltype_col=celltype_col, layer=layer)
    )
    expressed_genes_receiver = expressed_genes_receiver_ref.union(expressed_genes_receiver_aff)
    if sender_celltypes is None:
        expressed_genes_sender = set(ann.var_names).union(predictor.get_genes(), predictor.get_ligands())
    else:
        expressed_genes_sender = {
            gene
            for ct in sender_celltypes
            for gene in get_expressed_genes(ct, ann, pct=expression_pct, celltype_col=celltype_col, layer=layer)
        }
    ann_filtered = subset_ann(ann, val=(receiver_reference, receiver_affected), layers=[layer], val_col=celltype_col)
    if geneset == "DE":
        group_metrics(
            ann_filtered,
            groupby=celltype_col,
            layer=layer,
            min_pct=expression_pct,
            min_abs_lfc=lfc_cutoff,
            lfc_denormalize=lfc_denormalize,
        )
        DE_table = ann_filtered.uns["group_metrics"]
        geneset_oi = set(DE_table[(DE_table["pval_adj"] <= max_pval_adj)]["gene"])
    else:
        group_metrics(
            ann_filtered,
            groupby=celltype_col,
            group_oi=receiver_affected,
            group_ref=receiver_reference,
            layer=layer,
            min_pct=expression_pct,
            min_abs_lfc=0,
            lfc_denormalize=lfc_denormalize,
        )
        DE_table = ann_filtered.uns["group_metrics"]
        geneset_oi = set(
            DE_table[
                (DE_table["pval_adj"] <= max_pval_adj)
                & ((DE_table["lfc"] >= lfc_cutoff) if geneset == "up" else (DE_table["lfc"] <= -lfc_cutoff))
            ]["gene"]
        )
    geneset_oi.intersection_update(predictor.get_genes())
    background_expressed_genes = predictor.get_genes().intersection(expressed_genes_receiver)
    expressed_ligands = lr_network.get_ligands().intersection(expressed_genes_sender)
    expressed_receptors = lr_network.get_receptors().intersection(expressed_genes_receiver)
    potential_ligands = _ligands_in_model(
        {
            key
            for key, group in lr_network.item_iter()
            if key in expressed_ligands and len(group.intersection(expressed_receptors)) > 0
        },
        predictor,
    )
    ligand_activities_dct = predictor.predict_ligand_activities(
        geneset=geneset_oi,
        background_expressed_genes=background_expressed_genes,
        potential_ligands=potential_ligands,
        target_evaluation_metrics=(target_evaluation_metric,),
    )
    # from the highest to the lowest activity, NaN last
    ligand_activities = sorted(
        ligand_activities_dct.items(), key=lambda x: (_descending_nan_last(x[1][target_evaluation_metric]), x[0])
    )
    best_upstream_ligands = [
        e[0] for e in (ligand_activities if ligands_top_n is None else ligand_activities[:ligands_top_n])
    ]
    active_ligand_target_links = combine_weighted_ligand_target_links(
        predictor.get_weighted_ligand_target_links(ligand, geneset_oi, n=targets_top_n)
        for ligand in best_upstream_ligands
    )
    return {
        "expressed_genes_receiver_ref": expressed_genes_receiver_ref,
        "expressed_genes_receiver_aff": expressed_genes_receiver_aff,
        "expressed_genes_sender": expressed_genes_sender,
        "geneset_oi": geneset_oi,
        "background_expressed_genes": background_expressed_genes,
        "ligand_activities": ligand_activities_dct,
        "best_upstream_ligands": best_upstream_ligands,
        "active_ligand_target_links": active_ligand_target_links,
    }


def create_ligand_activity_hist(
    ligand_activities_sorted: Iterable[tuple[GeneSymbol, dict[target_eval_metric_t, float]]],
    xtitle: str = "ligand activity",
    ytitle: str = "# ligands",
    figsize: tuple[float, float] = (6, 6),
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
    top_n: int = 30,
) -> tuple[Figure, Axes]:
    """
    Creates a ligand activity histogram with a dashed line at the activity of the top_n-th ligand.

    Parameters
    ----------
    ligand_activities_sorted : Iterable of tuple
        (ligand, dict of metric -> value) tuples with the computed metrics for each ligand, sorted from the most to
        the least active ligand (e.g. "ligand_activities_sorted" in the output of `run_nichenet`)
    xtitle : str
        the title of the x-axis
    ytitle : str
        the title of the y-axis
    figsize : tuple of float
        the size of the figure
    target_evaluation_metric : string
        the target prediction evaluation metric to use
    top_n : int
        the dashed line marks the activity of the top_n-th ligand (the last ligand if there are fewer)

    Returns
    -------
    Figure
        the figure
    Axes
        the axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if there are no ligands or top_n is smaller than 1
    """
    if not _is_int(top_n):
        raise TypeError(f"top_n should have type int, was {type(top_n)}")
    top_n = int(top_n)
    if top_n < 1:
        raise ValueError(f"top_n should be at least 1, was {top_n}")
    vals = [e[1][target_evaluation_metric] for e in ligand_activities_sorted]
    if len(vals) == 0:
        raise ValueError("ligand_activities_sorted is empty")
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(vals, bins=40, edgecolor="black")
    # axvline spans the full height of the plot
    ax.axvline(x=vals[min(top_n, len(vals)) - 1], color="red", linestyle="dashed")
    ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle)
    return (fig, ax)


def create_ligand_activity_heatmap(
    ligand_activities_sorted: Iterable[tuple[GeneSymbol, dict[target_eval_metric_t, float]]],
    title: str = "ligand activity",
    cbar_label: str = "AUPR",
    cmap: str = "YlOrRd",
    figsize: tuple[float, float] = (6, 6),
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> tuple[Figure, Axes]:
    """
    Creates a ligand activity heatmap.

    Parameters
    ----------
    ligand_activities_sorted : Iterable of tuple
        (ligand, dict of metric -> value) tuples with the computed metrics for each ligand, sorted from the most to
        the least active ligand (e.g. "ligand_activities_sorted" in the output of `run_nichenet`)
    title : str
        the title of the plot
    cbar_label : str
        the label of the color bar
    cmap : str
        the color map
    figsize : tuple of float
        the size of the figure
    target_evaluation_metric : string
        the target prediction evaluation metric to use

    Returns
    -------
    Figure
        the figure
    Axes
        the axes

    Raises
    ------
    ValueError
        if there are no ligands
    """
    # a list, so an empty generator is noticed as well
    ligand_activities_sorted = list(ligand_activities_sorted)
    if len(ligand_activities_sorted) == 0:
        raise ValueError("ligand_activities_sorted is empty")
    ligands, metrics = zip(*ligand_activities_sorted, strict=True)
    fig, ax = heatmap_1d(
        [e[target_evaluation_metric] for e in metrics],
        labels=ligands,
        title=title,
        cbar_label=cbar_label,
        cmap=cmap,
        figsize=figsize,
    )
    ax.invert_yaxis()
    return (fig, ax)


def create_regulatory_potential_heatmap(
    predictor: LigandActivityPredictor[str],
    active_ligand_target_links: Sequence[tuple[str, str, float]],
    xtitle: str = "predicted target genes",
    ytitle: str = "prioritized ligands",
    cbar_label: str = "regulatory potential",
    cmap: str | Colormap = "Blues",
    figsize: tuple[float, float] = (6, 6),
) -> tuple[Figure, Axes]:
    """
    Creates a regulatory potential heatmap.

    Parameters
    ----------
    predictor : LigandActivityPredictor
        the predictor which contains the ligand-target matrix
    active_ligand_target_links : list of tuple
        list of (ligand, target, weight) tuples representing the ligand-target links
    xtitle : str
        the title of the x-axis
    ytitle : str
        the title of the y-axis
    cbar_label : str
        the label of the color bar
    cmap : str
        the color map
    figsize : tuple of float
        the size of the figure

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    ligand_target_vis, targets, ligands = prepare_ligand_target_visualization(
        predictor, active_ligand_target_links, cutoff=0.33
    )
    return heatmap_2d(
        ligand_target_vis.transpose(),
        xlabels=targets,
        ylabels=ligands,
        xtitle=xtitle,
        ytitle=ytitle,
        cbar_label=cbar_label,
        cmap=cmap,
        figsize=figsize,
    )


def create_prior_interaction_potential_heatmap(
    ligand_receptor_links: WeightedNetwork[str],
    xtitle: str = "receptors",
    ytitle: str = "ligands",
    cbar_label: str = "prior interaction potential",
    cmap: str | Colormap = "Oranges",
    figsize: tuple[float, float] = (6, 6),
    clustering: Literal["correlation"] | Literal["binary"] = "correlation",
    order_hclust: Literal["both"] | Literal["ligands"] | Literal["receptors"] | Literal["none"] = "both",
    ligand_ranking: Iterable[str] | None = None,
) -> tuple[Figure, Axes]:
    """
    Creates a prior interaction potential heatmap.

    Parameters
    ----------
    ligand_receptor_links : WeightedNetwork
        the weighted ligand-receptor links in the sender-agnostic approach; a link that occurs more than once gets its
        last weight, see `visualization.prepare_ligand_receptor_visualization`
    xtitle : str
        the title of the x-axis
    ytitle : str
        the title of the y-axis
    cbar_label : str
        the label of the color bar
    cmap : str
        the color map
    figsize : tuple of float
        the size of the figure
    clustering : str
        how the ligands and receptors are ordered: "correlation" or "binary" (as NicheNetR), see
        `visualization.prepare_ligand_receptor_visualization`.
        Default: "correlation"
    order_hclust : str
        which of them are clustered: "both", "ligands", "receptors" or "none" (as NicheNetR), see
        `visualization.prepare_ligand_receptor_visualization`.
        Default: "both"
    ligand_ranking : Iterable of str or None
        the ligands from best to worst (e.g. "best_upstream_ligands" in the output of `run_nichenet`), drawn with the
        best ligand at the top when the ligands aren't clustered, see
        `visualization.prepare_ligand_receptor_visualization`.
        Default: None

    Returns
    -------
    Figure
        the figure
    Axes
        the axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if clustering isn't "correlation" or "binary", order_hclust isn't "both", "ligands", "receptors" or "none", or
        ligand_ranking (when it's used) doesn't contain every ligand of ligand_receptor_links
    """
    mat, ligands, receptors = prepare_ligand_receptor_visualization(
        ligand_receptor_links, clustering=clustering, order_hclust=order_hclust, ligand_ranking=ligand_ranking
    )
    return heatmap_2d(
        mat,
        xlabels=receptors,
        ylabels=ligands,
        xtitle=xtitle,
        ytitle=ytitle,
        cbar_label=cbar_label,
        cmap=cmap,
        figsize=figsize,
    )


def create_lfc_heatmap(
    sender_celltypes: list[str],
    ligand_activities: dict[GeneSymbol, dict[str, float]],
    lfcs: list[tuple[list[GeneSymbol], list[float]]],
    xtitle: str = "cell types",
    ytitle: str = "prioritized ligands",
    cbar_label: str = "LFC",
    cmap: str | Colormap = "seismic",
    figsize: tuple[float, float] = (6, 6),
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> tuple[Figure, Axes]:
    """
    Creates an LFC heatmap.

    Parameters
    ----------
    sender_celltypes : list of str
        the sender cell types
    ligand_activities : dict
        the computed metrics for each ligand
    lfcs : list of tuple
        the log fold changes as a list of tuples of lists where the first list of each tuple contains the ligands and second list contains the values
    xtitle : str
        the title of the x-axis
    ytitle : str
        the title of the y-axis
    cbar_label : str
        the label of the color bar
    cmap : str
        the color map
    figsize : tuple of float
        the size of the figure
    target_evaluation_metric : string
        the target prediction evaluation metric to use

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    lfcs_dct = combine_by_key(*lfcs)
    # sort by ligand activity, from the highest to the lowest, NaN last
    ligands, vals = zip(
        *(
            (ligand, metrics_vals[1])
            for ligand, metrics_vals in sorted(
                combine_dicts(ligand_activities, lfcs_dct).items(),
                key=lambda x: _descending_nan_last(x[1][0][target_evaluation_metric]),
            )
        ),
        strict=True,
    )
    fig, ax = heatmap_2d(
        np.vstack(vals),
        xlabels=sender_celltypes,
        ylabels=ligands,
        xtitle=xtitle,
        ytitle=ytitle,
        cbar_label=cbar_label,
        cbar_position="right",
        cbar_orientation="vertical",
        cmap=cmap,
        figsize=figsize,
    )
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    return (fig, ax)


def _create_circos_plot(
    circos_links: Iterable[tuple[tuple[str, str], tuple[str, str]]],
    colors: dict[str, str],
    inter_space: float = 5,
    intra_space: float = 1,
    opacity: Iterable[float] | None = None,
    separate_sender_receiver: bool = True,
    sender_receiver_space: float = 0,
) -> tuple[Figure, Axes]:
    # a list: its len is needed for the default weights and the length check
    circos_links = list(circos_links)
    # iterated twice (its maximum and the value of each link) and its len is needed: anything that isn't a Collection
    # (e.g. a generator) is stored in a list
    if opacity is None:
        weights: Collection[float] = [1.0] * len(circos_links)
    else:
        weights = opacity if isinstance(opacity, Collection) else list(opacity)
    if len(weights) != len(circos_links):
        raise ValueError(f"opacity should have a value for each of the {len(circos_links)} links, had {len(weights)}")
    max_weight = max(weights, default=1.0)

    # Each rectangle is identified by (role, group, gene) and each sector by (role, group), with role "send" or "rec"
    # (or "" if senders and receivers aren't separated). The names are kept as tuples, so groups and genes can contain
    # any character.
    def sector_name(role: str, group: str) -> str:
        return f"{role}_{group}" if role else group

    send_role, rec_role = ("send", "rec") if separate_sender_receiver else ("", "")
    link_count_out: dict[tuple[str, str, str], int] = {}
    link_count_in: dict[tuple[str, str, str], int] = {}
    links = []
    # count the links of each rectangle; the n-th link of a rectangle starts at position n - 1 within the rectangle
    for ((sender_group, sender), (receiver_group, receiver)), weight in zip(circos_links, weights, strict=True):
        key_out = (send_role, sender_group, sender)
        key_in = (rec_role, receiver_group, receiver)
        link_count_out[key_out] = link_count_out.get(key_out, 0) + 1
        link_count_in[key_in] = link_count_in.get(key_in, 0) + 1
        links.append((key_out, key_in, weight / max_weight, link_count_out[key_out], link_count_in[key_in]))
    # the genes of each sector (in order of appearance, a set had a different order in every Python session) and the
    # size of each sector (its links + the space between its genes)
    sector2group: dict[str, str] = {}
    sector_genes: dict[str, list[str]] = {}
    group_sizes: dict[str, float] = {}
    for (role, group, gene), count in chain(link_count_in.items(), link_count_out.items()):
        name = sector_name(role, group)
        sector2group[name] = group
        if name in group_sizes:
            sector_genes[name].append(gene)
            group_sizes[name] += count + intra_space
        else:
            sector_genes[name] = [gene]
            group_sizes[name] = count
    if separate_sender_receiver:
        # pycirclize doesn't let you order the sectors, they're drawn in the order of group_sizes:
        # the receiver sectors ("rec_...") first, then the sender sectors ("send_...")
        group_sizes = dict(sorted(group_sizes.items(), key=lambda x: x[0]))
        if sender_receiver_space > 0:
            # extra space at the start of the first receiver sector and the end of the last receiver sector
            rec_sector_count = len({group for _, group, _ in link_count_in})
            keys = list(group_sizes.keys())
            for i in (0, rec_sector_count - 1):
                group_sizes[keys[i]] += sender_receiver_space
    circos = Circos(
        sectors=group_sizes,
        space=(
            inter_space
            * (360 / (sum(group_sizes.values()) + (len(group_sizes) - 1) * inter_space + 2 * sender_receiver_space))
        ),
    )
    link_count = {
        (sector_name(role, group), gene): count
        for (role, group, gene), count in chain(link_count_in.items(), link_count_out.items())
    }
    rects: dict[str, dict[str, float]] = {}
    # create a track for each sector and add the rectangles
    start = sender_receiver_space if separate_sender_receiver else 0
    for sector in circos.sectors:
        name = sector.name
        sub_rects: dict[str, float] = {}
        rects[name] = sub_rects
        track = sector.add_track((95, 100))
        for gene in sector_genes[name]:
            end = start + link_count[(name, gene)]
            track.rect(start, end, fc=colors[sector2group[name]])
            sub_rects[gene] = start
            track.text(
                gene, (end + start) / 2, r=track.r_center + track.r_size + len(gene) + 4, size=6, orientation="vertical"
            )
            start = end + intra_space
        start = 0
    # link the rectangles
    for (s_role, s_group, sender), (r_role, r_group, receiver), weight, send_pos, rec_pos in links:
        sender_sector = sector_name(s_role, s_group)
        receiver_sector = sector_name(r_role, r_group)
        circos.link(
            (sender_sector, rects[sender_sector][sender] + send_pos - 1, rects[sender_sector][sender] + send_pos),
            (
                receiver_sector,
                rects[receiver_sector][receiver] + rec_pos - 1,
                rects[receiver_sector][receiver] + rec_pos,
            ),
            direction=1,
            color=colors[s_group],
            alpha=weight,
        )
    # add a legend to the plot
    fig = circos.plotfig()
    circos.ax.legend(
        handles=[Patch(color=color, label=celltype) for celltype, color in colors.items()],
        bbox_to_anchor=(0, 1.1),
        loc="right",
        ncols=1,
    )
    return (fig, circos.ax)


def create_ligand_receptor_links_prioritization_circos_plot(
    senders: Iterable[str],
    receivers: Iterable[str],
    ligands: Iterable[str],
    receptors: Iterable[str],
    colors: dict[str, str],
    inter_space: float = 5,
    intra_space: float = 1,
    opacity: Iterable[float] | None = None,
    sender_receiver_space: float = 0,
) -> tuple[Figure, Axes]:
    """
    Creates a circos plot showing the links between ligands and receptors.

    Parameters
    ----------
    senders : Iterable of str
        the sender celltypes
    receivers : Iterable of str
        the receiver celltypes
    ligands : Iterable of str
        the ligands
    receptors : Iterable of str
        the receptors
    colors : dict
        color mapping for the cell types, should include every sender and receiver cell type (a link has the color of
        its sender)
    inter_space : float
        space between celltypes
    intra_space : float
        space between genes
    opacity : Iterable of float or None
        the opacity of each link
    sender_receiver_space : float
        the extra space between sender and receiver sector groups

    Returns
    -------
    matplotlib.Figure
        the plotted figure
    matplotlib.Axes
        the axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    _check_iterable(senders, "senders", "cell types")
    _check_iterable(receivers, "receivers", "cell types")
    _check_iterable(ligands, "ligands", "gene symbols")
    _check_iterable(receptors, "receptors", "gene symbols")
    if not isinstance(colors, dict):
        raise TypeError(f"colors should have type dict[str, str], was {type(colors)}")
    if not _is_float(inter_space):
        raise TypeError(f"inter_space should have type float, was {type(inter_space)}")
    if not _is_float(intra_space):
        raise TypeError(f"intra_space should have type float, was {type(intra_space)}")
    if opacity is not None and not isinstance(opacity, Iterable):
        raise TypeError(f"opacity should have type Iterable[float], was {type(opacity)}")
    return _create_circos_plot(
        zip(zip(senders, ligands, strict=True), zip(receivers, receptors, strict=True), strict=True),
        colors=colors,
        inter_space=inter_space,
        intra_space=intra_space,
        opacity=opacity,
        sender_receiver_space=sender_receiver_space,
    )


def create_ligand_links_circos_plot(
    circos_links: pd.DataFrame,
    colors: dict[str, str],
    dest_name: str,
    inter_space: float = 5,
    intra_space: float = 1,
    opacity: Iterable[float] | None = None,
    sender_receiver_space: float = 0,
) -> tuple[Figure, Axes]:
    """
    Creates a circos plot showing the links between ligands and their targets or receptors.

    Parameters
    ----------
    circos_links : pandas.DataFrame
        dataframe with one row per link and the columns 'ligand', 'ligand_type' (the cell type the ligand is assigned
        to, e.g. by visualization.assign_ligands_to_celltype) and `dest_name` (the receiving genes)
    colors : dict
        color mapping for the ligand types and `dest_name`, e.g. {'General': ..., 'NK': ..., 'target': ...}
    dest_name : str
        the column with the receiving genes, also used as the name (and color key) of the receiving sector, e.g.
        'target' or 'receptor'
    inter_space : float
        space between celltypes
    intra_space : float
        space between genes
    opacity : Iterable of float or None
        the opacity of each link (relative to the largest value), e.g. circos_links['weight']
    sender_receiver_space : float
        the extra space between sender and receiver sector groups

    Returns
    -------
    matplotlib.Figure
        the plotted figure
    matplotlib.Axes
        the axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if opacity doesn't have one value per link
    """
    if type(circos_links) is not pd.DataFrame:
        raise TypeError(f"circos_links should have type pandas.DataFrame, was {type(circos_links)}")
    if not isinstance(colors, dict):
        raise TypeError(f"colors should have type dict[str, str], was {type(colors)}")
    if not isinstance(dest_name, str):
        raise TypeError(f"dest_name should have type str, was {type(dest_name)}")
    if not _is_float(inter_space):
        raise TypeError(f"inter_space should have type float, was {type(inter_space)}")
    if not _is_float(intra_space):
        raise TypeError(f"intra_space should have type float, was {type(intra_space)}")
    if opacity is not None and not isinstance(opacity, Iterable):
        raise TypeError(f"opacity should have type Iterable[float], was {type(opacity)}")
    return _create_circos_plot(
        zip(
            zip(circos_links["ligand_type"].tolist(), circos_links["ligand"].tolist(), strict=True),
            zip(repeat(dest_name, len(circos_links)), circos_links[dest_name].tolist(), strict=True),
            strict=True,
        ),
        colors,
        inter_space,
        intra_space,
        opacity=opacity,
        sender_receiver_space=sender_receiver_space,
    )


def generate_info_tables(
    ann: AnnData,
    celltype_col: str,
    senders_oi: Sequence[str],
    receivers_oi: Sequence[str],
    lr_network_filtered: LigandReceptorNetwork[GeneSymbol],
    condition_col: str,
    condition_oi: str,
    condition_ref: str,
    case_control: bool = False,
    use_scanpy: bool = False,
    layer: str = "data",
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | None = np.expm1,  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
) -> dict[str, pd.DataFrame]:
    """
    Calculate differential expression, average expression, and condition specificity of ligands and receptors.

    Parameters
    ----------
    ann : AnnData
        the AnnData object
    celltype_col : str
        the column in ann.obs which contains the celltypes
    senders_oi : list of str
        the sender celltypes of interest
    receivers_oi : list of str
        the receiver celltypes of interest
    lr_network_filtered : LigandReceptorNetwork
        the filtered ligand-receptor network
    condition_col : str
        the column in ann.obs which contains the conditions
    condition_oi : str
        the condition of interest
    condition_ref : str
        the reference condition
    case_control : bool
        if True, calculate condition specificity, else only calculate cell type specificity
    use_scanpy : bool
        if true, use scanpy.rank_genes_groups to compute the metrics
    layer : str
        the layer with the log-normalized data (as Seurat's data slot), used for the differential expression, the
        condition specificity and the average expression (averaged after denormalize, as Seurat's AverageExpression)
    denormalize : Callable or None
        the function that undoes the log of the layer, before the log fold changes of the differential expression and
        the condition specificity are computed and before the expression is averaged; None if the layer isn't
        log-transformed. The default, expm1, is for natural-log data and gives nichenetr's results (Seurat assumes
        natural log; nichenetr can change it for the log fold changes, but not for the average expression). Not used
        for the differential expression if use_scanpy is True (scanpy computes its own log fold changes).

    Returns
    -------
    dict
        dictionary containing the three dataframes:
        "sender_receiver_de",
        "sender_receiver_info",
        "lr_condition_de"

    Notes
    -----
    "lr_condition_de" is only present if case_control is True. ann (including ann.uns) is not changed.
    """
    lr_genes = lr_network_filtered.get_ligands().union(lr_network_filtered.get_receptors())
    output = {
        "sender_receiver_de": process_table_to_ic(
            calculate_de(
                ann,
                celltype_col,
                condition_oi,
                condition_col,
                layer=layer,
                features=lr_genes,
                use_scanpy=use_scanpy,
                lfc_denormalize=denormalize,
            ),
            "celltype_DE",
            lr_network_filtered,
            senders_oi,
            receivers_oi,
            celltype_col=celltype_col,
        ),
        "sender_receiver_info": process_table_to_ic(
            get_avg_exp(
                ann,
                celltype_col,
                condition_oi,
                condition_col,
                layer=layer,
                log_normalized=True,
                denormalize=denormalize,
            ),
            "expression",
            lr_network_filtered,
            celltype_col=celltype_col,
        ),
    }
    if case_control:
        # group_metrics stores its result in ann.uns["group_metrics"], the caller's value is restored afterwards; only
        # the ligands and receptors are tested (the other genes aren't used, pval_adj still accounts for all genes)
        missing = object()
        previous = ann.uns.get("group_metrics", missing)
        try:
            group_metrics(
                ann,
                groupby=condition_col,
                group_oi=condition_oi,
                group_ref=condition_ref,
                layer=layer,
                features=lr_genes,
                lfc_denormalize=denormalize,
            )
            res = ann.uns["group_metrics"]
        finally:
            if previous is missing:
                ann.uns.pop("group_metrics", None)
            else:
                ann.uns["group_metrics"] = previous
        output["lr_condition_de"] = process_table_to_ic(
            res[["gene", "lfc", "pval", "pval_adj"]], "group_DE", lr_network_filtered, celltype_col=celltype_col
        )
    return output


def infer_supporting_datasources(
    tf_signaling: pd.DataFrame,
    tf_regulatory: pd.DataFrame,
    lr_network: pd.DataFrame,
    sig_network: pd.DataFrame,
    gr_network: pd.DataFrame,
) -> pd.DataFrame:
    """
    Get the data sources that support the specific interactions in the extracted ligand-target signaling subnetwork.

    Parameters
    ----------
    tf_signaling : pandas.DataFrame
        dataframe which contains weighted ligand-receptor and signaling interactions  (from, to, weight)
    tf_regulatory : pandas.DataFrame
        dataframe which contains weighted gene regulatory interactions (from, to, weight)
    lr_network : pandas.DataFrame
        dataframe which contains ligand-receptor interactions
    sig_network : pandas.DataFrame
        dataframe which contains signaling interactions
    gr_network : pandas.DataFrame
        dataframe which contains gene regulatory interactions

    Returns
    -------
    pandas.DataFrame
        the integrated weighted ligand-signaling and gene regulatory network data frames

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(tf_signaling) is not pd.DataFrame:
        raise TypeError(f"tf_signaling should have type pandas.DataFrame, was {type(tf_signaling)}")
    if type(tf_regulatory) is not pd.DataFrame:
        raise TypeError(f"tf_regulatory should have type pandas.DataFrame, was {type(tf_regulatory)}")
    if type(lr_network) is not pd.DataFrame:
        raise TypeError(f"lr_network should have type pandas.DataFrame, was {type(lr_network)}")
    if type(sig_network) is not pd.DataFrame:
        raise TypeError(f"sig_network should have type pandas.DataFrame, was {type(sig_network)}")
    if type(gr_network) is not pd.DataFrame:
        raise TypeError(f"gr_network should have type pandas.DataFrame, was {type(gr_network)}")
    signaling_filtered = tf_signaling[["from", "to"]]
    signaling_filtered = signaling_filtered.merge(pd.concat((lr_network, sig_network)), on=("from", "to"), how="inner")
    signaling_filtered["layer"] = "ligand_signaling"
    regulatory_filtered = tf_regulatory[["from", "to"]]
    regulatory_filtered = regulatory_filtered.merge(gr_network, on=("from", "to"), how="inner")
    regulatory_filtered["layer"] = "regulatory"
    return pd.concat((regulatory_filtered, signaling_filtered))


def calculate_fraction_top_predicted(
    affected_gene_predictions: pd.DataFrame, quantile_cutoff: float = 0.95
) -> pd.DataFrame:
    """
    Determine the fraction of genes belonging to the geneset or background to the top-predicted genes.

    Parameters
    ----------
    affected_gene_predictions : pandas.DataFrame
        dataframe which contains "response" and "prediction" columns
    quantile_cutoff : float
        Quantile of which genes should be considered as top-predicted targets.
        Default: 0.95

    Returns
    -------
    pandas.DataFrame
        A dataframe indicating the number of genes belonging to the gene set of interest or background (true_target column),
        the number and fraction of genes of these groups that were part of the top predicted targets in a specific
        cross-validation round.

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(affected_gene_predictions) is not pd.DataFrame:
        raise TypeError(
            f"affected_gene_predictions should have type pandas.DataFrame, was {type(affected_gene_predictions)}"
        )
    if not _is_float(quantile_cutoff):
        raise TypeError(f"quantile_cutoff should have type float, was {type(quantile_cutoff)}")
    prediction = affected_gene_predictions["prediction"]
    predicted_positive = (
        affected_gene_predictions[["response", "prediction"]]
        .rename(columns={"prediction": "positive_prediction"})[prediction >= np.quantile(prediction, quantile_cutoff)]
        .groupby("response")
        .count()
    )
    predicted_positive.index.name = "true_target"
    predicted_positive = predicted_positive.reset_index()
    all = (
        affected_gene_predictions[["response", "prediction"]]
        .rename(columns={"response": "true_target", "prediction": "n"})
        .groupby("true_target")
        .count()
    )
    all = all.reset_index()
    all = all.merge(predicted_positive, on="true_target", how="inner")
    all["fraction_positive_predicted"] = all["positive_prediction"] / all["n"]
    return all


def calculate_fraction_top_predicted_fisher(
    affected_gene_predictions: pd.DataFrame, quantile_cutoff: float = 0.95
) -> "SignificanceResult[float]":
    """
    Performs a Fisher's exact test to determine whether genes belonging to the gene set of interest are more likely to be part
    of the top-predicted targets.

    Parameters
    ----------
    affected_gene_predictions : pandas.DataFrame
        dataframe which contains "response" and "prediction" columns
    quantile_cutoff : float
        Quantile of which genes should be considered as top-predicted targets.
        Default: 0.95

    Returns
    -------
    object
        summary of the Fisher's exact test, has attributes "statistic" and "pvalue" (see scipy.stats.fisher_exact)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(affected_gene_predictions) is not pd.DataFrame:
        raise TypeError(
            f"affected_gene_predictions should have type pandas.DataFrame, was {type(affected_gene_predictions)}"
        )
    if not _is_float(quantile_cutoff):
        raise TypeError(f"quantile_cutoff should have type float, was {type(quantile_cutoff)}")
    prediction = affected_gene_predictions["prediction"]
    predicted_positive = (
        affected_gene_predictions[["response", "prediction"]]
        .rename(columns={"prediction": "positive_prediction"})[prediction >= np.quantile(prediction, quantile_cutoff)]
        .groupby("response")
        .count()
    )
    predicted_positive = predicted_positive.reset_index()
    all = (
        affected_gene_predictions[["response", "prediction"]]
        .rename(columns={"prediction": "n"})
        .groupby("response")
        .count()
    )
    all = all.reset_index()
    df = all.merge(predicted_positive, on="response", how="left")
    df["positive_prediction"] = np.nan_to_num(df["positive_prediction"])
    true_res = df[df["response"] == 1]
    false_res = df[df["response"] == 0]
    tp = true_res["positive_prediction"].iloc[0]
    fp = false_res["positive_prediction"].iloc[0]
    fn = true_res["n"].iloc[0] - true_res["positive_prediction"].iloc[0]
    tn = false_res["n"].iloc[0] - false_res["positive_prediction"].iloc[0]
    return fisher_exact(np.array([[tp, fp], [fn, tn]]), alternative="greater")


def get_top_predicted_genes(affected_gene_predictions: pd.DataFrame, quantile_cutoff: float = 0.95) -> pd.DataFrame:
    """
    Find which genes were among the top-predicted targets genes in a specific cross-validation round and see whether these
    genes belong to the gene set of interest as well.

    Parameters
    ----------
    affected_gene_predictions : pandas.DataFrame
        dataframe which contains "response" and "prediction" columns
    quantile_cutoff : float
        Quantile of which genes should be considered as top-predicted targets.
        Default: 0.95

    Returns
    -------
    pandas.DataFrame
        A dataframe indicating for every gene whether it belongs to the geneset and whether it belongs to the top-predicted genes
        in a specific cross-validation round.

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(affected_gene_predictions) is not pd.DataFrame:
        raise TypeError(
            f"affected_gene_predictions should have type pandas.DataFrame, was {type(affected_gene_predictions)}"
        )
    if not _is_float(quantile_cutoff):
        raise TypeError(f"quantile_cutoff should have type float, was {type(quantile_cutoff)}")
    prediction = affected_gene_predictions["prediction"]
    predicted_positive = affected_gene_predictions.copy()
    predicted_positive["predicted_top_target"] = prediction >= np.quantile(prediction, quantile_cutoff)
    predicted_positive = predicted_positive.rename(columns={"response": "true_target"})
    return predicted_positive[["gene", "true_target", "predicted_top_target"]]


def normalize_single_cell_ligand_activities(ligand_activities: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize single-cell ligand activities to make ligand activities over different cells comparable.

    Parameters
    ----------
    ligand_activities : pandas.DataFrame
        Output from the function "predict_single_cell_ligand_activities"

    Returns
    -------
    pandas.DataFrame
        A dataframe with the cells as index and the ligands as columns: the aupr of each ligand in each cell,
        normalized per cell with the modified z-score (normalization.scaling_modified_zscore); NaN for a cell and
        ligand without an activity in ligand_activities.

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if ligand_activities has no rows
    """
    if type(ligand_activities) is not pd.DataFrame:
        raise TypeError(f"ligand_activities should have type pandas.DataFrame, was {type(ligand_activities)}")
    if len(ligand_activities) == 0:
        raise ValueError("ligand_activities has no rows: there are no cells or no ligands to normalize")
    single_ligand_activities_aupr_norm = df_grouped_apply(
        ligand_activities[["cell", "ligand", "aupr"]],
        groupby="cell",
        func=lambda x: scaling_modified_zscore(np.array(x["aupr"])),
        dest="aupr",
    )
    return single_ligand_activities_aupr_norm.pivot(index="cell", columns="ligand", values="aupr")
