from __future__ import annotations  # Index[T] typehint can throw an Error at runtime

import os
import warnings
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import redirect_stdout
from itertools import chain, groupby, repeat
from math import isnan, sqrt
from typing import Any, Literal

import matplotlib.pyplot as plt
import matplotlib.transforms as mtrans
import networkx as nx
import numpy as np
import pandas as pd
import scipy
from adjustText import adjust_text
from anndata import AnnData
from matplotlib import colormaps as cm
from matplotlib.axes import Axes
from matplotlib.collections import PatchCollection
from matplotlib.colors import Colormap, colorConverter
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch, Polygon, Rectangle, RegularPolygon, Wedge
from matplotlib.path import Path
from matplotlib.patheffects import withStroke
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.text import Text
from matplotlib.transforms import Affine2D
from matplotlib.typing import ColorType
from scipy.sparse import csr_array, csr_matrix
from scipy.sparse.csgraph import dijkstra

from nichenetpy.ann_utils import subset_ann
from nichenetpy.network import WeightedNetwork
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.typing import (
    GeneSymbol,
    _check_iterable,
    _is_float,
    _is_int,
    _reiterable,
    nichenet_matrix,
    target_eval_metric_t,
    validate_matrix_type,
)
from nichenetpy.utils import _descending_nan_last, get_ties, linked_iter, subset_matrix


def _cluster_order(mat: np.ndarray[Any, np.dtype[np.floating]], rowvar: bool) -> np.ndarray[Any, np.dtype[np.integer]]:
    # order of the rows (rowvar=True) or columns (rowvar=False) after hierarchical clustering on 1 - correlation
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(mat, rowvar=rowvar)
    # the correlation with a constant row/column is undefined (NaN), it's treated as uncorrelated (0) with the others
    # and perfectly correlated with itself, otherwise the clustering fails on the NaN distances
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)  # pyright: ignore[reportArgumentType] # np.corrcoef of a matrix is a matrix
    corr = 1 - corr
    dist = scipy.spatial.distance.cdist(corr, corr)  # pyright: ignore[reportArgumentType] # a matrix, see above
    clust = scipy.cluster.hierarchy.ward(scipy.spatial.distance.squareform(dist))
    return scipy.cluster.hierarchy.leaves_list(clust)


def _binary_cluster_order(
    mat: np.ndarray[Any, np.dtype[np.floating]], rowvar: bool
) -> np.ndarray[Any, np.dtype[np.integer]]:
    # order of the rows (rowvar=True) or columns (rowvar=False) after Ward clustering on the binary distance (whether
    # a value is non-zero), as NicheNetR's dist(method = "binary") with hclust(method = "ward.D2"): the binary distance
    # is the Jaccard distance and scipy's ward is ward.D2
    present = mat != 0 if rowvar else (mat != 0).T
    clust = scipy.cluster.hierarchy.ward(scipy.spatial.distance.pdist(present, "jaccard"))
    return scipy.cluster.hierarchy.leaves_list(clust)


def reorder_labels(
    mat: np.ndarray[Any, np.dtype[np.floating]],
    row_labels: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol],
    col_labels: Sequence[GeneSymbol] | np.ndarray[Any, np.dtype[np.str_ | np.integer]] | pd.Index[GeneSymbol],
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], list[GeneSymbol], list[GeneSymbol]]:
    """
    Reorders the rows and columns of the matrix along with the corresponding labels based on hierarchic clustering.

    Parameters
    ----------
    mat : numpy.ndarray
        the matrix to reorder
    row_labels : Sequence of gene_t, numpy.ndarray of gene_t or pandas.Index of gene_t
        the row labels
    col_labels : Sequence of gene_t, numpy.ndarray of gene_t or pandas.Index of gene_t
        the column labels

    Returns
    -------
    numpy.ndarray
        the reordered matrix
    list[str]
        the reordered row labels
    list[str]
        the reordered column labels

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the number of labels doesn't match the shape of the matrix
    """
    if type(mat) is not np.ndarray:
        raise TypeError(f"mat should have type numpy.ndarray, was {type(mat)}")
    # any ordered sequence of labels (list, tuple, numpy array, pandas Index), not a str (one label per character)
    if isinstance(row_labels, str) or not isinstance(row_labels, (Sequence, np.ndarray, pd.Index)):
        raise TypeError(
            f"row_labels should be a Sequence, numpy.ndarray or pandas.Index of gene_t, was {type(row_labels)}"
        )
    if isinstance(col_labels, str) or not isinstance(col_labels, (Sequence, np.ndarray, pd.Index)):
        raise TypeError(
            f"col_labels should be a Sequence, numpy.ndarray or pandas.Index of gene_t, was {type(col_labels)}"
        )
    row_labels = row_labels.tolist() if isinstance(row_labels, (np.ndarray, pd.Index)) else list(row_labels)
    col_labels = col_labels.tolist() if isinstance(col_labels, (np.ndarray, pd.Index)) else list(col_labels)
    if (len(row_labels), len(col_labels)) != mat.shape:
        raise ValueError(
            f"mat has shape {mat.shape}, but there are {len(row_labels)} row labels and {len(col_labels)} column labels"
        )
    nrows, ncols = mat.shape
    if nrows > 1 and ncols > 1:
        order_cols = _cluster_order(mat, rowvar=False)
        order_rows = _cluster_order(mat, rowvar=True)
        mat = subset_matrix(mat, order_rows, order_cols)
        row_labels = [row_labels[i] for i in order_rows]  # pyright: ignore[reportAssignmentType] # correct, the argument is replaced by its converted value (pyright keeps the declared type of a parameter)
        col_labels = [col_labels[i] for i in order_cols]  # pyright: ignore[reportAssignmentType] # correct, the argument is replaced by its converted value (pyright keeps the declared type of a parameter)
    return (mat, row_labels, col_labels)  # pyright: ignore[reportReturnType] # the labels were converted to lists


def prepare_ligand_target_visualization(
    predictor: LigandActivityPredictor[GeneSymbol],
    ligand_target_links: Iterable[tuple[GeneSymbol, GeneSymbol, float]],
    cutoff: float = 0.25,
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], list[GeneSymbol], list[GeneSymbol]]:
    """
    Compute the data for a heatmap of regulatory potential.

    Parameters
    ----------
    predictor : LigandActivityPredictor
        the ligand activity predictor which contains the required ligand-target prior model
    ligand_target_links : Iterable of tuples
        Iterable of (ligand, target, regulatory_potential_scores) tuples
    cutoff : float
        quantile cutoff on the ligand-target scores of the input weighted ligand-target network, scores under this cutoff will be set to 0

    Returns
    -------
    numpy.ndarray
        a matrix giving the ligand-target regulatory potential scores between ligands of interest and their targets genes part of the gene set of interest
    list[str]
        the row labels of the matrix
    list[str]
        the column labels of the matrix

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    RuntimeError
        if a subsetted matrix has None as shape
    """
    if not isinstance(predictor, LigandActivityPredictor):
        raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
    if not isinstance(ligand_target_links, Iterable):
        raise TypeError(f"ligand_target_links should have type Iterable, was {type(ligand_target_links)}")
    if not _is_float(cutoff):
        raise TypeError(f"cutoff should have type float, was {type(cutoff)}")
    ligands, targets, weights = zip(*ligand_target_links, strict=True)
    ligands = sorted(set(ligands))
    targets = sorted(set(targets))
    # select ligands and targets that appear in ligand_target_links
    ligand_target_vis = subset_matrix(
        predictor.ligand_target_matrix,
        [predictor.gene2index(target) for target in targets],
        [predictor.ligand2index(ligand) for ligand in ligands],
    )
    ligand2index = dict(zip(ligands, range(len(ligands)), strict=True))
    target2index = dict(zip(targets, range(len(targets)), strict=True))
    # define a cutoff on the ligand-target links
    cutoff = np.quantile(weights, [cutoff])[0]
    nrows, ncols = ligand_target_vis.shape
    ligand_target_vis = np.array(
        [
            [ligand_target_vis[r, c] if ligand_target_vis[r, c] >= cutoff else 0 for c in range(ncols)]
            for r in range(nrows)
        ]
    )
    # keep only rows and columns that contain at least one non-zero element
    ligands = [ligand for ligand in ligands if any(ligand_target_vis[:, ligand2index[ligand]])]
    targets = [target for target in targets if any(ligand_target_vis[target2index[target], :])]
    ligand_target_vis = subset_matrix(
        ligand_target_vis, [target2index[target] for target in targets], [ligand2index[ligand] for ligand in ligands]
    )
    return reorder_labels(ligand_target_vis, targets, ligands)


def prepare_ligand_receptor_visualization(
    ligand_receptor_links: WeightedNetwork[GeneSymbol],
    clustering: Literal["correlation"] | Literal["binary"] = "correlation",
    order_hclust: Literal["both"] | Literal["ligands"] | Literal["receptors"] | Literal["none"] = "both",
    ligand_ranking: Iterable[GeneSymbol] | None = None,
) -> tuple[np.ndarray[Any, np.dtype[np.floating]], list[GeneSymbol], list[GeneSymbol]]:
    """
    Compute the data for a heatmap of prior interaction potential.

    Parameters
    ----------
    ligand_receptor_links : WeightedNetwork
        the weighted ligand-receptor links between a possible ligand and its receptors; a link that occurs more than
        once gets its last weight, as in `WeightedNetwork.to_dataframe` (NicheNetR raises an error)
    clustering : str
        how the ligands and receptors are ordered by hierarchical clustering (Ward):
        "correlation": on the correlation of their weights, as `reorder_labels`;
        "binary": on the binary distance (whether there is a link with a non-zero weight, the weights aren't used
        otherwise), as NicheNetR's prepare_ligand_receptor_visualization.
        With a single ligand or receptor the ligands and receptors aren't clustered.
        Default: "correlation"
    order_hclust : str
        which of them are clustered, as NicheNetR's order_hclust: "both", "ligands", "receptors" or "none".
        Receptors that aren't clustered are sorted; ligands that aren't clustered are in the reverse order of
        ligand_ranking (so `heatmap_2d`, which draws the first row at the bottom, shows the best ligand at the top, as
        NicheNetR), or sorted without ligand_ranking.
        Default: "both"
    ligand_ranking : Iterable of gene_t or None
        the ligands from best to worst (e.g. the best upstream ligands of `wrappers.run_nichenet`), only used when the
        ligands aren't clustered; it should contain every ligand of ligand_receptor_links (NicheNetR leaves the
        others out of the heatmap), ligands without links are skipped (not a single str)
        Default: None

    Returns
    -------
    numpy.ndarray
        a matrix giving the ligand-receptor prior interaction potential scores between a possible ligand and its receptors
    list[str]
        the row labels of the matrix
    list[str]
        the column labels of the matrix

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if clustering isn't "correlation" or "binary", order_hclust isn't "both", "ligands", "receptors" or "none", or
        ligand_ranking (when it's used) doesn't contain every ligand of ligand_receptor_links

    Notes
    -----
    With clustering="binary" the order can still differ from NicheNetR's when the clustering has ties: when two merges
    are equally close, R's hclust and scipy can merge a different pair first, so some rows or columns end up in a
    different order. Both orders come from a valid Ward clustering of the same distances. Ties are common with the
    binary distance, because many pairs of ligands (or receptors) have the same distance.
    """
    if not isinstance(ligand_receptor_links, WeightedNetwork):
        raise TypeError(f"ligand_receptor_links should have type WeightedNetwork, was {type(ligand_receptor_links)}")
    if not isinstance(clustering, str):
        raise TypeError(f"clustering should have type str, was {type(clustering)}")
    if clustering not in ("correlation", "binary"):
        raise ValueError(f"clustering should be 'correlation' or 'binary', was {clustering!r}")
    if not isinstance(order_hclust, str):
        raise TypeError(f"order_hclust should have type str, was {type(order_hclust)}")
    if order_hclust not in ("both", "ligands", "receptors", "none"):
        raise ValueError(f"order_hclust should be 'both', 'ligands', 'receptors' or 'none', was {order_hclust!r}")
    if ligand_ranking is not None:
        _check_iterable(ligand_ranking, "ligand_ranking", "ligands")
        # the ligands in ranking order, each once (its best position)
        ligand_ranking = list(dict.fromkeys(ligand_ranking))
    ligands = sorted(ligand_receptor_links.get_ligands())
    receptors = sorted(ligand_receptor_links.get_receptors())
    ligand2index = dict(zip(ligands, range(len(ligands)), strict=True))
    receptor2index = dict(zip(receptors, range(len(receptors)), strict=True))
    mat = np.zeros(shape=(len(ligands), len(receptors)))
    for ligand, receptor, weight in ligand_receptor_links:
        mat[ligand2index[ligand], receptor2index[receptor]] = weight
    cluster_order = _cluster_order if clustering == "correlation" else _binary_cluster_order
    # with a single ligand or receptor nothing is clustered (a correlation of one value is undefined)
    can_cluster = len(ligands) > 1 and len(receptors) > 1
    if can_cluster and order_hclust in ("both", "ligands"):
        order_ligands = cluster_order(mat, rowvar=True).tolist()
    elif ligand_ranking is not None:
        ranked = set(ligand_ranking)
        missing = [ligand for ligand in ligands if ligand not in ranked]
        if len(missing) > 0:
            raise ValueError(f"ligand_ranking should contain every ligand of ligand_receptor_links, missed {missing}")
        # reversed: heatmap_2d draws the first row at the bottom, so the best ligand is at the top
        order_ligands = [ligand2index[ligand] for ligand in reversed(ligand_ranking) if ligand in ligand2index]
    else:
        order_ligands = list(range(len(ligands)))
    if can_cluster and order_hclust in ("both", "receptors"):
        order_receptors = cluster_order(mat, rowvar=False).tolist()
    else:
        order_receptors = list(range(len(receptors)))
    mat = subset_matrix(mat, order_ligands, order_receptors)
    return (mat, [ligands[i] for i in order_ligands], [receptors[i] for i in order_receptors])


def heatmap_1d(
    vals: Iterable[float],
    labels: Collection[str],
    title: str | None = None,
    cbar_label: str | None = None,
    cmap: str | Colormap = "Greys",
    figsize: tuple[float, float] = (8, 8),
) -> tuple[Figure, Axes]:
    """
    Create a 1d heatmap using matplotlib.

    Parameters
    ----------
    vals : Iterable of float
        the values to plot
    labels : Collection of str
        the labels of the values
    title : str or None
        the title of the plot
    cbar_label : str or None
        the label of the color bar
    cmap : str or Colormap
        the name of the color map or a color map
    figsize : tuple of float
        the size of figure

    Returns
    -------
    Figure
        the matplotlib figure
    Axes
        the matplotlib axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if not isinstance(vals, Iterable):
        raise TypeError(f"vals should have type Iterable, was {type(vals)}")
    if not isinstance(labels, Collection):
        raise TypeError(f"labels should have type Collection, was {type(labels)}")
    if isinstance(cmap, str):
        cmap = cm[cmap]
    elif not isinstance(cmap, Colormap):
        raise TypeError(f"cmap should have type str or Colormap, was {type(cmap)}")
    if type(figsize) is not tuple:
        raise TypeError(f"figsize should have type tuple, was {type(figsize)}")
    fig, ax = plt.subplots(figsize=figsize)
    ys = range(len(labels) + 1)
    im = ax.pcolormesh([0, 1], ys, [[val] for val in vals], cmap=cmap)
    ax.get_xaxis().set_visible(False)
    ax.set_yticks(np.arange(len(labels)) + 0.5, labels=labels)
    if title is not None:
        if not isinstance(title, str):
            raise TypeError(f"title should have type str, was {type(title)}")
        ax.set_title(title)
    fig.tight_layout()
    if cbar_label is not None:
        if not isinstance(cbar_label, str):
            raise TypeError(f"cbar_label should have type str, was {type(cbar_label)}")
        plt.colorbar(im, label=cbar_label)
    return (fig, ax)


def heatmap_2d(
    mat: Sequence[Sequence[float]] | np.ndarray[Any, np.dtype[np.floating]],
    xlabels: Collection[str],
    ylabels: Collection[str],
    xtitle: str | None = None,
    ytitle: str | None = None,
    cbar_label: str | None = None,
    cbar_position: str = "top",
    cbar_orientation: str = "horizontal",
    cmap: str | Colormap = "Greys",
    figsize: tuple[float, float] = (5, 5),
) -> tuple[Figure, Axes]:
    """
    Create a 2d heatmap using matplotlib.

    Parameters
    ----------
    mat : numpy.ndarray or sparse matrix or list of list of float
        a matrix of values to plot (a list of rows)
    xlabels : Collection of str
        the labels of the x values
    ylabels : Collection of str
        the labels of the y values
    xtitle : str or None
        the title of the x-axis
    ytitle : str or None
        the title of the y-axis
    cbar_label : str or None
        the label of the color bar
    cbar_position : str
        the position of the color bar ("top", "bottom", "left" or "right")
    cbar_orientation : str
        the orientation of the color bar ("horizontal", "vertical")
    cmap : str or Colormap
        the name of the color map or a color map
    figsize : tuple of float
        the size of figure

    Returns
    -------
    Figure
        the matplotlib figure
    Axes
        the matplotlib axes

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid
    """
    if isinstance(mat, Sequence):
        # a list (or tuple) of rows
        mat = np.asarray(mat, dtype=np.float64)
    else:
        validate_matrix_type(mat, f"mat should have type nichenet_matrix or list, was {type(mat)}", "mat")
        if not isinstance(mat, np.ndarray):
            mat = mat.toarray()  # pcolormesh needs a dense matrix
    if mat.ndim != 2:
        raise ValueError(f"mat should be 2-dimensional, had shape {mat.shape}")
    if not isinstance(xlabels, Collection):
        raise TypeError(f"xlabels should have type Collection, was {type(xlabels)}")
    if not isinstance(ylabels, Collection):
        raise TypeError(f"ylabels should have type Collection, was {type(ylabels)}")
    if isinstance(cmap, str):
        cmap = cm[cmap]
    elif not isinstance(cmap, Colormap):
        raise TypeError(f"cmap should have type str or Colormap, was {type(cmap)}")
    nrows, ncols = mat.shape
    if ncols == 1:
        fig, ax = heatmap_1d(chain(*mat), ylabels, None, cbar_label, cmap, figsize)
        if xtitle is not None:
            ax.set_xlabel(xtitle)
        if ytitle is not None:
            ax.set_ylabel(ytitle)
        ax.set_xticks((0.5,), labels=xlabels)
        ax.get_xaxis().set_visible(True)
        return (fig, ax)
    if len(xlabels) != ncols:
        raise ValueError("The length of xlabels should equal the amount of columns in mat")
    if len(ylabels) != nrows:
        raise ValueError("The length of ylabels should equal the amount of rows in mat")
    if type(figsize) is not tuple:
        raise TypeError(f"figsize should have type tuple, was {type(figsize)}")
    if not isinstance(cbar_position, str):
        raise TypeError(f"cbar_position should have type str, was {type(cbar_position)}")
    if not isinstance(cbar_orientation, str):
        raise TypeError(f"cbar_orientation should have type str, was {type(cbar_orientation)}")
    fig, ax = plt.subplots(figsize=figsize)
    xs = range(len(xlabels))
    ys = range(len(ylabels))
    # the edges of the cells, so that the cell of row i and column j is centred at (j, i), also with a single row
    im = ax.pcolormesh(np.arange(ncols + 1) - 0.5, np.arange(nrows + 1) - 0.5, mat, cmap=cmap)
    xts = np.arange(len(xlabels))
    yts = np.arange(len(ylabels))
    ax.set_xticks(xts, labels=xlabels)
    ax.set_yticks(yts, labels=ylabels)
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor")
    trans = mtrans.Affine2D().translate(-7, 0)
    for t in ax.get_xticklabels():
        t.set_transform(t.get_transform() + trans)
    fig.tight_layout()
    if cbar_label is not None:
        if not isinstance(cbar_label, str):
            raise TypeError(f"cbar_label should have type str, was {type(cbar_label)}")
        plt.colorbar(im, fraction=0.05, orientation=cbar_orientation, location=cbar_position, label=cbar_label)
    if xtitle is not None:
        if not isinstance(xtitle, str):
            raise TypeError(f"xtitle should have type str, was {type(xtitle)}")
        plt.xlabel(xtitle)
    if ytitle is not None:
        if not isinstance(ytitle, str):
            raise TypeError(f"ytitle should have type str, was {type(ytitle)}")
        plt.ylabel(ytitle)
    plt.hlines([y + 0.5 for y in ys[:-1]], xs[0] - 0.5, xs[-1] + 0.5, color="white")
    plt.vlines([x + 0.5 for x in xs[:-1]], ys[0] - 0.5, ys[-1] + 0.5, color="white")
    return (fig, ax)


def _construct_ligand_signaling_df(
    ligands_oi: Collection[GeneSymbol],
    targets_oi: Collection[GeneSymbol],
    all_ligands: Collection[GeneSymbol],
    all_targets: Collection[GeneSymbol],
    gr: pd.DataFrame,
    ltf_matrix: csr_matrix[np.floating],
    k: int,
) -> pd.DataFrame:
    target2id = dict(zip(all_targets, range(len(all_targets)), strict=True))
    dfs = []
    for ligand in ligands_oi:
        ltf_vis = pd.DataFrame(data=ltf_matrix[:, target2id[ligand]].toarray(), columns=["weight"], index=all_ligands)  # type: ignore[call-overload] # behaves as expected
        ltf_vis.index.name = "TF"
        ltf_vis = ltf_vis.reset_index()
        # assign returns a new DataFrame, so the column isn't added to a view of ltf_vis
        ltf_vis = ltf_vis[ltf_vis["weight"] > 0].assign(ligand=ligand)
        for target in targets_oi:
            gr_filtered = gr[gr["to"] == target].rename(columns={"from": "TF", "weight": "weight_grn"})
            combined_df = ltf_vis.merge(gr_filtered, on="TF")
            # ltf weight multiplied with gr weight
            combined_df["total_weight"] = combined_df["weight"] * combined_df["weight_grn"]
            combined_df = combined_df.sort_values(by="total_weight", ascending=False)
            # select top k
            combined_df = combined_df.iloc[0 : min(k, len(combined_df))]
            dfs.append(combined_df)
    if len(dfs) == 0:
        # no ligands or targets of interest (pd.concat fails on an empty list)
        return pd.DataFrame(columns=["TF", "weight", "ligand", "to", "weight_grn", "total_weight"])
    return pd.concat(dfs)


def _get_shortest_path_signaling(
    ligand_oi: GeneSymbol,
    signaling_df: pd.DataFrame,
    lr_sig_mat: csr_array[np.floating],
    gene2id: dict[GeneSymbol, int],
) -> set[int]:
    ligand_signaling = signaling_df[signaling_df["ligand"] == ligand_oi]
    tfs = {gene2id[e] for e in ligand_signaling["TF"]}
    ligand_id = gene2id[ligand_oi]
    # predecessor of every gene on its shortest path from the ligand (-9999 for the ligand itself and unreachable genes)
    _, predecessors = dijkstra(lr_sig_mat, directed=True, indices=ligand_id, return_predecessors=True)
    # set().union instead of set.union, which fails without arguments (when the ligand has no TFs)
    return set().union(
        *(
            set(
                linked_iter(
                    tf,
                    lambda x: int(predecessors[x]),
                    lambda _, x: x < 0,
                )
            )
            for tf in tfs
        )
    )


def _minmax_scaling(df: pd.DataFrame) -> pd.DataFrame:
    # (weight - min) / (max - min) + 0.75 as in NicheNetR, so the weights range from 0.75 to 1.75; if all weights are the
    # same (max == min) NicheNetR gives NaN, here they all become 0.75
    weight = df["weight"].to_numpy(dtype=np.float64)
    if weight.size == 0:
        return df.copy()
    mn = weight.min()
    rng = weight.max() - mn
    return df.assign(weight=(weight - mn) / (rng if rng > 0 else 1) + 0.75)


def get_ligand_signaling_path(
    ltf_matrix: csr_matrix[np.floating],
    ligands_oi: Collection[str],
    targets_oi: Collection[str],
    all_ligands: Collection[str],
    all_targets: Collection[str],
    lr_sig: pd.DataFrame,
    gr: pd.DataFrame,
    top_n_regulators: int = 4,
    minmax_scaling: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract possible signaling paths between a ligand and target gene of interest. The most highly weighted path(s) will be extracted.

    Parameters
    ----------
    ltf_matrix : csr_matrix
        a row-major sparse matrix of ligand-regulator probability scores, with the regulators as rows and the ligands as
        columns (as NicheNetR's default, ligands_position = "cols"); model_construction.construct_ligand_tf_matrix
        returns the ligands as rows, so its matrix has to be transposed
    ligands_oi : Collection of str
        the ligands of interest
    targets_oi : Collection of str
        the target genes of interest
    all_ligands : Collection of str
        the names of the rows of ltf_matrix (the regulators)
    all_targets : Collection of str
        the names of the columns of ltf_matrix (the ligands)
    lr_sig : pandas.DataFrame
        dataframe which contains weighted ligand-receptor and signaling interactions (from, to, weight); a link that
        occurs more than once counts as one link with the summed weight (NicheNetR chooses the path with the largest
        weight of such links, but also returns the summed weight)
    gr : pandas.DataFrame
        dataframe which contains weighted gene regulatory interactions (from, to, weight)
    top_n_regulators : int
        The number of top regulators that should be included in the ligand-target signaling network.
        Top regulators are regulators that score both high for being upstream of the target gene(s) and high for being downstream of the ligand.
        Default: 4
    minmax_scaling : bool
        Indicate whether the weights of both dataframes should be min-max scaled between 0.75 and 1.75 (as in
        NicheNetR; if all weights of a dataframe are equal, they all become 0.75).
        Default: False

    Returns
    -------
    tuple of pandas.DataFrame
        the integrated weighted ligand-signaling and gene regulatory network data frames

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(ltf_matrix) is not csr_matrix:
        raise TypeError(f"ltf_matrix should have type csr_matrix, was {type(ltf_matrix)}")
    if not isinstance(ligands_oi, Collection):
        raise TypeError(f"ligands_oi should have type Collection[str], was {type(ligands_oi)}")
    if not isinstance(targets_oi, Collection):
        raise TypeError(f"targets_oi should have type Collection[str], was {type(targets_oi)}")
    if not isinstance(all_ligands, Collection):
        raise TypeError(f"all_ligands should have type Collection[str], was {type(all_ligands)}")
    if not isinstance(all_targets, Collection):
        raise TypeError(f"all_targets should have type Collection[str], was {type(all_targets)}")
    if type(lr_sig) is not pd.DataFrame:
        raise TypeError(f"lr_sig should have type pandas.DataFrame, was {type(lr_sig)}")
    if type(gr) is not pd.DataFrame:
        raise TypeError(f"gr should have type pandas.DataFrame, was {type(gr)}")
    if not _is_int(top_n_regulators):
        raise TypeError(f"top_n_regulators should have type int, was {type(top_n_regulators)}")
    top_n_regulators = int(top_n_regulators)
    if type(minmax_scaling) is not bool:
        raise TypeError(f"minmax_scaling should have type bool, was {type(minmax_scaling)}")
    combined_df = _construct_ligand_signaling_df(
        ligands_oi, targets_oi, all_ligands, all_targets, gr, ltf_matrix, top_n_regulators
    )
    all_genes = sorted(set(chain(lr_sig["from"], lr_sig["to"], gr["from"], gr["to"])))
    gene2id = dict(zip(all_genes, range(len(all_genes)), strict=True))
    # the weights of duplicate links are summed (as in the returned tf_signaling and in construct_weighted_networks), the
    # cost of a link is 1 / weight (a sparse matrix would sum the costs of duplicate links instead)
    links = lr_sig.groupby(["from", "to"], as_index=False)["weight"].sum()
    lr_sig_mat = csr_array(
        (
            (1 / links["weight"]).to_numpy(),
            ([gene2id[e] for e in links["from"].tolist()], [gene2id[e] for e in links["to"].tolist()]),
        ),
        shape=(len(all_genes), len(all_genes)),
    )
    # get nodes on shortest path from ligand to each target
    tfs = set().union(
        *(_get_shortest_path_signaling(ligand, combined_df, lr_sig_mat, gene2id) for ligand in ligands_oi)
    )
    tfs = {all_genes[e] for e in tfs}
    # ligand-tf or tf-tf
    tf_signaling = lr_sig[
        [
            (fr in ligands_oi or fr in tfs) and to in tfs
            for fr, to in zip(lr_sig["from"].tolist(), lr_sig["to"].tolist(), strict=True)
        ]
    ]
    tf_signaling = tf_signaling.groupby(["from", "to"], as_index=False).sum()
    combined_df_tf = set(combined_df["TF"])
    # incoming edges of target nodes
    tf_regulatory = gr[
        [
            fr in combined_df_tf and to in targets_oi
            for fr, to in zip(gr["from"].tolist(), gr["to"].tolist(), strict=True)
        ]
    ]
    if minmax_scaling:
        tf_signaling = _minmax_scaling(tf_signaling)
        tf_regulatory = _minmax_scaling(tf_regulatory)
    return (tf_signaling, tf_regulatory)


def visualize_ligand_signaling_graph(
    tf_signaling: pd.DataFrame,
    tf_regulatory: pd.DataFrame,
    ligands_oi: Collection[str],
    targets_oi: Collection[str],
    sig_color: str = "red",
    gr_color: str = "blue",
    neutral_color: str = "gray",
    node_size: int = 1300,
    arrow_size: int = 10,
    label_size: int = 7,
    seed: int | None = 0,
) -> None:
    """
    Visualize extracted ligand-target signaling network.

    The width of an edge is the weight of its link. The weights of duplicate links within a dataframe are summed. A
    link that is in both dataframes is drawn twice, in each color.

    Parameters
    ----------
    tf_signaling : pandas.DataFrame
        dataframe which contains weighted ligand-receptor and signaling interactions  (from, to, weight)
    tf_regulatory : pandas.DataFrame
        dataframe which contains weighted gene regulatory interactions (from, to, weight)
    ligands_oi : Collection of str
        the ligands of interest
    targets_oi : Collection of str
        the target genes of interest
    sig_color : str
        the color for ligand-signaling edges and the ligand node
    gr_color : str
        the color for the gene regulatory edges and the target node
    neutral_color : str
        the neutral color
    node_size : int
        the size of the nodes in the visualized network
    arrow_size : int
        the size of the arrows in the visualized network
    label_size : int
        the size of the node labels in the visualized network
    seed : int or None
        the random seed

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if type(tf_signaling) is not pd.DataFrame:
        raise TypeError(f"tf_signaling should have type pandas.DataFrame, was {type(tf_signaling)}")
    if type(tf_regulatory) is not pd.DataFrame:
        raise TypeError(f"tf_regulatory should have type pandas.DataFrame, was {type(tf_regulatory)}")
    if not isinstance(ligands_oi, Collection):
        raise TypeError(f"ligands_oi should have type Collection[str], was {type(ligands_oi)}")
    if not isinstance(targets_oi, Collection):
        raise TypeError(f"targets_oi should have type Collection[str], was {type(targets_oi)}")
    if not _is_int(node_size):
        raise TypeError(f"node_size should have type int, was {type(node_size)}")
    node_size = int(node_size)
    if not _is_int(arrow_size):
        raise TypeError(f"arrow_size should have type int, was {type(arrow_size)}")
    arrow_size = int(arrow_size)
    if not _is_int(label_size):
        raise TypeError(f"label_size should have type int, was {type(label_size)}")
    label_size = int(label_size)
    if seed is not None and not _is_int(seed):
        raise TypeError(f"seed should have type int, was {type(seed)}")
    if seed is not None:
        seed = int(seed)
    # the weights of duplicate links within a dataframe are summed (as in get_ligand_signaling_path), a link in both
    # dataframes gets an edge in each color: key 0 for the first edge between two nodes, key 1 for the second
    tf_signaling = tf_signaling.groupby(["from", "to"], as_index=False)["weight"].sum()  # pyright: ignore[reportAssignmentType] # correct, with as_index=False the sum is a DataFrame
    tf_regulatory = tf_regulatory.groupby(["from", "to"], as_index=False)["weight"].sum()  # pyright: ignore[reportAssignmentType] # correct, with as_index=False the sum is a DataFrame
    graph = nx.MultiDiGraph()
    for fr, to, w, c in chain(
        zip(
            tf_signaling["from"].tolist(),
            tf_signaling["to"].tolist(),
            tf_signaling["weight"].tolist(),
            repeat(sig_color),
            strict=False,
        ),
        zip(
            tf_regulatory["from"].tolist(),
            tf_regulatory["to"].tolist(),
            tf_regulatory["weight"].tolist(),
            repeat(gr_color),
            strict=False,
        ),
    ):
        graph.add_edge(fr, to, weight=w, color=c)
    edges = list(graph.edges(keys=True, data=True))
    pos = nx.arf_layout(graph, seed=seed)
    # as documented (and as in the legend): ligands in the ligand-signaling color, targets in the gene regulatory color
    node2color = {
        node: (sig_color if node in ligands_oi else gr_color if node in targets_oi else neutral_color)
        for node in graph.nodes
    }
    nx.draw_networkx_nodes(graph, pos, node_color=[node2color[node] for node in graph.nodes], node_size=node_size)
    nx.draw_networkx_labels(
        graph, pos, labels=dict(zip(graph.nodes, graph.nodes, strict=True)), font_size=label_size, font_color="white"
    )
    nx.draw_networkx_edges(  # pyright: ignore[reportCallIssue] # behaves as expected
        graph,
        pos,
        arrowstyle="->",
        arrowsize=arrow_size,
        arrows=True,
        label=graph.nodes,  # pyright: ignore[reportArgumentType] # behaves as expected
        node_size=node_size,
        edgelist=[(fr, to, key) for fr, to, key, _ in edges],
        edge_color=[data["color"] for _, _, _, data in edges],
        width=[data["weight"] for _, _, _, data in edges],
        # the edge with key 1 is curved, so that it doesn't overlap the edge with key 0 between the same nodes
        connectionstyle=["arc3", "arc3,rad=0.2"],
    )
    plt.legend(
        handles=[
            Patch(color=sig_color, label="ligand-signaling"),
            Patch(color=gr_color, label="gene regulatory"),
        ],
        bbox_to_anchor=(1.1, 1),
    )


def assign_ligands_to_celltype(
    ann: AnnData,
    ligands: Collection[str],
    celltype_col: str = "celltype",
    condition_oi: str | None = None,
    condition_col: str | None = None,
    layer: str = "data",
    denormalize: Callable[[nichenet_matrix], nichenet_matrix] | Literal["auto"] | None = "auto",
) -> pd.DataFrame:
    """
    Assign ligands to a sender cell type, based on the strongest expressing cell type of that ligand.
    Ligands are only assigned to a cell type if that cell type is the only one to show an expression
    that is higher than the average + SD. Otherwise, it is assigned to "General".

    Parameters
    ----------
    ann : anndata.AnnData
        the AnnData object
    ligands : Collection of str
        the ligands to assign to cell types; a ligand that occurs more than once is assigned once
    celltype_col : str
        the name of the column in ann.obs which contains the cell types
    condition_oi : str or None
        the condition of interest, given together with condition_col; None uses the cells of all conditions
    condition_col : str or None
        the name of the column in ann.obs which contains the conditions, given together with condition_oi
    layer : str
        the layer in ann to use
    denormalize : Callable, "auto" or None
        the function that undoes the log of the layer before the expression is averaged, None to average the layer as
        it is. "auto" (the default) uses expm1 if layer is "data" and None otherwise, as NicheNetR does (Seurat's data
        slot is log-normalized); for another layer with natural-log data, pass numpy.expm1.

    Raises
    ------
    TypeError
        if the arguments have the wrong type or denormalize doesn't return a nichenet_matrix
    ValueError
        if only one of condition_oi and condition_col is given, or denormalize is a str other than "auto"
        if there is no column celltype_col in ann.obs, or no cell has a cell type

    Warns
    -----
    UserWarning
        if cells have no cell type (NaN in celltype_col): they're left out

    Returns
    -------
    pandas.DataFrame
        A data frame with two columns, the cell type the ligand has been assigned to (ligand_type) and the ligand name (ligand);
        the cell types are sorted, the ligands (the general ligands last) are in the order of ligands
    """
    if type(ann) is not AnnData:
        raise TypeError(f"ann should have type anndata.AnnData, was {type(ann)}")
    if not isinstance(ligands, Collection):
        raise TypeError(f"ligands should have type Collection[str], was {type(ligands)}")
    if not isinstance(celltype_col, str):
        raise TypeError(f"celltype_col should have type str, was {type(celltype_col)}")
    if condition_oi is not None and not isinstance(condition_oi, str):
        raise TypeError(f"condition_oi should have type str, was {type(condition_oi)}")
    if condition_col is not None and not isinstance(condition_col, str):
        raise TypeError(f"condition_col should have type str, was {type(condition_col)}")
    if not isinstance(layer, str):
        raise TypeError(f"layer should have type str, was {type(layer)}")
    if isinstance(denormalize, str):
        if denormalize != "auto":
            raise ValueError(f'denormalize should be a Callable, "auto" or None, was {denormalize!r}')
    elif denormalize is not None and not callable(denormalize):
        raise TypeError(f'denormalize should be a Callable, "auto" or None, was {type(denormalize)}')
    if (condition_oi is None) != (condition_col is None):
        raise ValueError(
            "condition_oi and condition_col should be given together (or both be None), "
            f"got condition_oi={condition_oi!r} and condition_col={condition_col!r}"
        )
    if isinstance(denormalize, str):
        denormalize = np.expm1 if layer == "data" else None  # type: ignore[assignment] # correct, np.expm1 takes and returns any nichenet_matrix (numpy types it as a ufunc)
    # each ligand once, in the order of ligands: a ligand that occurs twice would be assigned to its cell type twice,
    # which makes it a general ligand
    ligands = list(dict.fromkeys(ligands))
    if condition_col is None:
        ann_sub = subset_ann(ann, genes=ligands, layers=[layer])
    else:
        ann_sub = subset_ann(ann, genes=ligands, val_col=condition_col, val=condition_oi, layers=[layer])
    if celltype_col not in ann_sub.obs.columns:
        raise ValueError(f"There is no column '{celltype_col}' in the AnnData object")
    # cells without a cell type (NaN) belong to no cell type: they're left out, with a warning
    missing = ann_sub.obs[celltype_col].isna().to_numpy()
    if missing.all():
        raise ValueError(f"no cell has a cell type in the column '{celltype_col}'")
    if missing.any():
        warnings.warn(
            f"{int(missing.sum())} cells without a value in the column '{celltype_col}' are left out", stacklevel=2
        )
    celltypes = sorted(set(ann_sub.obs[celltype_col][~missing]))
    avg_expression_rows = []
    for celltype in celltypes:
        ann_celltype = subset_ann(ann_sub, val_col=celltype_col, val=celltype, layers=[layer])
        mat = ann_celltype.layers[layer]
        if denormalize is not None:
            mat = denormalize(mat)
            validate_matrix_type(
                mat, f"denormalize should return a nichenet_matrix, returned {type(mat)}", "the result of denormalize"
            )
        # np.asarray(...).ravel() works for dense layers, sparse matrices (mean returns a numpy.matrix) and sparse arrays
        avg_expression_rows.append(np.asarray(mat.mean(axis=0)).ravel())
    # cell types x ligands
    avg_expression_ligands = np.array(avg_expression_rows)
    assig = np.mean(avg_expression_ligands, axis=0)
    # sample standard deviation (ddof=1), as sd() in NicheNetR; with a single cell type it's undefined (NA in NicheNetR),
    # so no ligand is assigned to a cell type (all are "General")
    if avg_expression_ligands.shape[0] > 1:
        assig += np.std(avg_expression_ligands, mean=assig, axis=0, ddof=1)
    else:
        assig[:] = np.inf
    # lists instead of sets, so the rows are in a reproducible order (the order of a set changes between Python
    # processes): the ligands in the order of ligands (subset_ann keeps the order of genes)
    sender_ligand_assignment = {
        celltype: [ann_sub.var_names[j] for j, e in enumerate(avg_expression_ligands[i, :].tolist()) if e > assig[j]]
        for i, celltype in enumerate(celltypes)
    }
    count: dict[str, int] = {}
    for e in chain(*sender_ligand_assignment.values()):
        if e in count:
            count[e] += 1
        else:
            count[e] = 1
    unique_ligands = {k for k, v in count.items() if v == 1}
    general_ligands = [e for e in dict.fromkeys(ligands) if e not in unique_ligands]
    # a ligand assigned to more than one cell type is a general ligand
    for celltype, assigned in sender_ligand_assignment.items():
        sender_ligand_assignment[celltype] = [e for e in assigned if e in unique_ligands]
    return pd.DataFrame(
        {
            "ligand_type": chain(
                chain(*(repeat(k, len(sender_ligand_assignment[k])) for k in sender_ligand_assignment.keys())),
                repeat("General", len(general_ligands)),
            ),
            "ligand": chain(chain(*sender_ligand_assignment.values()), general_ligands),
        }
    )


def _plot_ties(
    ties: dict[Any, list[int]],
    x_col: float,
    max_ligands: int,
    r_tie: float,
    top_offset: float,
    ax: Axes,
    ymax: float,
    tie_color: ColorType,
) -> None:
    for group in ties.values():
        if len(group) > 1 and all(e < max_ligands for e in group):
            start = min(group) + 1
            end = max(group) + 1
            ax.add_collection(
                PatchCollection(
                    (
                        Rectangle(
                            xy=(x_col - r_tie, (start + top_offset) / ymax),
                            width=2 * r_tie,
                            height=(end - start) / ymax,
                        ),
                        Wedge((x_col, (start + top_offset) / ymax), r_tie, theta1=180, theta2=360),
                        Wedge((x_col, (end + top_offset) / ymax), r_tie, theta1=0, theta2=180),
                    ),
                    fc=tie_color,
                )
            )


def create_barcode_plot(
    ligand_activities_agnostic: Iterable,
    ligand_activities_focused: Iterable,
    x_col_barcode: float = 0.1,
    x_col_rank: float = 0.4,
    x_col_agnostic: float = 0.6,
    x_col_focused: float = 0.9,
    r: float = 0.005,
    max_ligands: int = 20,
    figsize: tuple[float, float] = (10, 10),
    target_evaluation_metric: target_eval_metric_t = "aupr_corrected",
) -> tuple[Figure, Axes]:
    """
    Creates a slope graph combined with a barcode plot. This visualization is suitable for comparison between
    the sender-focused ranking and the sender-agnostic ranking.

    Parameters
    ----------
    ligand_activities_agnostic : Iterable
        the ligand activity metrics for the sender-agnostic approach
    ligand_activities_focused : Iterable
        the ligand activity metrics for the sender-focused approach, only for ligands of
        `ligand_activities_agnostic`
    x_col_barcode : float
        the relative x-coordinate of the barcode
    x_col_rank : float
        the relative x-coordinate of the rank labels
    x_col_agnostic : float
        the relative x-coordinate of the sender-agnostic ranking
    x_col_focused : float
        the relative x-coordinate of the sender-focused ranking
    r : float
        the radius of the dots in the slope graph
    max_ligands : int
        the maximum amount of ligands
    figsize : tuple of floats
        the size of the figure
    target_evaluation_metric : string
        the target prediction evaluation metric to compute (ligands are ranked based on this metric)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if `ligand_activities_focused` contains ligands that aren't in `ligand_activities_agnostic`

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    if isinstance(ligand_activities_agnostic, dict):
        ligand_activities_agnostic = ligand_activities_agnostic.items()
    elif not isinstance(ligand_activities_agnostic, Iterable):
        raise TypeError(
            f"ligand_activities_agnostic should be a dictionary or an iterable of (key, value) tuples, was {type(ligand_activities_agnostic)}"
        )
    if isinstance(ligand_activities_focused, dict):
        ligand_activities_focused = ligand_activities_focused.items()
    elif not isinstance(ligand_activities_focused, Iterable):
        raise TypeError(
            f"ligand_activities_focused should be a dictionary or an iterable of (key, value) tuples, was {type(ligand_activities_focused)}"
        )
    if not _is_float(x_col_barcode):
        raise TypeError(f"x_col_barcode should have type float, was {type(x_col_barcode)}")
    if not _is_float(x_col_rank):
        raise TypeError(f"x_col_rank should have type float, was {type(x_col_rank)}")
    if not _is_float(x_col_agnostic):
        raise TypeError(f"x_col_agnostic should have type float, was {type(x_col_agnostic)}")
    if not _is_float(x_col_focused):
        raise TypeError(f"x_col_focused should have type float, was {type(x_col_focused)}")
    if not _is_float(r):
        raise TypeError(f"r should have type float, was {type(r)}")
    if not _is_int(max_ligands):
        raise TypeError(f"max_ligands should have type int, was {type(max_ligands)}")
    max_ligands = int(max_ligands)
    columns = ("rank", "ligand")
    scores1 = sorted(
        ((e[0], e[1][target_evaluation_metric]) for e in ligand_activities_agnostic),
        key=lambda x: (_descending_nan_last(x[1]), x[0]),
    )
    ranking1 = pd.DataFrame(zip(range(1, len(scores1) + 1), (e[0] for e in scores1), strict=True), columns=columns)
    scores2 = sorted(
        ((e[0], e[1][target_evaluation_metric]) for e in ligand_activities_focused),
        key=lambda x: (_descending_nan_last(x[1]), x[0]),
    )
    agnostic_ligands = {ligand for ligand, _ in scores1}
    only_focused = sorted(ligand for ligand, _ in scores2 if ligand not in agnostic_ligands)
    if len(only_focused) > 0:
        raise ValueError(
            f"ligand_activities_focused contains ligands that aren't in ligand_activities_agnostic: {only_focused}"
        )
    ranking2 = pd.DataFrame(zip(range(1, len(scores2) + 1), (e[0] for e in scores2), strict=True), columns=columns)
    ranking = ranking1.merge(ranking2, on="ligand", how="outer", suffixes=("_agnostic", "_focused"))
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    top_offset = max_ligands / 6
    bot_offset = 0.5
    ymax = max_ligands + top_offset + bot_offset
    ax.set_ylim(ymin=0, ymax=1)
    ax.invert_yaxis()
    ax.add_artist(Text(x_col_rank, top_offset / ymax, "Rank", horizontalalignment="center", size=12))
    ax.add_artist(Text(x_col_agnostic, top_offset / ymax, "Agnostic", horizontalalignment="center", size=12))
    ax.add_artist(Text(x_col_focused, top_offset / ymax, "Focused", horizontalalignment="center", size=12))
    # add marks and lines
    for ligand, rank_agnostic, rank_focused in zip(
        ranking["ligand"].tolist(), ranking["rank_agnostic"].tolist(), ranking["rank_focused"].tolist(), strict=True
    ):
        xy1 = (x_col_agnostic, (rank_agnostic + top_offset) / ymax)
        xy2 = (x_col_focused, (rank_focused + top_offset) / ymax)
        if isnan(rank_focused):
            color = "red"
        else:
            color = "black"
            if rank_focused <= max_ligands:
                ax.add_line(Line2D((xy1[0], xy2[0]), (xy1[1], xy2[1]), color=color))
                ax.add_patch(Circle(xy2, r, fc=color))
                ax.add_artist(Text(xy2[0] + 0.01, xy2[1], ligand, color=color, verticalalignment="center"))
        if rank_agnostic <= max_ligands:
            ax.add_artist(
                Text(
                    x_col_rank,
                    (rank_agnostic + top_offset) / ymax,
                    rank_agnostic,
                    horizontalalignment="center",
                    verticalalignment="center",
                )
            )
            ax.add_patch(Circle(xy1, r, fc=color))
            ax.add_artist(
                Text(
                    xy1[0] - 0.01, xy1[1], ligand, horizontalalignment="right", verticalalignment="center", color=color
                )
            )
    # add ties
    tie_color = colorConverter.to_rgba("0.3", alpha=0.5)
    r_tie = r * 1.6
    _plot_ties(
        get_ties(scores1, key=lambda x: x[1]),
        x_col=x_col_agnostic,
        max_ligands=max_ligands,
        r_tie=r_tie,
        top_offset=top_offset,
        ax=ax,
        ymax=ymax,
        tie_color=tie_color,
    )
    _plot_ties(
        get_ties(scores2, key=lambda x: x[1]),
        x_col=x_col_focused,
        max_ligands=max_ligands,
        r_tie=r_tie,
        top_offset=top_offset,
        ax=ax,
        ymax=ymax,
        tie_color=tie_color,
    )
    # add legend
    legend_width = 0.28
    legend_height = 0.07
    legend_center = ((x_col_rank + x_col_focused) / 2, top_offset / ymax * 0.35)
    legend_xy = (legend_center[0] - legend_width / 2, legend_center[1] - legend_height / 2)
    legend_r = legend_height * 0.12
    ax.add_patch(Circle((legend_xy[0] + legend_r, legend_center[1]), radius=legend_r, fc="red"))
    ax.add_artist(
        Text(
            legend_xy[0] + legend_r * 2.5,
            legend_center[1],
            "Only agnostic",
            horizontalalignment="left",
            verticalalignment="center",
        )
    )
    ax.add_patch(
        Rectangle(
            (legend_center[0] + 0.06 * legend_width, legend_center[1] - legend_r),
            width=legend_r * 2,
            height=legend_r * 2,
            fc=tie_color,
        )
    )
    ax.add_artist(
        Text(
            legend_center[0] + 0.06 * legend_width + legend_r * 2.5,
            legend_center[1],
            "Tied",
            horizontalalignment="left",
            verticalalignment="center",
        )
    )
    # add barcode plot
    top_offset = ranking.shape[0] / 6
    ymax = ranking.shape[0] + top_offset + bot_offset
    # in the order of the agnostic ranking, whether each ligand is missing from the focused ranking (red) or not
    # (black); consecutive ligands of the same kind form one segment (run) of the barcode
    only_agnostic = ranking.sort_values(by="rank_agnostic")["rank_focused"].isna().tolist()
    runs = [(group, len(list(run))) for group, run in groupby(only_agnostic)]
    pos = 0
    for group, run_length in runs:
        segment_height = run_length / ymax
        ax.add_patch(
            Rectangle(
                (x_col_barcode, top_offset / ymax + pos),
                width=x_col_rank - x_col_barcode - 0.1,
                height=segment_height,
                color="red" if group else "black",
            )
        )
        pos += segment_height
    return (fig, ax)


def gradient_image(
    ax: Axes,
    extent: tuple[float, float, float, float],
    direction: float = 0.3,
    cmap_range: tuple[float, float] = (0, 1),
    **kwargs: Any,
) -> AxesImage:
    """
    Draw a gradient image based on a colormap.

    Parameters
    ----------
    ax : Axes
        The axes to draw on.
    extent
        The extent of the image as (xmin, xmax, ymin, ymax).
        By default, this is in Axes coordinates but may be
        changed using the *transform* keyword argument.
    direction : float
        The direction of the gradient. This is a number in
        range 0 (=vertical) to 1 (=horizontal).
    cmap_range : float, float
        The fraction (cmin, cmax) of the colormap that should be
        used for the gradient, where the complete colormap is (0, 1).
    **kwargs
        Other parameters are passed on to `.Axes.imshow()`.
        In particular useful is *cmap*.

    Notes
    -----
    source: https://matplotlib.org/3.5.1/gallery/lines_bars_and_markers/gradient_bar.html
    """
    phi = direction * np.pi / 2
    v = np.array([np.cos(phi), np.sin(phi)])
    X = np.array([[v @ [1, 0], v @ [1, 1]], [v @ [0, 0], v @ [0, 1]]])
    a, b = cmap_range
    X = a + (b - a) / X.max() * X
    im = ax.imshow(X, extent=extent, interpolation="bicubic", vmin=0, vmax=1, **kwargs)
    return im


_mushroom_plot_translate_keywords = {
    "lfc": "LFC",
    "p": "pval",
    "val": "",
    "prod": "product",
    "avg": "mean",
    "adj": "adjusted",
    "exprs": "expression",
}


def _mushroomplot_label(prefix: str, suffix: str | None = None) -> str:
    return f"{
        ' '.join(
            _mushroom_plot_translate_keywords[keyword] if keyword in _mushroom_plot_translate_keywords else keyword
            for keyword in prefix.split('_')
        )
    }{'' if suffix is None else f' {suffix}'}"


def _mushroomplot_colorbar(
    ax: Axes,
    extent: tuple[float, float, float, float],
    figsize_scale: float,
    cmap: Colormap,
    label: str,
    text_offset: float = 0.28,
) -> None:
    ax.add_artist(
        Text(
            (extent[0] + extent[1]) / 2,
            extent[2] - text_offset,
            label,
            horizontalalignment="center",
            verticalalignment="center",
            size=figsize_scale * 3,
            clip_on=False,
        )
    )
    gradient_image(ax, extent=extent, direction=1, cmap=cmap, clip_on=False)
    ax.add_artist(
        Text(
            extent[0],
            extent[3] + text_offset,
            0,
            horizontalalignment="center",
            verticalalignment="center",
            size=figsize_scale * 3,
            clip_on=False,
        )
    )
    ax.add_artist(
        Text(
            extent[1],
            extent[3] + text_offset,
            1,
            horizontalalignment="center",
            verticalalignment="center",
            size=figsize_scale * 3,
            clip_on=False,
        )
    )


def create_mushroom_plot(
    df: pd.DataFrame,
    figsize_scale: float = 4,
    top_n: int = 30,
    use_absolute_rank: bool = False,
    size_prefix: str = "scaled_avg_exprs",
    color_prefix: str = "scaled_pval_adapted",
    max_rows: int = 20,
) -> tuple[Figure, Axes]:
    """
    Creates a plot in which each glyph consists of two semicircles corresponding to ligand- and receptor- information.

    Parameters
    ----------
    df : pandas.DataFrame
        a prioritization table of one receiver (e.g. ``table[table["receiver"] == receiver]``) with the columns
        sender, ligand, receptor, prioritization_rank and the size and color columns: one row per sender and
        ligand-receptor pair, as each of them is drawn as one glyph
    figsize_scale : float
        the size of figure
    top_n : int
        the amount of ligand-receptor pairs to use
    use_absolute_rank : bool
        whether to use the absolute or relative prioritization rank to filter the top_n ligand-receptor pairs
    size_prefix : str
        the prefix of the size column (the suffices are ligand and receptor)
    color_prefix : str
        the prefix of the color column (the suffices are ligand and receptor)
    max_rows : int
        the maximum amount of rows to show

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if df has more than one row for a sender and ligand-receptor pair (e.g. the rows of several receivers)

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    if type(df) is not pd.DataFrame:
        raise TypeError(f"df should have type pandas.DataFrame, was {type(df)}")
    if not _is_float(figsize_scale):
        raise TypeError(f"figsize_scale should have type float, was {type(figsize_scale)}")
    if not _is_int(top_n):
        raise TypeError(f"top_n should have type int, was {type(top_n)}")
    top_n = int(top_n)
    if type(use_absolute_rank) is not bool:
        raise TypeError(f"use_absolute_rank should have type bool, was {type(use_absolute_rank)}")
    if not isinstance(size_prefix, str):
        raise TypeError(f"size_prefix should have type str, was {type(size_prefix)}")
    if not isinstance(color_prefix, str):
        raise TypeError(f"color_prefix should have type str, was {type(color_prefix)}")
    if not _is_int(max_rows):
        raise TypeError(f"max_rows should have type int, was {type(max_rows)}")
    max_rows = int(max_rows)
    # a sender and ligand-receptor pair is one glyph, so rows that share them would be drawn on top of each other
    if "receiver" in df.columns and df["receiver"].nunique() > 1:
        receivers = df["receiver"].dropna().unique().tolist()
        raise ValueError(
            f"df has {len(receivers)} receivers ({', '.join(map(str, receivers))}), the plot can show one: select the "
            f"rows of one receiver, e.g. df[df['receiver'] == {receivers[0]!r}]"
        )
    repeated = df[df.duplicated(subset=["sender", "ligand", "receptor"], keep=False)]
    if repeated.shape[0] > 0:
        pairs = repeated[["sender", "ligand", "receptor"]].drop_duplicates()
        raise ValueError(
            "df should have one row per sender and ligand-receptor pair, these have more: "
            + ", ".join(f"{s} ({lig} - {rec})" for s, lig, rec in pairs.itertuples(index=False))
        )
    # work on a copy, so the caller's dataframe isn't sorted and doesn't get a "show" column; sorted by rank in both
    # cases, so the rows of the plot are the top-ranked interactions (a stable sort keeps the order of ties)
    df = df.sort_values(by="prioritization_rank", kind="stable")
    if use_absolute_rank:
        df = df.assign(show=df["prioritization_rank"] <= top_n)
    else:
        # the first top_n rows (all rows if there are fewer than top_n)
        df = df.assign(show=np.arange(df.shape[0]) < top_n)
    interactions = df.drop_duplicates(subset=["ligand", "receptor"])
    if max_rows > interactions.shape[0]:
        max_rows = interactions.shape[0]
    interactions = interactions.iloc[:max_rows]
    interactions = [
        f"{ligand} - {receptor}"
        for ligand, receptor in zip(interactions["ligand"].tolist(), interactions["receptor"].tolist(), strict=True)
    ]
    interaction2index = dict(zip(interactions, range(1, len(interactions) + 1), strict=True))
    senders = sorted(df["sender"].unique().tolist())
    sender2index = dict(zip(senders, range(len(senders)), strict=True))
    xmin = 0
    ymin = 0
    xmax = len(senders) + 1
    ymax = len(interactions) + 1
    fig, ax = plt.subplots(figsize=(figsize_scale, figsize_scale * ymax / xmax))
    ax.set_xlim(xmin=xmin, xmax=xmax)
    ax.set_ylim(ymin=ymin, ymax=ymax)
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("sender celltypes")
    ax.set_ylabel("ligand-receptor interaction")
    xs = np.array(range(1, xmax + 1))
    ys = np.array(range(1, ymax + 1))
    ax.set_xticks(ticks=xs[:-1], labels=senders)
    ax.set_yticks(ticks=ys[:-1], labels=interactions)
    leftout_color = "0.9"
    ax.hlines(ys - 0.5, xmin=xmin, xmax=xmax, colors=leftout_color)
    ax.vlines(xs - 0.5, ymin=ymin, ymax=ymax, colors=leftout_color)
    ligand_cm = cm["Blues"]
    receptor_cm = cm["Reds"]
    max_wedge_size = 0.49
    for ligand, receptor, sender, size_ligand, size_receptor, color_ligand, color_receptor, rank, show in zip(
        df["ligand"].tolist(),
        df["receptor"].tolist(),
        df["sender"].tolist(),
        df[f"{size_prefix}_ligand"].tolist(),
        df[f"{size_prefix}_receptor"].tolist(),
        df[f"{color_prefix}_ligand"].tolist(),
        df[f"{color_prefix}_receptor"].tolist(),
        df["prioritization_rank"].tolist(),
        df["show"].tolist(),
        strict=True,
    ):
        try:
            x = sender2index[sender] + 1
            y = interaction2index[f"{ligand} - {receptor}"]
        except KeyError:
            continue
        wedge_size_ligand = max_wedge_size * sqrt(size_ligand)
        wedge_size_receptor = max_wedge_size * sqrt(size_receptor)
        wedge_color_ligand = ligand_cm(color_ligand)
        wedge_color_receptor = receptor_cm(color_receptor)
        if show:
            ax.add_patch(Wedge((x, y), wedge_size_ligand, theta1=90, theta2=270, fc=wedge_color_ligand))
            ax.add_patch(Wedge((x, y), wedge_size_receptor, theta1=270, theta2=90, fc=wedge_color_receptor))
            txt = Text(
                x,
                y,
                int(rank),
                horizontalalignment="center",
                verticalalignment="center",
                size=figsize_scale * 3,
                color="white",
            )
            txt.set_path_effects([withStroke(linewidth=1.5, foreground="black")])
            ax.add_artist(txt)
        else:
            ax.add_patch(Wedge((x, y), wedge_size_ligand, theta1=90, theta2=270, fc=leftout_color))
            ax.add_patch(Wedge((x, y), wedge_size_receptor, theta1=270, theta2=90, fc=leftout_color))
    # legend
    legend_margin = 1.5
    size_legend_width = 8 * max_wedge_size
    size_legend_height = 4
    size_legend_center = (xmax + legend_margin + size_legend_width / 2, 1.5)
    x_pos = size_legend_center[0] - size_legend_width / 3
    y_pos = size_legend_center[1]
    ax.add_artist(
        Text(
            x_pos + legend_margin,
            y_pos - 0.7,
            _mushroomplot_label(size_prefix),
            horizontalalignment="center",
            verticalalignment="center",
            size=figsize_scale * 3,
            clip_on=False,
        )
    )
    for size in [0.25, 0.5, 0.75, 1.0]:
        ax.add_patch(
            Wedge((x_pos, y_pos), max_wedge_size * sqrt(size), theta1=90, theta2=270, fc="black", clip_on=False)
        )
        ax.add_artist(
            Text(
                x_pos,
                y_pos + 1,
                size,
                horizontalalignment="center",
                verticalalignment="center",
                size=figsize_scale * 3,
                clip_on=False,
            )
        )
        x_pos += 2 * max_wedge_size
    color_legend_width = size_legend_width
    color_legend_height = 1
    ligand_color_legend_center = (
        size_legend_center[0],
        size_legend_center[1] + (size_legend_height + color_legend_height) / 2,
    )
    _mushroomplot_colorbar(
        ax,
        extent=(
            ligand_color_legend_center[0] - color_legend_width / 2,
            ligand_color_legend_center[0] + color_legend_width / 2,
            ligand_color_legend_center[1] - color_legend_height / 2,
            ligand_color_legend_center[1] + color_legend_height / 2,
        ),
        figsize_scale=figsize_scale,
        cmap=ligand_cm,
        label=_mushroomplot_label(color_prefix, "ligand"),
    )
    receptor_color_legend_center = (
        ligand_color_legend_center[0],
        ligand_color_legend_center[1] + (size_legend_height + color_legend_height) / 2,
    )
    _mushroomplot_colorbar(
        ax,
        extent=(
            receptor_color_legend_center[0] - color_legend_width / 2,
            receptor_color_legend_center[0] + color_legend_width / 2,
            receptor_color_legend_center[1] - color_legend_height / 2,
            receptor_color_legend_center[1] + color_legend_height / 2,
        ),
        figsize_scale=figsize_scale,
        cmap=receptor_cm,
        label=_mushroomplot_label(color_prefix, "receptor"),
    )
    return (fig, ax)


def marker_plot(
    x: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    y: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    a: Sequence[float] | np.ndarray[Any, np.dtype[np.floating]],
    labels: Iterable[str],
    xlabel: str,
    ylabel: str,
    alabel: str,
    c: Sequence[str] | np.ndarray[Any, np.dtype[np.floating]] | None = None,
    clabel: str | None = None,
    val2color: dict[Any, float] | Callable[[Any], ColorType] | None = None,
    figsize: tuple[int, int] = (5, 5),
    max_marker_size: float = 3e-2,
    num_ticks_x: int = 10,
    num_ticks_y: int = 10,
    min_arrow_len: float = 15,
) -> tuple[Figure, Axes]:
    """
    Creates a plot consisting of variable-size markers.

    Parameters
    ----------
    x : Sequence or numpy.ndarray
        the x-values
    y : Sequence or numpy.ndarray
        the y-values
    a : Sequence or numpy.ndarray
        the values which are visualized as the size of the markers (the area of a marker is proportional to its value,
        the largest absolute value gets the maximal marker size)
    labels : Iterable of str
        the marker labels
    xlabel : str
        the label of the x-axis
    ylabel : str
        the label of the y-axis
    alabel : str
        the label of the size legend
    c : Sequence or numpy.ndarray or None
        the optional values which are visualized as colors
    clabel : str or None
        the label of the color legend
    val2color : dict or Callable
        mapping of values in c to colors
    figsize : tuple of int
        the size of the figure
    max_marker_size : float
        the maximal size of a marker (the marker size associated with the largest absolute value in a)
    num_ticks_x : int
        the number of ticks on the x-axis
    num_ticks_y : int
        the number of ticks on the y-axis
    min_arrow_len : float
        If the text is closer than this to the target point, don't add an arrow (in display units)

    Raises
    ------
    TypeError
        if the arguments have the wrong type

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    if not isinstance(x, Sequence) and type(x) is not np.ndarray:
        raise TypeError(f"x should have type Sequence or numpy.ndarray, was {type(x)}")
    if not isinstance(y, Sequence) and type(y) is not np.ndarray:
        raise TypeError(f"y should have type Sequence or numpy.ndarray, was {type(y)}")
    if not isinstance(a, Sequence) and type(a) is not np.ndarray:
        raise TypeError(f"a should have type Sequence or numpy.ndarray, was {type(a)}")
    _check_iterable(labels, "labels", "labels")
    # iterated twice when c is None (for the colors and for the markers)
    labels = _reiterable(labels)
    if not isinstance(xlabel, str):
        raise TypeError(f"xlabel should have type str, was {type(xlabel)}")
    if not isinstance(ylabel, str):
        raise TypeError(f"ylabel should have type str, was {type(ylabel)}")
    if not isinstance(alabel, str):
        raise TypeError(f"alabel should have type str, was {type(alabel)}")
    if clabel is not None and not isinstance(clabel, str):
        raise TypeError(f"clabel should have type str, was {type(clabel)}")
    if not _is_float(max_marker_size):
        raise TypeError(f"max_marker_size should have type float, was {type(max_marker_size)}")
    max_marker_size = float(max_marker_size)
    if not _is_int(num_ticks_x):
        raise TypeError(f"num_ticks_x should have type int, was {type(num_ticks_x)}")
    num_ticks_x = int(num_ticks_x)
    if not _is_int(num_ticks_y):
        raise TypeError(f"num_ticks_y should have type int, was {type(num_ticks_y)}")
    num_ticks_y = int(num_ticks_y)
    if c is None:
        c = labels  # pyright: ignore[reportAssignmentType] # correct, the argument is replaced by its converted value (pyright keeps the declared type of a parameter)
    elif not isinstance(c, Sequence) and type(c) is not np.ndarray:
        raise TypeError(f"c should have type Sequence or numpy.ndarray, was {type(c)}")
    # unique values in order of appearance (a set has no fixed order for strings, so the default colors and the color
    # legend would change between Python sessions)
    _c = list(dict.fromkeys(c))  # pyright: ignore[reportArgumentType] # c isn't None here (labels if it was None)
    if val2color is None:
        val2color = dict(zip(_c, (i / len(_c) for i in range(len(_c))), strict=True))
    if isinstance(val2color, dict):
        val2color_dict = val2color
        val2color = lambda x: marker_cm(val2color_dict[x])
    elif not callable(val2color):
        raise TypeError(f"val2color should have type dict or Callable, was {type(val2color)}")
    text_size = max_marker_size * 275
    xmin = np.floor(np.min(x) * num_ticks_x - 1) / num_ticks_x
    ymin = np.floor(np.min(y) * num_ticks_y - 1) / num_ticks_y
    xmax = np.ceil(np.max(x) * num_ticks_x + 1) / num_ticks_x
    ymax = np.ceil(np.max(y) * num_ticks_y + 1) / num_ticks_y
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(xmin=xmin, xmax=xmax)
    ax.set_ylim(ymin=ymin, ymax=ymax)
    xs = np.array(range(0, num_ticks_x + 1)) * (xmax - xmin) / num_ticks_x + xmin
    ys = np.array(range(0, num_ticks_y + 1)) * (ymax - ymin) / num_ticks_y + ymin
    ax.set_xticks(ticks=xs[:-1])
    ax.set_yticks(ticks=ys[:-1])
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    marker_cm: Colormap = cm["gist_rainbow"]
    # Ellipse is used in stead of circle because the markers are 'stretched' in case xmax - xmin != ymax - ymin
    max_marker_width = max_marker_size * (xmax - xmin)
    max_marker_height = max_marker_size * (ymax - ymin)
    # marker sizes are relative to the largest absolute value in a (if all values are 0, all markers have size 0)
    amax = float(np.max(np.abs(a)))
    a_scale = amax if amax > 0 else 1.0
    texts = []
    for xp, yp, ap, cp, label in zip(x, y, a, c, labels, strict=True):  # pyright: ignore[reportArgumentType] # c isn't None here (labels if it was None)
        # linear with radius
        size_mult = ap / a_scale
        # linear with area
        size_mult = np.sign(size_mult) * np.sqrt(np.abs(size_mult))
        marker_width = max_marker_width * size_mult
        marker_height = max_marker_height * size_mult
        color = val2color(cp)
        ax.add_patch(Ellipse((xp, yp), marker_width, marker_height, fc=color))
        text = Text(
            xp,
            yp,
            label,
            horizontalalignment="center",
            verticalalignment="center",
            size=max_marker_size * 275,
            color=color,
        )
        texts.append(text)
        ax.add_artist(text)
    # legend
    legend_margin = (xmax - xmin) / 10
    size_legend_width = 13 * max_marker_width
    size_legend_height = 5 * max_marker_width
    size_legend_center = (
        xmax + legend_margin + size_legend_width / 2,
        (ymax - ymin) / 2 + ymin + (0 if clabel is None else (ymax - ymin) / 4),
    )
    x_pos_s = size_legend_center[0] - size_legend_width / 2
    y_pos_s = size_legend_center[1]
    x_pos = x_pos_s
    y_pos = y_pos_s
    for size in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax.add_patch(
            Ellipse(
                (x_pos, y_pos),
                max_marker_width * np.sqrt(size),
                max_marker_height * np.sqrt(size),
                fc="black",
                clip_on=False,
            )
        )
        ax.add_artist(
            Text(
                x_pos,
                y_pos + (ymax - ymin) / 20,
                # a marker with this relative area represents the value size * amax (sizes are relative to amax)
                f"{amax * size:3.2f}",
                horizontalalignment="center",
                verticalalignment="center",
                size=text_size,
                clip_on=False,
            )
        )
        x_pos += 3 * max_marker_width
    ax.add_artist(
        Text(
            x_pos_s,
            y_pos_s + (ymax - ymin) / 10,
            alabel,
            horizontalalignment="left",
            verticalalignment="center",
            size=text_size * 1.4,
            clip_on=False,
        )
    )
    if clabel is not None:
        x_diff = max_marker_width * 4
        y_diff = max_marker_height * 4
        # at least one row (with a large max_marker_size no row fits, which led to a division by zero below)
        n_color_legend_rows = max(1, int((ymax - ymin) / (2 * y_diff)))
        n_color_legend_cols = int(np.ceil(len(_c) / n_color_legend_rows))
        color_legend_width = n_color_legend_cols * x_diff
        color_legend_center = (
            xmax + legend_margin + color_legend_width / 2,
            size_legend_center[1] - size_legend_height,
        )
        x_pos_s = color_legend_center[0] - color_legend_width / 2
        y_pos_s = color_legend_center[1]
        x_pos = x_pos_s
        y_pos = y_pos_s
        i = 0
        for _ in range(n_color_legend_rows):
            for _ in range(n_color_legend_cols):
                if i >= len(_c):
                    break
                cp = _c[i]
                color = val2color(cp)
                ax.add_patch(Ellipse((x_pos, y_pos), max_marker_width, max_marker_height, fc=color, clip_on=False))
                ax.add_artist(
                    Text(
                        x_pos,
                        y_pos + (ymax - ymin) / 20,
                        # numpy floats (the elements of a numpy array c) as well
                        f"{cp:3.2f}" if isinstance(cp, (float, np.floating)) else cp,
                        horizontalalignment="center",
                        verticalalignment="center",
                        size=text_size,
                        clip_on=False,
                    )
                )
                i += 1
                x_pos += x_diff
            x_pos = x_pos_s
            y_pos -= y_diff
        ax.add_artist(
            Text(
                x_pos_s,
                y_pos_s + (ymax - ymin) / 10,
                clabel,
                horizontalalignment="left",
                verticalalignment="center",
                size=text_size * 1.4,
                clip_on=False,
            )
        )
    # optimize label placement
    # the devs of adjustText left some annoying print statements in their code
    with open(os.devnull, "w") as devnull:
        with redirect_stdout(devnull):
            _ = adjust_text(
                texts,
                ax=ax,
                force_static=(1, 2),
                force_text=(0.2, 0.4),
                arrowprops={"arrowstyle": "->", "color": "gray", "alpha": 0.5, "linewidth": 1},
                min_arrow_len=min_arrow_len,
            )
    return (fig, ax)


# copied and modified from https://matplotlib.org/stable/gallery/specialty_plots/radar_chart.html
def _radar_factory(num_vars: int) -> np.ndarray[Any, np.dtype[np.floating]]:
    """
    Create a radar chart with `num_vars` Axes and a polygon frame.

    This function creates a RadarAxes projection and registers it.

    Parameters
    ----------
    num_vars : int
        Number of variables for radar chart.

    """
    # calculate evenly-spaced axis angles
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarTransform(PolarAxes.PolarTransform):
        def transform_path_non_affine(self, path: Path) -> Path:
            # Paths with non-unit interpolation steps correspond to gridlines,
            # in which case we force interpolation (to defeat PolarTransform's
            # autoconversion to circular arcs).
            if path._interpolation_steps > 1:  # type: ignore[attr-defined] # a private attribute of Path, not in the stubs
                path = path.interpolated(num_vars)
            return Path(self.transform(path.vertices), path.codes)

    class RadarAxes(PolarAxes):
        name = "radar"
        PolarTransform = RadarTransform

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # rotate plot such that the first axis is at the top
            self.set_theta_zero_location("N")

        def fill(self, *args: Any, closed: bool = True, **kwargs: Any) -> list[Polygon]:
            """Override fill so that line is closed by default"""
            return super().fill(*args, closed=closed, **kwargs)

        def plot(
            self, *args: Any, scalex: bool = True, scaley: bool = True, data: Any = None, **kwargs: Any
        ) -> list[Line2D]:
            """Override plot so that line is closed by default"""
            # same signature and return value as Axes.plot
            lines = super().plot(*args, scalex=scalex, scaley=scaley, data=data, **kwargs)
            for line in lines:
                self._close_line(line)
            return lines

        def _close_line(self, line: Line2D) -> None:
            x, y = (np.asarray(e) for e in line.get_data())
            # FIXME: markers at x[0], y[0] get doubled-up
            if x[0] != x[-1]:
                x = np.append(x, x[0])
                y = np.append(y, y[0])
                line.set_data(x, y)

        def set_varlabels(self, labels: Sequence[str]) -> None:
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self) -> Patch:
            # The Axes patch must be centered at (0.5, 0.5) and of radius 0.5
            # in axes coordinates.
            return RegularPolygon((0.5, 0.5), num_vars, radius=0.5, edgecolor="k")

        def _gen_axes_spines(self) -> dict[str, Spine]:
            # spine_type must be 'left'/'right'/'top'/'bottom'/'circle'.
            spine = Spine(axes=self, spine_type="circle", path=Path.unit_regular_polygon(num_vars))
            # unit_regular_polygon gives a polygon of radius 1 centered at
            # (0, 0) but we want a polygon of radius 0.5 centered at (0.5,
            # 0.5) in axes coordinates.
            spine.set_transform(Affine2D().scale(0.5).translate(0.5, 0.5) + self.transAxes)
            return {"polar": spine}

    register_projection(RadarAxes)
    return theta


def create_radar_plot(
    data: Sequence[Sequence[float]] | np.ndarray[Any, np.dtype[np.floating]],
    value_labels: Iterable[str],
    cmap: str | Colormap = "gist_rainbow",
    figsize: tuple[int, int] = (9, 9),
    max_val: float | None = None,
    label_size: float = 10,
) -> tuple[Figure, Axes]:
    """
    Creates a radar plot.

    Parameters
    ----------
    data : sequence of sequence of float or numpy.ndarray
        the data to be plotted
    value_labels : iterable of string
        the labels of the values to be plotted (not a single str)
    cmap : str or Colormap
        the name of the color map
    figsize : tuple or list of int
        the size of the figure
    max_val : float
        the largest possible value
    label_size : float
        the size of the label

    Raises
    ------
    TypeError
        if the arguments have the wrong type

    Returns
    -------
    Figure
        the figure
    Axes
        the axes
    """
    if not isinstance(data, Iterable):
        raise TypeError(f"data should have type Iterable, was {type(data)}")
    _check_iterable(value_labels, "value_labels", "labels")
    if isinstance(cmap, str):
        cmap = cm[cmap]
    elif not isinstance(cmap, Colormap):
        raise TypeError(f"cmap should have type str or Colormap, was {type(cmap)}")
    if type(figsize) is not tuple and type(figsize) is not list:
        raise TypeError(f"figsize should have type tuple or list, was {type(figsize)}")
    data = tuple(tuple(e) if not isinstance(e, Sequence) else e for e in data)
    # its len is needed
    if not isinstance(value_labels, Collection):
        value_labels = tuple(value_labels)
    if max_val is None:
        max_val = max(max(e) for e in data)
    elif not _is_float(max_val):
        raise TypeError(f"max_val should have type float, was {type(max_val)}")
    theta = _radar_factory(len(value_labels))
    fig, ax = plt.subplots(figsize=figsize, nrows=1, ncols=1, subplot_kw={"projection": "radar"})
    ax.set_rgrids([i * max_val / 5 for i in range(1, 5)], labels=["" for _ in range(4)])  # type: ignore[attr-defined] # attribute exists
    for i, d in enumerate(data):
        color = cmap(i / len(data))
        ax.plot(theta, d, color=color)
        ax.fill(theta, d, facecolor=color, alpha=0.25, label="_nolegend_")
    ax.set_varlabels(value_labels)  # type: ignore[attr-defined] # attribute exists
    ax.tick_params(labelsize=label_size)
    return (fig, ax)
