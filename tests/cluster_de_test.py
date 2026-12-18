# type: ignore

"""
run_nichenet_cluster_de compared with nichenetr's nichenet_seuratobj_cluster_de on the same data (the data of
test_wrapper, after the gene alias conversion); the expected values are the output of
data/cluster_de_nichenetr/generate_reference.R
"""

import os

import numpy as np
import pandas as pd
import pytest
from common import get_anndata_file, get_model_pickle, get_network_files, network_path

from nichenetpy.gene_symbol import GeneAliasInfo
from nichenetpy.network import WeightedNetwork
from nichenetpy.visualization import prepare_ligand_receptor_visualization, prepare_ligand_target_visualization
from nichenetpy.wrappers import run_nichenet_cluster_de

reference_path = os.path.normpath("./tests/data/cluster_de_nichenetr")


def read_reference(geneset, name):
    return pd.read_csv(os.path.join(reference_path, f"{geneset}_{name}.csv"), keep_default_na=False)


@pytest.fixture(scope="module")
def results():
    model = get_model_pickle("mouse")
    ann = get_anndata_file("annData3531889.h5")
    # gene aliases to gene symbols, as in the notebooks and the R script
    get_network_files()
    GeneAliasInfo(os.path.join(network_path, "geneinfo_alias_mouse.csv")).alias_to_symbol(ann)
    return {
        geneset: run_nichenet_cluster_de(
            ann,
            model["predictor"],
            model["lr_network"],
            receiver_affected="CD8 T",
            receiver_reference="CD4 T",
            sender_celltypes=("Treg", "Mono", "NK", "B", "DC"),
            geneset=geneset,
        )
        for geneset in ("DE", "up", "down")
    }


@pytest.mark.parametrize("geneset", ["DE", "up", "down"])
def test_cluster_de_geneset_same_as_nichenetr(results, geneset):
    assert results[geneset]["geneset_oi"] == set(read_reference(geneset, "geneset")["gene"].tolist())


@pytest.mark.parametrize("geneset", ["DE", "up", "down"])
def test_cluster_de_background_same_as_nichenetr(results, geneset):
    expected = set(read_reference(geneset, "background")["gene"].tolist())
    assert results[geneset]["background_expressed_genes"] == expected


@pytest.mark.parametrize("geneset", ["DE", "up", "down"])
def test_cluster_de_ligand_activities_same_as_nichenetr(results, geneset):
    reference = read_reference(geneset, "ligand_activities")
    expected = dict(zip(reference["test_ligand"].tolist(), reference["aupr_corrected"].tolist(), strict=True))
    activities = results[geneset]["ligand_activities"]
    # the same potential ligands and the same activity for each of them
    assert set(activities) == set(expected)
    assert {ligand: act["aupr_corrected"] for ligand, act in activities.items()} == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("geneset", ["DE", "up", "down"])
def test_cluster_de_ligand_target_links_same_as_nichenetr(results, geneset):
    reference = read_reference(geneset, "ligand_target_links")
    expected = dict(
        zip(
            zip(reference["ligand"].tolist(), reference["target"].tolist(), strict=True),
            reference["weight"].tolist(),
            strict=True,
        )
    )
    links = {(ligand, target): weight for ligand, target, weight in results[geneset]["active_ligand_target_links"]}
    assert set(links) == set(expected)
    assert links == pytest.approx(expected, rel=1e-6)


# ---- heatmap data: prepare_ligand_target_visualization and prepare_ligand_receptor_visualization ----


def read_matrix(name):
    return pd.read_csv(os.path.join(reference_path, name), index_col=0, keep_default_na=False)


def assert_same_matrix(mat, row_labels, col_labels, expected):
    # the same labels and the same value for every (row, column) pair; the order is checked by assert_clusters
    assert set(row_labels) == set(expected.index.tolist())
    assert set(col_labels) == set(expected.columns.tolist())
    np.testing.assert_allclose(mat, expected.loc[row_labels, col_labels].to_numpy(), rtol=1e-6, atol=1e-12)


def assert_clusters(order, name):
    # the left/right order of two merged branches is a convention (it differs between R's hclust and scipy), so the
    # same tree gives the same order up to swapping branches: then every cluster of nichenetr's tree is a contiguous
    # block of the order; clusters merged at a height that occurs more than once (ties, e.g. labels with identical
    # profiles at distance 0) depend on the order in which the tied merges are done, so only clusters merged at a
    # unique height are checked
    position = {label: i for i, label in enumerate(order)}
    clusters = pd.read_csv(os.path.join(reference_path, name), keep_default_na=False)
    clusters = clusters[~clusters["height"].round(10).duplicated(keep=False)]
    for members in clusters["members"].tolist():
        positions = sorted(position[label] for label in members.split("|"))
        assert positions[-1] - positions[0] == len(positions) - 1, f"cluster {members} isn't contiguous in {order}"


@pytest.fixture(scope="module")
def ligand_target_visualization(results):
    reference = read_reference("DE", "ligand_target_links")
    links = list(
        zip(reference["ligand"].tolist(), reference["target"].tolist(), reference["weight"].tolist(), strict=True)
    )
    # the cutoff of nichenet_seuratobj_cluster_de (cutoff_visualization = 0.33)
    return prepare_ligand_target_visualization(get_model_pickle("mouse")["predictor"], links, cutoff=0.33)


def test_prepare_ligand_target_visualization_same_as_nichenetr(ligand_target_visualization):
    mat, targets, ligands = ligand_target_visualization
    assert_same_matrix(mat, targets, ligands, read_matrix("DE_vis_ligand_target.csv"))


@pytest.mark.parametrize(
    "axis, name", [(1, "DE_vis_ligand_target_target_clusters.csv"), (2, "DE_vis_ligand_target_ligand_clusters.csv")]
)
def test_prepare_ligand_target_visualization_clusters_same_as_nichenetr(ligand_target_visualization, axis, name):
    assert_clusters(ligand_target_visualization[axis], name)


@pytest.fixture(scope="module", params=["correlation", "binary"])
def ligand_receptor_visualization(request):
    links = pd.read_csv(os.path.join(reference_path, "DE_ligand_receptor_links.csv"), keep_default_na=False)
    return prepare_ligand_receptor_visualization(WeightedNetwork(links), clustering=request.param)


@pytest.fixture(scope="module")
def ligand_receptor_visualization_binary():
    links = pd.read_csv(os.path.join(reference_path, "DE_ligand_receptor_links.csv"), keep_default_na=False)
    return prepare_ligand_receptor_visualization(WeightedNetwork(links), clustering="binary")


def test_prepare_ligand_receptor_visualization_same_as_nichenetr(ligand_receptor_visualization):
    mat, ligands, receptors = ligand_receptor_visualization
    # nichenetr has the receptors as rows
    assert_same_matrix(mat.T, receptors, ligands, read_matrix("DE_vis_ligand_receptor.csv"))


@pytest.mark.parametrize(
    "axis, name",
    [(1, "DE_vis_ligand_receptor_ligand_clusters.csv"), (2, "DE_vis_ligand_receptor_receptor_clusters.csv")],
)
def test_prepare_ligand_receptor_visualization_clusters_same_as_nichenetr(
    ligand_receptor_visualization_binary, axis, name
):
    # clustering="binary" orders as nichenetr (binary distance, ward.D2); the default ("correlation") clusters on the
    # correlation of the weights
    assert_clusters(ligand_receptor_visualization_binary[axis], name)
