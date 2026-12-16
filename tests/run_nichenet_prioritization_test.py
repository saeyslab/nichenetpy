# type: ignore

"""
run_nichenet(get_prioritization_table=True) must give the same prioritization table as generate_info_tables and
generate_prioritization_table run step by step on the same data. Those steps are checked against nichenetr in
full_nichenet_test.py::test_steps_prioritization (same data and settings, including the number of rows, 1272).
"""

import os

import pandas as pd
from common import get_anndata_file, get_model_pickle, get_network_files, network_path

from nichenetpy.gene_symbol import GeneAliasInfo
from nichenetpy.prioritization import generate_prioritization_table
from nichenetpy.wrappers import generate_info_tables, run_nichenet


def test_run_nichenet_prioritization_table_same_as_steps() -> None:
    model = get_model_pickle("mouse")
    ann = get_anndata_file("annData3531889.h5")
    # gene aliases to gene symbols, as in the notebooks
    get_network_files()
    GeneAliasInfo(os.path.join(network_path, "geneinfo_alias_mouse.csv")).alias_to_symbol(ann)
    predictor = model["predictor"]
    lr_network = model["lr_network"]
    sender_celltypes = ("CD4 T", "Treg", "Mono", "NK", "B", "DC")
    res = run_nichenet(
        ann,
        predictor,
        lr_network,
        "CD8 T",
        "aggregate",
        "LCMV",
        "SS",
        sender_celltypes=sender_celltypes,
        expression_pct=0.05,
        targets_top_n=100,
        get_prioritization_table=True,
    )
    # the steps of test_steps_prioritization, from the same run_nichenet output
    lr_network_filtered = lr_network.subset_sep(res["expressed_ligands"], res["expressed_receptors"])
    info_tables = generate_info_tables(
        ann, "celltype", sender_celltypes, ["CD8 T"], lr_network_filtered, "aggregate", "LCMV", "SS", case_control=True
    )
    expected = generate_prioritization_table(
        info_tables["sender_receiver_info"],
        info_tables["sender_receiver_de"],
        res["ligand_activities_sorted_focused"],
        info_tables["lr_condition_de"],
    )
    table = res["prioritization_table"]
    assert len(table) == 1272
    pd.testing.assert_frame_equal(table, expected)
