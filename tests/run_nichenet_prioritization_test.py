# type: ignore

"""
run_nichenet(get_prioritization_table=True) must give the same prioritization table as generate_info_tables and
generate_prioritization_table run step by step on the same data. Those steps are checked against nichenetr in
full_nichenet_test.py::test_steps_prioritization (same data and settings, including the number of rows, 1272).
"""

import os

import numpy as np
import pandas as pd
from anndata import AnnData
from common import get_anndata_file, get_model_pickle, get_network_files, network_path

from nichenetpy.gene_symbol import GeneAliasInfo
from nichenetpy.network import LigandReceptorNetwork
from nichenetpy.prediction import LigandActivityPredictor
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


def _log_ann(log):
    # 2 senders and a receiver, 2 conditions, 6 cells per cell type and condition; the "data" layer is log(1 + x) of continuous expression
    # values with zeros (continuous: no ties in the log fold changes, so the table's order doesn't depend on rounding)
    rng = np.random.default_rng(0)
    genes = ["L1", "L2", "L3", "R1", "R2", "g0", "g1", "g2", "g3", "g4"]
    celltypes = [ct for ct in ("S1", "S2", "R") for _ in range(12)]
    conditions = ["A", "B"] * 18
    values = rng.gamma(2.0, 2.0, (36, len(genes))) * (rng.random((36, len(genes))) < 0.7)
    data = log(1 + values)
    obs = pd.DataFrame({"celltype": celltypes, "condition": conditions}, index=[f"c{i}" for i in range(36)])
    return AnnData(X=data.copy(), obs=obs, var=pd.DataFrame(index=genes), layers={"data": data})


def test_run_nichenet_lfc_denormalize():
    # the same expression as natural-log data with the default lfc_denormalize (expm1, as nichenetr) and as log2 data
    # with its inverse must give the same results: the log fold changes of lfcs and of the prioritization table and the
    # table's average expression all undo the log with lfc_denormalize
    rng = np.random.default_rng(1)
    genes = ["L1", "L2", "L3", "R1", "R2", "g0", "g1", "g2", "g3", "g4"]
    predictor = LigandActivityPredictor(np.asfortranarray(rng.random((len(genes), 3))), genes, ["L1", "L2", "L3"])
    lr_network = LigandReceptorNetwork([("L1", "R1"), ("L2", "R2"), ("L3", "R1")])
    kwargs = {
        "sender_celltypes": ["S1", "S2"],
        "expression_pct": 0,
        "max_pval_adj": 1,
        "get_lfc": True,
        "get_prioritization_table": True,
        "case_control": True,
    }
    natural = run_nichenet(_log_ann(np.log), predictor, lr_network, "R", "condition", "A", "B", **kwargs)
    log2 = run_nichenet(
        _log_ann(np.log2),
        predictor,
        lr_network,
        "R",
        "condition",
        "A",
        "B",
        lfc_denormalize=lambda x: 2**x - 1,
        **kwargs,
    )
    assert natural["geneset_oi"] == log2["geneset_oi"]
    assert len(natural["lfcs"]) == 2
    for (genes_natural, lfc_natural), (genes_log2, lfc_log2) in zip(natural["lfcs"], log2["lfcs"], strict=True):
        assert genes_natural == genes_log2
        np.testing.assert_allclose(lfc_log2, lfc_natural)
    assert len(natural["prioritization_table"]) > 0
    pd.testing.assert_frame_equal(log2["prioritization_table"], natural["prioritization_table"])
    # with the default, log2 data gives other log fold changes (what the test would see if lfc_denormalize was ignored)
    default = run_nichenet(_log_ann(np.log2), predictor, lr_network, "R", "condition", "A", "B", **kwargs)
    assert not np.allclose(default["lfcs"][0][1], natural["lfcs"][0][1])
