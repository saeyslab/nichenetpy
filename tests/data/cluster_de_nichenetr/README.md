# run_nichenet_cluster_de vs nichenetr

Reference values for `tests/cluster_de_test.py`. The test runs `run_nichenet_cluster_de` and checks that it gives the
same results as nichenetr's counterpart `nichenet_seuratobj_cluster_de` on the same data: the gene set of interest, the
background genes, the ligand activities (`aupr_corrected`) of all potential ligands and the ligand-target links of the
top 30 ligands, for the gene sets `DE`, `up` and `down`. For the `DE` result it also compares the heatmap data of
`prepare_ligand_target_visualization` and `prepare_ligand_receptor_visualization` (values and clustering) with their
nichenetr counterparts.

> **Note:** `generate_reference.R` is not run by the test suite. The test reads the CSV files in this folder, so R and
> nichenetr are not needed to run it. The script documents where the values come from and is only run by hand, to
> regenerate them after changing the data or the settings.

| File                                    | Content                                                                                                    |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `generate_reference.R`                  | computes the reference values with nichenetr and writes the CSV files                                      |
| `<geneset>_geneset.csv`                 | the gene set of interest (`gene`)                                                                          |
| `<geneset>_background.csv`              | the background expressed genes (`gene`)                                                                    |
| `<geneset>_ligand_activities.csv`       | the activities of all potential ligands (`test_ligand`, `auroc`, `aupr`, `aupr_corrected`, `pearson`)      |
| `<geneset>_ligand_target_links.csv`     | the ligand-target links of the top 30 ligands (`ligand`, `target`, `weight`)                               |
| `DE_vis_ligand_target.csv`              | `prepare_ligand_target_visualization` of the DE links (`cutoff = 0.33`), targets as rows                   |
| `DE_vis_ligand_target_*_clusters.csv`   | the clustering trees of its targets and ligands: one row per merge (`height`, `members` separated by `\|`) |
| `DE_ligand_receptor_links.csv`          | the ligand-receptor links of the top ligands (`from`, `to`, `weight`)                                      |
| `DE_vis_ligand_receptor.csv`            | `prepare_ligand_receptor_visualization` of these links (`order_hclust = "both"`), receptors as rows        |
| `DE_vis_ligand_receptor_*_clusters.csv` | the clustering trees of its receptors and ligands, as above                                                |

The left/right order of two merged branches is a convention that differs between R's `hclust` and scipy, so the test
doesn't compare the order itself: it checks that every cluster of nichenetr's tree that was merged at a unique height
is a contiguous block of nichenetpy's order (clusters merged at a tied height, e.g. labels with identical profiles at
distance 0, depend on the order of the tied merges).

The data isn't in this folder (about 800 MB); it's the same as for `../full_nichenet_nichenetr`. Download these files
into a directory of your choice and pass it to the script (`Rscript generate_reference.R <data directory>`, run from
this directory):

| File                                                                                                                       | Zenodo record                                                                                                        |
| -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `seuratObj.rds`                                                                                                            | [3531889](https://zenodo.org/records/3531889) (the same data as `annData3531889.h5`, which the tests use)            |
| `ligand_target_matrix_nsga2r_final_mouse.rds`, `lr_network_mouse_21122021.rds`, `weighted_networks_nsga2r_final_mouse.rds` | [7074291](https://zenodo.org/records/7074291) (the nichenetr v2 mouse model, the same model as `nichenet_mouse.pkl`) |

As in `../full_nichenet_nichenetr/generate_reference.R`, the script first converts gene aliases to gene symbols (the
test does the same with `GeneAliasInfo.alias_to_symbol` and `geneinfo_alias_mouse.csv`).

Settings (the defaults of `run_nichenet_cluster_de`): receiver affected `CD8 T`, receiver reference `CD4 T`, senders
`Treg`, `Mono`, `NK`, `B` and `DC`, `expression_pct = 0.10`, `lfc_cutoff = 0.25`, adjusted p-value <= 0.05, top 30
ligands and top 200 targets per ligand. nichenetr's `geneset = "down"` filters on `avg_log2FC <= lfc_cutoff` (nichenetpy:
`lfc <= -lfc_cutoff`), so the script calls it with `lfc_cutoff = -0.25` for `down`. The senders are given explicitly:
nichenetr's `sender = "all"` means all cell types, nichenetpy's `sender_celltypes=None` means all genes (as nichenetr's
`sender = "undefined"`).

Generated with nichenetr 2.2.1.1 and Seurat 6.0.1 (R 4.5.1).
