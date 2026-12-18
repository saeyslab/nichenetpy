# Ligand-receptor heatmap order vs nichenetr

Reference values for `test_prepare_ligand_receptor_visualization_order_hclust_same_as_nichenetr` in
`tests/wrappers_helpers_test.py`. The test runs `prepare_ligand_receptor_visualization(clustering="binary")` with each
`order_hclust` and checks that it orders the ligands and receptors as nichenetr's
`prepare_ligand_receptor_visualization(lr_network_top_df_long, best_upstream_ligands, order_hclust)` on the same links.

> **Note:** `generate_reference.R` is not run by the test suite. The test reads the CSV file in this folder, so R and
> nichenetr are not needed to run it. The script documents where the values come from and is only run by hand
> (`Rscript generate_reference.R`, from this directory), to regenerate them after changing the links or the ranking.

| File                   | Content                                                                                               |
| ---------------------- | ----------------------------------------------------------------------------------------------------- |
| `generate_reference.R` | computes the orders with nichenetr and writes the CSV file                                            |
| `orders.csv`           | per `order_hclust` and axis (`ligands` or `receptors`), the labels in the order of nichenetr's matrix |

The links are small and written in the script and the test: 6 ligands and 8 receptors, chosen so that the clustering of
both axes has no ties (no two ligands or receptors have the same links, and the Ward tree is the same for every input
order), so the order doesn't depend on how R and scipy break ties. The ranking `best_upstream_ligands` is not
alphabetical and contains a ligand without links (`L7`), which nichenetr leaves out. nichenetr's matrix has the
receptors as rows and the ligands as columns; nichenetpy's has the ligands as rows, the orders are compared per axis.

Generated with nichenetr 2.2.1.1 (R 4.5.1).
