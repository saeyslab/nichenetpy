# Reference orders of nichenetr for test_prepare_ligand_receptor_visualization_order_hclust_same_as_nichenetr in
# tests/wrappers_helpers_test.py: prepare_ligand_receptor_visualization on a small ligand-receptor network (the links
# of the test) for each order_hclust ("both", "ligands", "receptors", "none").
# Usage, from this directory: Rscript generate_reference.R
# It writes orders.csv: per order_hclust and axis ("ligands" or "receptors"), the labels in the order of the heatmap
# matrix (position 1 is the first ligand column / receptor row of nichenetr's matrix).
suppressPackageStartupMessages({
  library(nichenetr)
  library(tibble)
  library(dplyr)
})
# 6 ligands x 8 receptors, chosen so that the clustering of both axes has no ties (no two ligands or receptors have
# the same links, and the Ward tree is the same for every input order of the ligands or receptors), so the order
# doesn't depend on how ties are broken
lr_network_top_df_long <- tribble(
  ~from, ~to, ~weight,
  "L1", "R1", 0.33, "L1", "R4", 0.66, "L1", "R7", 0.43,
  "L2", "R2", 0.39, "L2", "R3", 0.65, "L2", "R4", 0.33, "L2", "R8", 0.53,
  "L3", "R1", 0.62, "L3", "R3", 0.30, "L3", "R4", 0.20,
  "L4", "R1", 0.97, "L4", "R2", 0.59, "L4", "R3", 0.97, "L4", "R4", 0.73, "L4", "R6", 0.52,
  "L5", "R1", 0.31, "L5", "R5", 0.95, "L5", "R8", 0.35,
  "L6", "R1", 0.15, "L6", "R3", 0.67, "L6", "R4", 1.00, "L6", "R6", 0.46, "L6", "R7", 0.91, "L6", "R8", 0.11
)
# best first, not alphabetical; L7 has no links (nichenetr skips it)
best_upstream_ligands <- c("L4", "L7", "L1", "L6", "L3", "L5", "L2")
orders <- list()
for (order_hclust in c("both", "ligands", "receptors", "none")) {
  # receptors as rows, ligands as columns
  vis <- prepare_ligand_receptor_visualization(lr_network_top_df_long, best_upstream_ligands, order_hclust)
  orders[[length(orders) + 1]] <- tibble(
    order_hclust = order_hclust, axis = "ligands", position = seq_along(colnames(vis)), label = colnames(vis)
  )
  orders[[length(orders) + 1]] <- tibble(
    order_hclust = order_hclust, axis = "receptors", position = seq_along(rownames(vis)), label = rownames(vis)
  )
}
write.csv(bind_rows(orders), "orders.csv", row.names = FALSE)
cat("nichenetr", as.character(packageVersion("nichenetr")), "\n")
