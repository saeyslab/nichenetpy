# Reference values of nichenetr for tests/cluster_de_test.py: nichenet_seuratobj_cluster_de (the counterpart of
# nichenetpy's run_nichenet_cluster_de) on the data of test_wrapper, after converting gene aliases to gene symbols as
# the notebooks do.
# Usage, from this directory: Rscript generate_reference.R <data directory>
#   <data directory> contains seuratObj.rds (Zenodo record 3531889) and the nichenetr v2 mouse model
#   ligand_target_matrix_nsga2r_final_mouse.rds, lr_network_mouse_21122021.rds and
#   weighted_networks_nsga2r_final_mouse.rds (Zenodo record 7074291)
# It writes <geneset>_geneset.csv, <geneset>_background.csv, <geneset>_ligand_activities.csv and
# <geneset>_ligand_target_links.csv into this directory, for the gene sets DE, up and down.
suppressPackageStartupMessages({
  library(nichenetr)
  library(Seurat)
  library(dplyr)
  library(tibble)
})
args <- commandArgs(trailingOnly = TRUE)
data_dir <- args[1]

# ---- data and model (as in ../full_nichenet_nichenetr/generate_reference.R) ----
original <- UpdateSeuratObject(readRDS(file.path(data_dir, "seuratObj.rds")))
counts <- GetAssayData(original, assay = "RNA", layer = "counts")
data <- GetAssayData(original, assay = "RNA", layer = "data")
genes <- rownames(data)
# alias_to_symbol_seurat doesn't support Seurat v5 objects, so the expression matrices are renamed as it does (gene
# names that would become the same symbol keep their original name) and a new Seurat object is created
newnames <- convert_alias_to_symbols(genes, organism = "mouse", verbose = FALSE)
doubles <- newnames %>% table() %>% .[. > 1] %>% names()
genes_remove <- (names(newnames[newnames %in% doubles]) != (newnames[newnames %in% doubles])) %>%
  .[. == TRUE] %>% names()
newnames[genes_remove] <- genes_remove
genes <- unname(newnames)
rownames(counts) <- genes
rownames(data) <- genes
seurat_obj <- CreateSeuratObject(counts = counts, meta.data = original@meta.data, min.cells = 0, min.features = 0)
seurat_obj <- SetAssayData(seurat_obj, layer = "data", new.data = data)
Idents(seurat_obj) <- "celltype"

ligand_target_matrix <- readRDS(file.path(data_dir, "ligand_target_matrix_nsga2r_final_mouse.rds"))
lr_network <- readRDS(file.path(data_dir, "lr_network_mouse_21122021.rds")) %>% distinct(from, to)
weighted_networks <- readRDS(file.path(data_dir, "weighted_networks_nsga2r_final_mouse.rds"))

# ---- nichenet_seuratobj_cluster_de with the defaults of run_nichenet_cluster_de ----
# "down" filters on avg_log2FC <= lfc_cutoff in nichenetr (nichenetpy: lfc <= -lfc_cutoff), so it gets -0.25
for (geneset in c("DE", "up", "down")) {
  res <- nichenet_seuratobj_cluster_de(
    seurat_obj = seurat_obj, receiver_affected = "CD8 T", receiver_reference = "CD4 T",
    sender = c("Treg", "Mono", "NK", "B", "DC"), ligand_target_matrix = ligand_target_matrix,
    lr_network = lr_network, weighted_networks = weighted_networks, expression_pct = 0.10,
    lfc_cutoff = if (geneset == "down") -0.25 else 0.25, geneset = geneset, filter_top_ligands = TRUE,
    top_n_ligands = 30, top_n_targets = 200, verbose = FALSE
  )
  write.csv(data.frame(gene = sort(res$geneset_oi)), paste0(geneset, "_geneset.csv"), row.names = FALSE)
  write.csv(data.frame(gene = sort(res$background_expressed_genes)), paste0(geneset, "_background.csv"),
            row.names = FALSE)
  write.csv(res$ligand_activities %>% select(test_ligand, auroc, aupr, aupr_corrected, pearson),
            paste0(geneset, "_ligand_activities.csv"), row.names = FALSE)
  write.csv(res$ligand_target_df %>% select(ligand, target, weight), paste0(geneset, "_ligand_target_links.csv"),
            row.names = FALSE)
  cat(geneset, ": geneset", length(res$geneset_oi), "background", length(res$background_expressed_genes),
      "ligands", nrow(res$ligand_activities), "links", nrow(res$ligand_target_df), "\n")
  if (geneset == "DE") {
    res_de <- res
  }
}

# ---- heatmap data of the DE result: prepare_ligand_target_visualization and prepare_ligand_receptor_visualization ----
# the clustering trees are written as the members of every merged cluster (one row per cluster, members separated by
# "|"), so the test can check that each cluster is contiguous in nichenetpy's order (the left/right order of the
# branches is a convention that differs between R's hclust and scipy)
write_clusters <- function(hc, file) {
  members <- list()
  clusters <- character(nrow(hc$merge))
  for (i in seq_len(nrow(hc$merge))) {
    side <- function(j) if (j < 0) hc$labels[-j] else members[[j]]
    members[[i]] <- c(side(hc$merge[i, 1]), side(hc$merge[i, 2]))
    clusters[i] <- paste(sort(members[[i]]), collapse = "|")
  }
  write.csv(data.frame(height = hc$height, members = clusters), file, row.names = FALSE)
}
write_matrix <- function(mat, file) write.csv(as.data.frame(mat) %>% rownames_to_column("row"), file, row.names = FALSE)

# the ligand-target heatmap with the cutoff of nichenet_seuratobj_cluster_de (cutoff_visualization = 0.33);
# rows: targets, columns: ligands; the trees are computed as in prepare_ligand_target_visualization
vis_lt <- prepare_ligand_target_visualization(res_de$ligand_target_df, ligand_target_matrix, cutoff = 0.33)
write_matrix(vis_lt, "DE_vis_ligand_target.csv")
write_clusters(hclust(dist(1 - cor(t(vis_lt))), method = "ward.D2"), "DE_vis_ligand_target_target_clusters.csv")
write_clusters(hclust(dist(1 - cor(vis_lt)), method = "ward.D2"), "DE_vis_ligand_target_ligand_clusters.csv")

# the ligand-receptor heatmap of the top ligands; rows: receptors, columns: ligands; the trees are computed as in
# prepare_ligand_receptor_visualization (binary distance)
lr_long <- res_de$ligand_receptor_df %>% select(from = ligand, to = receptor, weight)
write.csv(lr_long, "DE_ligand_receptor_links.csv", row.names = FALSE)
vis_lr <- prepare_ligand_receptor_visualization(lr_long, res_de$top_ligands, order_hclust = "both")
write_matrix(vis_lr, "DE_vis_ligand_receptor.csv")
lr_mat <- lr_long %>% tidyr::spread("from", "weight", fill = 0)
lr_mat <- lr_mat %>% select(-to) %>% as.matrix() %>% magrittr::set_rownames(lr_mat$to)
write_clusters(hclust(dist(lr_mat, method = "binary"), method = "ward.D2"),
               "DE_vis_ligand_receptor_receptor_clusters.csv")
write_clusters(hclust(dist(t(lr_mat), method = "binary"), method = "ward.D2"),
               "DE_vis_ligand_receptor_ligand_clusters.csv")
cat("ligand-target heatmap", dim(vis_lt), "ligand-receptor heatmap", dim(vis_lr), "\n")
cat("nichenetr", as.character(packageVersion("nichenetr")), "Seurat", as.character(packageVersion("Seurat")), "\n")
