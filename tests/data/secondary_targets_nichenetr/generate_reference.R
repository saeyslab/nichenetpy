# Reference ligand-target matrices of nichenetr for test_secondary_targets_same_as_nichenetr in
# tests/model_construction_options_test.py: construct_ligand_target_matrix with secondary_targets = TRUE on a small
# network (the networks of the test), for both algorithms with a ligand-tf matrix (PPR, direct) and two cutoffs.
# Usage, from this directory: Rscript generate_reference.R
# It writes secondary_<algorithm>_cutoff<ltf_cutoff>.csv (genes as rows, ligands as columns).
suppressPackageStartupMessages({
  library(nichenetr)
  library(tibble)
})
lr_network <- tibble(from = c("L", "L2"), to = c("R", "R2"))
weighted_networks <- list(
  lr_sig = tibble(from = c("L", "L", "R", "R"), to = c("R", "T", "T", "L2"), weight = c(0.5, 0.25, 0.4, 0.3)),
  # G1 -> G4 gives a primary target (G1) a regulatory link, so there are secondary targets
  gr = tibble(
    from = c("L", "R", "T", "T", "L2", "G1"), to = c("G1", "G2", "G1", "G3", "G3", "G4"),
    weight = c(0.3, 0.2, 0.7, 0.4, 0.9, 0.6)
  )
)
for (algorithm in c("PPR", "direct")) {
  for (ltf_cutoff in c(0, 0.5)) {
    mat <- construct_ligand_target_matrix(
      weighted_networks, lr_network, ligands = list("L", "L2"), ltf_cutoff = ltf_cutoff, algorithm = algorithm,
      damping_factor = 0.5, secondary_targets = TRUE, ligands_as_cols = TRUE, remove_direct_links = "no"
    )
    write.csv(as.data.frame(mat) %>% rownames_to_column("gene"),
              paste0("secondary_", algorithm, "_cutoff", ltf_cutoff, ".csv"), row.names = FALSE)
  }
}
cat("nichenetr", as.character(packageVersion("nichenetr")), "\n")
