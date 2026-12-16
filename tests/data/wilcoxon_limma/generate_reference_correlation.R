# Reference p-values for test_wilcoxon_rank_sum_test_with_correlation_correlation_same_as_limma in
# tests/wilcoxon_scipy_test.py: limma::rankSumTestWithCorrelation for every gene, each group vs the rest, with a
# correlation between the cells of the group and a finite number of degrees of freedom (generate_reference.R only
# uses correlation 0), both tails ("less", "greater")
# usage (from this directory): Rscript generate_reference_correlation.R
suppressPackageStartupMessages(library(limma))
data <- as.matrix(read.csv("data.csv", row.names = 1, check.names = FALSE))  # genes x cells
meta <- read.csv("meta.csv", row.names = 1)
settings <- expand.grid(correlation = c(0, 0.1, 0.5), df = c(Inf, 10))
pvals <- do.call(rbind, lapply(sort(unique(meta$group)), function(g) {
  idx <- which(meta$group == g)
  do.call(rbind, lapply(seq_len(nrow(settings)), function(s) {
    do.call(rbind, lapply(rownames(data), function(x) {
      p <- rankSumTestWithCorrelation(
        index = idx, statistics = data[x, ], correlation = settings$correlation[s], df = settings$df[s]
      )
      data.frame(gene = x, group = g, correlation = settings$correlation[s], df = settings$df[s],
                 less = p[["less"]], greater = p[["greater"]])
    }))
  }))
}))
write.csv(pvals, "pvals_limma_correlation.csv", row.names = FALSE)
cat("limma", as.character(packageVersion("limma")), "rows", nrow(pvals), "\n")
