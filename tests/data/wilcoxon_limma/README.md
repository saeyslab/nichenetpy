# Wilcoxon limma vs R

Reference data for `tests/wilcoxon_limma_test.py`, which checks that `metrics.group_metrics(wilcoxon_limma=True)`
gives the same p-values as limma, the test behind Seurat's `FindMarkers(test.use = "wilcox_limma")`. `tests/wilcoxon_scipy_test.py`
uses it too, to compare `wilcoxon.wilcoxon_rank_sum_test_with_correlation` with limma directly (both tails, also with
a correlation and a finite number of degrees of freedom).

> **Note:** the R scripts are not run by the test suite. The tests only read the CSV files, so R and limma are not
> needed to run them. The scripts document where the reference values come from and are only run by hand, to
> regenerate the CSV files after changing the data.

| File                               | Content                                                                        |
| ---------------------------------- | ------------------------------------------------------------------------------ |
| `data.csv`                         | dummy expression data, genes x cells (25 genes, 90 cells)                      |
| `meta.csv`                         | the group of each cell (A: 30, B: 35, C: 25 cells)                             |
| `generate_reference.R`             | computes the reference p-values with limma                                     |
| `pvals_limma.csv`                  | the reference p-values (output of `generate_reference.R`)                      |
| `generate_reference_correlation.R` | computes both tails with limma for several correlations and degrees of freedom |
| `pvals_limma_correlation.csv`      | its output (`gene`, `group`, `correlation`, `df`, `less`, `greater`)           |

`generate_reference.R` tests every gene for each group vs the rest with `limma::rankSumTestWithCorrelation`. It
uses the two-sided p-value as in Seurat: `min(2 * min(lower, upper), 1)`. `generate_reference_correlation.R` writes
both tails (`less`, `greater`) of the same tests with correlation 0, 0.1 and 0.5, each with `df = Inf` and 10.

## Regenerating the reference

Run from this directory:

    Rscript generate_reference.R
    Rscript generate_reference_correlation.R

The current file was generated with R 4.5.1 and limma 3.64.3 (identical to Seurat 5.3.0
`FindMarkers(test.use = "wilcox_limma")`).

`pvals_limma_correlation.csv` was generated with R 4.5.1 and limma 3.66.0.
