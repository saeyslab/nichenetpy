# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [1.0.0] - 2026-05-29

## [1.0.1] - 2026-06-29

### Changed

- Changed some code in `ann_utils.subset_ann` so that it uses pandas built-in functions.
- Changed some code in `extraction._get_expressed_features` so that it uses pandas built-in functions.
- Changed some code in `model_construction.construct_ligand_tf_matrix` so that it uses pandas built-in functions.
- Changed some code in `model_construction.construct_tf_target_matrix` so that it uses pandas built-in functions.
- Changed some code in `network.Network.__init__` so that it uses pandas built-in functions.
- Changed some code in `prioritization.process_table_to_ic` so that it uses pandas built-in functions.
- Changed some code in `utils.decomplexify` so that it uses pandas built-in functions.
- Changed some code in `visualization.visualize_ligand_signaling_graph` so that it uses pandas built-in functions.
- Changed some code in `visualization.create_mushroom_plot` so that it uses pandas built-in functions.
- Changed some code in `wilcoxon._rank_cells` so that it uses pandas built-in functions.
- Changed some code in `wrappers.create_ligand_links_circos_plot` so that it uses pandas built-in functions.
- Updated docstring in `model_construction.construct_ligand_tf_matrix`.

## [1.0.2] - 2026-08-11

### Added

- New version of the optimization procedure.
- Added extra comments in `evaluation.get_single_ligand_importances` and `evaluation.evaluate_single_importances_ligand_prediction`.

### Fixed

- Fixed bug where `celltype` was hardcoded in `prioritization.get_avg_exp`.
- Fixed bug where `celltype` was hardcoded in `visualization.assign_ligands_to_celltype`.

## [1.0.3] - 2026-10-05

### Added

- Support for latest python versions.

### Changed

- `io_test.test_io` now uses randomly generated test objects in stead of objects saved in a file.

## [1.0.4] - 2026-10-15

### Fixed

- Fixed bug when reading GeneAliasInfo or GeneInfo from csv files where commas inside gene symbols where used for splitting.

## [2.0.0] - 2026-11-30

### Added

- Support for scipy sparse arrays.

- Combinations of int gene ids are supported: a combination is named by the tuple of its ids (`typing.GeneCombination`), a combination of gene symbols keeps its name (e.g. "TNF-LTB"). The ligand names of a `prediction.LigandActivityPredictor` can therefore be genes or tuples of genes. A combination can also be passed to the predictor as a tuple of genes, e.g. `("TNF", "LTB")` for "TNF-LTB".

- Added `exception.NotInModelError`, raised by `prediction.LigandActivityPredictor` when a gene or ligand isn't in the ligand-target matrix. It's a `KeyError` and, as before, a `ValueError`.

- Added `metrics.calculate_evaluation_metrics`, which computes a chosen subset of the metrics `aupr`, `aupr_corrected`, `auroc`, `pearson`, `map` and `ndcg` (`map` and `ndcg` only for ligand prediction).

- Added `exception.NoTrueSamplesError` (a `ValueError`), raised by `metrics.calculate_evaluation_metrics` and `metrics.calculate_prediction_evaluation_metrics` when there are no true samples (was a plain `ValueError`).

- Added function `metrics.precision_at_k`

- Added function `metrics.average_precision_at_k`

- Added function `metrics.dcg_at_k`

- Added function `metrics.ndcg_at_k`

- Added `ligand_evaluation_metrics` and/or `target_evaluation_metrics` arguments to choose which evaluation metrics are computed, in `parameter_optimization.evaluate_model` and `parameter_optimization.construct_and_evaluate` (both), `evaluation.evaluate_single_importances_ligand_prediction` (both), `evaluation.get_single_ligand_importances` (target) and `prediction.LigandActivityPredictor.evaluate_target_prediction` and `prediction.LigandActivityPredictor.predict_ligand_activities` (target). They accept any Iterable of metric names (a set is used in sorted order); a single str raises a `TypeError`.

- Added `metric_score_f` and `objective_fs` arguments to `parameter_optimization.compute_evaluation_scores` and `parameter_optimization.construct_and_evaluate`, to choose the metric score that selects the best ligand ranking metric and the optimization objectives. Presets are available in `parameter_optimization.metric_score_f_dct` (`"NNv2"`, `"all_geometric_mean"`) and `parameter_optimization.objective_fs_dct` (`"NNv2"`, `"map&ndcg"`); the default (`"NNv2"`) computes the same scores as before.

- Added a `target_evaluation_metric` argument to `wrappers.run_nichenet`, `wrappers.run_nichenet_cluster_de`, `prioritization.generate_prioritization_table`, `visualization.create_barcode_plot` and the activity plotting functions in `wrappers` (`create_ligand_activity_hist`, `create_ligand_activity_heatmap`, `create_lfc_heatmap`), which previously always used `aupr_corrected`.

- Added `split_direct` and `direct_coef` arguments to `model_construction.construct_ligand_target_matrix`, `model_construction.construct_model_from_source_weights` and `parameter_optimization.construct_and_evaluate`. They control how much weight direct ligand-target links get relative to indirect ones. `split_direct` chooses which matrix is split into a direct and an indirect part: `"ltf"` (ligand-tf), `"tft"` (tf-target), `"ltf-tft"` (both) or `"no"` (default, unchanged behaviour). The ligand-target matrix is then `direct_coef * direct + (1 - direct_coef) * indirect`. `"ltf"` and `"ltf-tft"` require `algorithm="PPR"`. With `"tft"` and `"ltf-tft"`, the direct links are the regulatory links that start at any ligand of the ligand-receptor network (including the members of ligand combinations), so a ligand's row doesn't depend on which other ligands are requested (e.g. the evaluation ligands during parameter optimization vs all ligands in the final model).

- Added `split_ppr` argument to `model_construction.construct_ligand_tf_matrix`, which separates the PPR scores into two matrices.

- `visualization.heatmap_1d`, `visualization.heatmap_2d` and `visualization.create_radar_plot` now also accept a `matplotlib.colors.Colormap` for `cmap`, in addition to a colormap name.

- `prediction.LigandActivityPredictor` accepts the row and column names as a `pandas.Index` (e.g. `ann.var_names`) or a `numpy.ndarray`, in addition to a list or tuple.

- Added a `random_state` argument (int, numpy.random.Generator or None) to `prediction.LigandActivityPredictor.replace_zero_col_by_noisy_scores` and `parameter_optimization.construct_and_evaluate`, to make the noise that replaces all-zero columns of the ligand-target matrix (and therefore the evaluation scores) reproducible. The default (None) uses numpy's global random state (nichenetpy 1.x used Python's `random` module).

- `utils.rank_genes_groups_to_dataframe` has a new column `pct_ref`: the fraction of expressing cells in the reference cells (the other cells, or the reference group), as the `pct_ref` column of `metrics.group_metrics`.

### Changed

- The `inplace` argument of pandas methods (deprecated in pandas 3.1) is no longer used.

- Type signatures have been altered and static type checking has been enabled for the package.

- `parameter_optimization.compute_evaluation_scores` returns a nested dict (`"target_prediction"` / `"ligand_prediction"` → metric → score) instead of a tuple of 4 floats, and `parameter_optimization.construct_and_evaluate` returns `(model, scores)` instead of `(model, target_auroc, target_aupr, ligand_auroc, ligand_aupr)`.

- `prediction.LigandActivityPredictor` stores a copy of the row and column names, so changing the names that were passed no longer makes the predictor inconsistent. `row_names` and `col_names` are read-only properties that return a tuple, also available as `gene_names` and `ligand_names` (predictors pickled with older versions are converted when they're loaded).

- `parameter_optimization.evaluate_model` and `construct_and_evaluate` no longer depend on the iteration order of sets: the rows of `performances_ligand_prediction` follow the order of the evaluation data, and the ligands are sorted (by their members: a combination right after its first member, int ids numerically), so results (including the noise of `replace_zero_col_by_noisy_scores` with a fixed `random_state`) are identical across Python processes.

- `parameter_optimization.construct_and_evaluate` now returns the empty solution (all scores 0, for the metrics of `objective_fs`) when all ligand-receptor and signaling sources have weight 0, instead of constructing and evaluating a model without a ligand-signaling network.

- Faster quantile clipping and conversion of shortest path lengths to scores (SPL algorithm) during ligand-tf matrix construction; shortest paths are now computed with `scipy.sparse.csgraph.dijkstra` (~20x faster SPL ligand-tf matrices).

- `model_construction.construct_ligand_tf_matrix` (and therefore `construct_ligand_target_matrix` and `construct_model_from_source_weights`) now raises a `ValueError` when none of the requested ligands are present in the weighted networks, instead of failing later during matrix multiplication.

- Removed the `graph` module (`graph.dijkstra_spl` and `graph.get_reachable_nodes`), use `scipy.sparse.csgraph` instead. As a result, `visualization.get_ligand_signaling_path` (and so the graph drawn by `visualization.visualize_ligand_signaling_graph`) may pick a different path when several shortest paths have the same length.

- Sparse matrix files written by `io.write_sparse_matrix` start with a header that stores whether the matrix is CSC or CSR, and `io.read_csc_matrix` / `read_csr_matrix` raise a `ValueError` for a file in the other format (a square matrix read with the wrong reader was silently transposed). Files without a header (written by nichenetpy 1.x) can still be read, but nichenetpy 1.x can't read the new files.

- `io.read_csc_matrix` and `io.read_csr_matrix` now return a `scipy.sparse.csc_array` / `csr_array` by default, as scipy expects to deprecate the sparse matrix interface. Use `sparse_array=False` to get a `csc_matrix` / `csr_matrix` as before.

- `io.write_ligand_target_matrix` and `io.write_sparse_matrix` are 2-2.5 times faster and no longer use twice the size of the matrix in extra memory while writing; apart from the header of sparse matrix files (see above), the files are unchanged.

- The matrix writers in `io` accept any ordered sequence of names (e.g. a tuple, numpy array or `pandas.Index`) instead of only a list, and `io.write_network` and `io.write_weighted_network` accept any iterable of links (e.g. a generator).

- `network.Network` and `network.WeightedNetwork` store a sorted copy of the mapping list, so the list no longer needs to be sorted by "from" and later changes to it don't affect the network.

- Faster `extraction.average_expression` (and therefore `prioritization.get_avg_exp`), e.g. ~25-60 times for 20,000 cells, and faster ligand activity prediction: `prediction.LigandActivityPredictor.predict_ligand_activities` ~2 times, `predict_single_cell_ligand_activities` ~2.5 times, and `get_col` on sparse matrices ~9 times; `metrics.group_metrics` with `wilcoxon_limma=True` (and so `prioritization.calculate_de`) ranks each gene once for all groups (~4 times faster with 10 groups). The results are unchanged.

- `ltf_cutoff` must be smaller than 1 in `model_construction.construct_ligand_tf_matrix`, `construct_ligand_target_matrix` and `construct_model_from_source_weights` (1 set every ligand-tf score to 0); NicheNetR allows 1.

- Personalized PageRank (`algorithm="PPR"`, the default) in `model_construction.construct_ligand_tf_matrix` (and therefore `construct_ligand_target_matrix`, `construct_model_from_source_weights` and the parameter optimization) now uses the model of NicheNetR (igraph's PRPACK solver) instead of scikit-network: the score that reaches a gene without outgoing links in the ligand-signaling network returns to the ligand, and self-loops are followed like other links. It's computed by power iteration, which stops for each ligand when its scores change by less than 1e-10 (PRPACK uses Gauss-Seidel); a ligand's scores don't depend on the other ligands. The scores match NicheNetR up to about 1e-9, so all PPR ligand-tf and ligand-target matrices change compared to before, more so for a higher `damping_factor` (up to 0.017 at 0.5 and 0.33 at 0.99 on a small test network). Each ligand is computed once, also when it is part of several combinations. `damping_factor` must now be smaller than 1 for every algorithm (1 was refused by scikit-network for PPR, and accepted for SPL and direct, which don't use it). The previous implementation is still available with the new argument `ppr_implementation="scikit-network"`; scikit-network is no longer a required dependency, install it with the optional extra `pip install nichenetpy[sknetwork]`.

- `normalization.scaling_zscore` (and therefore `activity_zscore` in `prioritization.generate_prioritization_table`) now uses the sample standard deviation (ddof=1), as NicheNetR's `scaling_zscore` (R's `sd`). The z-scores are smaller by a factor sqrt((n-1)/n) for n values; the order of the prioritization table and the prioritization scores don't change.

- `prioritization.generate_prioritization_table` now uses the sign of the log fold change as NicheNetR (`numpy.sign`: 0 for an lfc of 0 and NaN for a NaN lfc, both were treated as positive) to compute `pval_adapted_*`; this only matters for DE tables with an lfc of exactly 0 and a p-value below 1, or a NaN lfc.

- `wrappers.get_geneset_oi` has a new required argument `condition_ref`, right after `condition_oi` (as in `wrappers.run_nichenet`): the condition of interest is compared with this reference condition, as NicheNetR does, or with all other conditions (the previous behaviour) if it's None. Calls that pass `layer` or a later argument by position need to be adapted. It raises a `ValueError` when `condition_oi` or `condition_ref` isn't a condition of the receiver cells or both are the same.

- The scanpy path of `prioritization.calculate_de` (`use_scanpy=True`) applies `features`, `min_pct`, `min_abs_lfc` and `pval_thresh` as the default path (`metrics.group_metrics`) does; they were ignored. scanpy still tests all genes (so the adjusted p-values are computed over all genes, as with `group_metrics`), and only the rows of the genes in `features`, expressed in at least `min_pct` of the cells of the cell type or of the other cells, with an absolute log fold change (scanpy's) of at least `min_abs_lfc` and a p-value smaller than `pval_thresh` are kept. With the default values, only the rows with a p-value of 1 are left out, as in the default path. A gene of `features` that isn't in the AnnData object raises a `KeyError`.

- `wrappers.get_geneset_oi` with `use_scanpy=True` keeps a gene if it's expressed in at least `min_pct` of the cells of the condition of interest or of the reference cells, as the default path and Seurat's `min.pct`; it only used the condition of interest.

- Arguments that are an Iterable of str (gene symbols, metric names, cell types, labels) raise a `TypeError` for a single str, which was split into its characters (or, for `prioritization.get_avg_exp`, used as one gene): `ann_utils.subset_ann` (`genes`, `layers`), `metrics.group_metrics`, `prioritization.calculate_de` and `prioritization.get_avg_exp` (`features`), `extraction.average_expression` (`keys`), `extraction.get_weighted_ligand_receptor_links`, `metrics.calculate_evaluation_metrics` (`metrics`), `model_construction.construct_ligand_tf_matrix` and `construct_ligand_target_matrix` (`ligands`), `parameter_optimization.compute_evaluation_scores` (`ligands`) and `construct_and_evaluate` (the metrics), `evaluation.get_single_ligand_importances` and `evaluation.evaluate_single_importances_ligand_prediction`, the `prediction.LigandActivityPredictor` methods `predict_ligand_activities`, `get_weighted_ligand_target_links` and `evaluate_target_prediction`, `prediction.assess_rf_class_probabilities` (`ligands_oi`), `gene_symbol.GeneAliasInfo.alias_to_symbol`, `gene_symbol.GeneInfo.convert_human_to_mouse_symbols` and `convert_mouse_to_human_symbols` (which now check their argument when they're called), `visualization.create_radar_plot` (`value_labels`) and `wrappers.create_ligand_receptor_links_prioritization_circos_plot`. Arguments that also accept a single str say so in their annotation (e.g. `sender_celltypes` of `wrappers.run_nichenet`).

- Iterable arguments are only copied when that's needed: an argument that's used once isn't copied, and an argument that's used more than once is only stored in a list when it can be used only once (e.g. a generator).

- The public API is fully type annotated: every public function and method annotates all its arguments and its return type (e.g. `evaluation.EvaluationData.keys` returns a `KeysView[str]`, `network.Network.subset` the type of the network, `wrappers.calculate_fraction_top_predicted_fisher` scipy's `SignificanceResult`; `layer` of `prioritization.calculate_de` and the axis and color bar labels of the heatmaps in `wrappers` are annotated as str, `cmap` as str or Colormap).

### Fixed

- Corrected docstrings.

- Corrected the documentation of `sender_celltypes` in `wrappers.run_nichenet_cluster_de`: None doesn't filter ligands on sender expression (NicheNetR's sender = "undefined"); for NicheNetR's default sender = "all", pass all cell types.

- `visualization.reorder_labels` and `wilcoxon.wilcoxon_rank_sum_test` (`genes`) accept a numpy array and a `pandas.Index` (e.g. `ann.var_names`), and so does `utils.subset_matrix` (`rows`, `cols`), which rejected a numpy array for `cols` unless `rows` was one too. `reorder_labels` raises a `ValueError` when the number of labels doesn't match the shape of the matrix (too many labels were silently cut off) and always returns lists.

- The writers in `io` (`write_ligand_target_matrix`, `write_sparse_matrix`, `write_network`, `write_weighted_network`) raise a `TypeError` with a clear message when a name isn't a gene symbol (e.g. an int gene id).

- Fixed the validation of ligands in `evaluation.EvaluationData`. Created from a dict or `pandas.DataFrame` (or with `data[key] = ...`), it rejected int gene ids, numpy integers and combinations given as a tuple, and added the key to the caller's dict; `add` rejected numpy integers and tuples. Both accepted invalid members of a combination (e.g. booleans). All paths now check and convert a ligand the same way, and an invalid ligand raises a `TypeError` (was a `ValueError`).

- `wrappers.create_ligand_activity_heatmap` raises a clear `ValueError` when there are no ligands, as `create_ligand_activity_hist` does.

- Fixed `ann_utils.subset_ann`, `extraction.get_expressed_genes`, `extraction.get_lfc_celltype` and `metrics.group_metrics` selecting the wrong cells when a cell name occurs more than once (e.g. after concatenating datasets); cells are selected by position.

- NaN is no longer accepted for `damping_factor` (`model_construction.construct_ligand_tf_matrix` / `construct_ligand_target_matrix`), `hub` (`model_construction.apply_hub_correction`) and `pct` (`extraction.get_expressed_genes`); it gave NaN scores or no expressed genes.

- `parameter_optimization.evaluate_model` only leaves out (with a warning) the settings whose ligand prediction can't be evaluated because there is no active ligand; every other error was also turned into a warning, which hid bugs.

- Fixed bug in `prediction.LigandActivityPredictor.replace_zero_col_by_noisy_scores` where a sparse ligand-target matrix raised a `ValueError`. The method is also faster (~15x for a dense and ~3x for a sparse 25,000 x 1,300 matrix); the noise is now drawn with `numpy.random`.

- Fixed `io.write_ligand_target_matrix` failing for a predictor with a sparse ligand-target matrix; a sparse `mat` is accepted too.

- Fixed bugs in `visualization.create_barcode_plot`: the last ranked element was omitted, the barcode dropped its last segment and took the color of its first segment from the alphabetically first ligand instead of the top-ranked one.

- Fixed bugs in type checks at runtime.

- Fixed bug in `wrappers.run_nichenet_cluster_de` where the down cutoff was positive.

- Fixed bug in `wrappers.run_nichenet_cluster_de` where the geneset argument was passed to `prediction.LigandActivityPredictor.get_weighted_ligand_target_links` instead of `geneset_oi`.

- Fixed bug in `wrappers.run_nichenet_cluster_de` where `geneset="up"` and `geneset="down"` both returned up- and downregulated genes. Fold changes are now computed as `receiver_affected` versus `receiver_reference`.

- Fixed bug in `model_construction.construct_model_from_source_weights` where tft and ltf matrices from `model_construction.construct_ligand_target_matrix` were swapped.

- Fixed bug in `model_construction.construct_ligand_target_matrix` where remove_direct_links argument did nothing.

- Fixed `model_construction.construct_ligand_target_matrix` with `secondary_targets=True`, which previously always raised a `ValueError`. The secondary-target scores are now computed as in NicheNetR: the quantile cutoff (`ltf_cutoff`) is applied only to the matrix used to infer secondary targets, and the primary ligand-target scores are left unclipped.

- Fixed `KeyError` in `wrappers.run_nichenet` with `get_prioritization_table=True` and `case_control=False`.

- Fixed `wrappers.run_nichenet` returning a `ValueError` object instead of raising it (after running the whole analysis) when `get_prioritization_table=True` and `sender_celltypes` is None; it's now raised before the analysis starts.

- Fixed bug in `wrappers.combine_weighted_ligand_target_links` that occurs when a ligand has no targets.

- Fixed `prediction.LigandActivityPredictor.get_weighted_ligand_target_links` returning sparse matrix rows instead of scores as the weights when the ligand-target matrix is sparse.

- Fixed an `IndexError` in `visualization.get_ligand_signaling_path` when a gene sorts after every gene with outgoing ligand-signaling links.

- Fixed swapped edge and node colors in `visualization.visualize_ligand_signaling_graph` (the legend now matches the edges; as documented and as in NicheNetR, ligand nodes use `sig_color` and target nodes `gr_color`); the default values of `sig_color` and `gr_color` were swapped accordingly, so with the default colors the graph looks the same and only the legend changes.

- Fixed bug in `ann_utils.subset_ann` where subsetting without specifying `layers` failed with newer anndata versions (≥ 0.12), which expose `X` as the layer `None`. This also fixes `metrics.group_metrics` when both `group_oi` and `group_ref` are given, and thereby `wrappers.generate_info_tables` with `case_control=True` and `wrappers.run_nichenet` with `get_prioritization_table=True` and `case_control=True`.

- Fixed support for dense (`numpy.ndarray`) layers: `metrics.group_metrics` crashed and `extraction.get_lfc_celltype` returned a single value instead of a list of log fold changes. `utils.subset_matrix` is now faster for sparse inputs, and `metrics.gene_expression_pct` no longer modifies its input matrix or counts explicitly stored zeros as expressed.

- Fixed `prioritization.get_avg_exp` raising a `TypeError` when `condition_oi` / `condition_col` weren't given (both default to None); giving only one of them raises a `ValueError`, as in NicheNetR. Passing `features` subset the genes before normalization, so library sizes were computed from the selected genes only (inflating the average expression and changing its relative values across cell types). Results now match Seurat's `AverageExpression`. `features` can now also be a generator.

- Fixed bugs in `visualization.create_radar_plot`: without `max_val` the plot was scaled to the largest second value of the series instead of the largest value (and failed for 1-D data), and a generator for `value_labels` failed. Also corrected the type of `data` to a sequence of sequences of floats or a 2-D `numpy.ndarray` (one row per plotted series).

- Fixed bug in `model_construction.construct_model_from_source_weights` where an empty ligand-signaling network (all ligand-receptor and signaling sources weighted 0) produced a transposed gene regulatory matrix with all genes as columns instead of a targets × ligands matrix. Such models now go through the regular construction path, where each ligand only reaches itself. With all source weights 0 it returns the dictionary of None values instead of a tuple containing it.

- Fixed ligand prediction evaluation for evaluation datasets with a ligand combination: `utils.is_ligand_active` never marked any ligand as active for a combination (it now marks each member, as in NicheNetR, and a combined "A-B" ligand), so these datasets were always dropped from the ligand prediction evaluation and from the corresponding optimization objectives. `evaluation.evaluate_single_importances_ligand_prediction` no longer raises an `IndexError` for a setting with a single test ligand (with `allow_nan=True`).

- Fixed bug in `parameter_optimization.choose_pareto_optimal_solution_normalized` where an objective without variance (the same value for every solution) led to a division by zero, so the first solution was always chosen. Such objectives are now not taken into account.

- Fixed bug in `network.Network.subset_sep` where calling it on a `network.WeightedNetwork` without `to` raised a `ValueError`.

- Fixed `network.Network.__contains__` (`(from, to) in network`): it raised a `KeyError` for an unknown "from" gene and never matched links of a `network.WeightedNetwork` without the exact weight. Membership is now based on (from, to) only and uses a set of (from, to) pairs that is built on the first membership check (much faster for repeated checks) and reset when the links change.

- Fixed `metrics.group_metrics` with `wilcoxon_limma=True`: it failed when `features` was given, and it ignored `min_pct` and `min_abs_lfc`. It now tests the same genes as the default Wilcoxon test; p-values are verified against limma's `rankSumTestWithCorrelation` (as used by Seurat's `FindMarkers(test.use = "wilcox_limma")`).

- Fixed the `min_pct` / `min_abs_lfc` prefilter of `metrics.group_metrics` (and therefore `prioritization.calculate_de`, `wrappers.get_geneset_oi`, `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de`): it only used the fraction of expressing cells in the group of interest, so genes lost in that group (e.g. strongly downregulated genes for `geneset="down"`) were never tested, and in one-vs-rest comparisons a gene passing the filter for one group was also reported for all other groups. The filter is now applied per comparison as in Seurat's `FindMarkers` (expressed in at least `min_pct` of the cells of either group and an absolute log fold change of at least `min_abs_lfc`); results are verified against Seurat. The output has a new column `pct_ref` (fraction of expressing cells in the reference cells).

- Fixed `metrics.group_metrics` and `extraction.get_lfc_celltype` failing when `features` is a generator; `get_lfc_celltype` raises a `TypeError` for a single str (it was split into its characters).

- Fixed `io.write_sparse_matrix` and `io.write_ligand_target_matrix` for matrices with a float type other than float64 (e.g. float32): the readers assume float64, so reading such a file raised a `ValueError` or returned wrong values. The data is now converted to float64 when it is written.

- Fixed `metrics.group_metrics` with `group_ref` but without `group_oi`: the log fold changes compared each group with `group_ref`, but the p-values compared it with all other cells, and `group_ref` itself was reported (compared with itself). P-values are now computed against `group_ref` and the reference group is no longer in the output. Also fixed an `IndexError` when no gene passes the `min_pct` / `min_abs_lfc` filters (an empty table is returned), and `group_oi` equal to `group_ref` now raises a `ValueError`.

- Fixed `metrics.calculate_prediction_evaluation_metrics` changing the global warning filters: after each call all warnings were reset to the "default" action (overriding filters set by the user, e.g. warnings as errors), and when an error was raised all warnings stayed silenced. Warnings are now only silenced during the call.

- Fixed `io.read_csc_matrix` and `io.read_csr_matrix` returning a matrix that was too small when its last rows (csc) or last columns (csr) contained only zeros; the shape is now taken from the stored row and column names. Fixed `io.write_sparse_matrix` for matrices with int64 indices (used by scipy for large matrices and after some operations), which could not be read back; the indices are now written as int32. `io.write_sparse_matrix` now raises a `ValueError` if the number of names doesn't match the shape of the matrix or if the matrix is too large for the file format.

- Fixed `io.write_network` and `io.write_weighted_network`, which failed for networks with fewer than 3 genes and used one byte per bit for the gene ids (e.g. 15 instead of 2 bytes for 25,000 genes). Files are now about 2-2.5 times smaller and remain readable by older versions; older files can still be read.

- Fixed the readers in `io` splitting names on any whitespace, which shifted the names of matrices or silently changed the links of networks when a name contained a space or tab. Names are now only separated by newlines, can contain any (UTF-8) character instead of only ASCII, and the writers raise a `ValueError` if a name contains a newline. Existing files can still be read.

- `io.write_ligand_target_matrix` now raises a `ValueError` if the number of names doesn't match the shape of the matrix, instead of writing a file that reads back with a different shape.

- Fixed `prediction.LigandActivityPredictor` warning about a row-major `numpy.ndarray` for matrices with a single row or column (e.g. a single ligand), which are also column-major.

- Fixed `utils.read_matrix_from_csv` with the default arguments, which only read csv files where all names are quoted (as written by R): unquoted files (e.g. written by pandas) silently gave wrong row names, column names and values. Without custom `extract_row_name` / `extract_col_name` the file is now read with `pandas.read_csv`, and "NA" or empty values become NaN instead of raising an error.

- Fixed `visualization.assign_ligands_to_celltype` for dense layers and sparse arrays (it only worked for sparse matrices). The threshold now uses the sample standard deviation (as `sd()` in NicheNetR), so fewer ligands may be assigned to a cell type than before.

- Fixed `visualization.marker_plot`: the size legend showed wrong values (it now shows the value represented by each marker size), all-zero sizes gave markers of size NaN (a division by zero), a large `max_marker_size` raised a `ZeroDivisionError` when `clabel` was given, an int `max_marker_size` was rejected, and the default colors changed between Python sessions. Marker sizes are now relative to the largest absolute value, so negative values no longer give markers larger than `max_marker_size`.

- Fixed `visualization.create_mushroom_plot` sorting the caller's dataframe and adding a "show" column to it, and failing when `top_n` exceeds the number of rows.

- Fixed `visualization.get_ligand_signaling_path` failing when there are no ligands of interest or a ligand has no regulators, and `minmax_scaling=True` giving NaN weights when all weights are equal (they become 0.75; the weights range from 0.75 to 1.75 as in NicheNetR, not to 1 as documented). It no longer turns off pandas' chained assignment warnings globally.

- Fixed `visualization.reorder_labels` failing on matrices with a constant row or column.

- Fixed `wrappers.create_ligand_activity_hist` failing with fewer than 30 ligands; the dashed line now marks the `top_n`-th ligand (new argument, default 30) and spans the full height of the plot.

- Fixed the circos plots in `wrappers` failing for cell types or genes containing "_" and for `opacity` given as a generator; the genes within a sector are now always in the same order. Corrected the documentation of `wrappers.create_ligand_links_circos_plot` (the receiving genes are read from the column named by `dest_name`).

- Fixed `prediction.assess_rf_class_probabilities` removing the genes that aren't in the model from the caller's `geneset` and `background_expressed_genes` sets, and failing when `ligands_oi` is a generator. Added a `random_state` argument (for the fold splits and the random forests) to make the results reproducible; the genes and a set of `ligands_oi` (the order of the random forest's features) are sorted, so with the same `random_state` the results are identical across Python processes.

- Fixed `prioritization.generate_prioritization_table` adding a "rank" column to the caller's `ligand_activities`.

- Fixed `utils.rank_genes_groups_to_dataframe` replacing scanpy's results in `ann.uns["rank_genes_groups"]` by the returned data frame (after which scanpy's functions on these results and a second call failed); `ann.uns` is no longer changed.

- `prioritization.generate_prioritization_table`, `utils.df_grouped_apply` and `ann_utils.subset_ann` no longer turn off pandas' chained assignment warnings globally. `ann_utils.subset_ann` keeps the categories of a categorical column in their original order (they were in a random order).

- Fixed `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de` failing when `sender_celltypes` is a generator or a single cell type name (str).

- Fixed `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de` failing when the ligand-receptor network contains ligands that aren't in the ligand-target matrix; these ligands are now left out with a warning.

- Fixed the prioritization table of `wrappers.run_nichenet` being based on the ligand activities of all potential ligands instead of the sender-focused ones (the ligands expressed by the sender cell types, as in NicheNetR), which changed the scaled activities and prioritization scores.

- Fixed `wrappers.generate_info_tables` (and therefore `wrappers.run_nichenet` with `get_prioritization_table=True`) always using the "data" and "counts" layers and overwriting `ann.uns["group_metrics"]`. It now has a `layer` argument (passed on by `wrappers.run_nichenet`) with the log-normalized data, from which the average expression is also computed (after expm1, as Seurat's `AverageExpression`; `prioritization.get_avg_exp` has a new `log_normalized` argument for this), so no counts layer is needed; `ann.uns` is no longer changed.

- Fixed `utils.subset_matrix` failing on an empty list of rows or columns. It raises an `IndexError` for a boolean mask that doesn't have the length of its axis (a shorter mask silently selected only the given rows) and a `TypeError` for indices that aren't integers or booleans.

- Fixed `evaluation.EvaluationData` with a custom `ligand_name` (`get_ligands` and `get_applicable_evaluation_datasets` always read the ligand from "from"), and `parameter_optimization.evaluate_model` and `evaluation.get_single_ligand_importances` with evaluation data that uses custom field names (they used the default names "name", "from" and "response"). `EvaluationData` has new read-only properties `key_name`, `ligand_name` and `de_genes_name`.

- Fixed `evaluation.get_single_ligand_importances` failing when `evaluation_data` or `all_ligands` is a generator (they were iterated twice). Corrected its documentation of the expected keys.

- Fixed `wilcoxon.wilcoxon_rank_sum_test_with_correlation` returning the lower and upper tail p-values in swapped order; they are now returned as documented and as limma's `rankSumTestWithCorrelation` ("less", "greater"). The upper tail is computed more precisely, so `metrics.group_metrics` with `wilcoxon_limma=True` matches limma more closely (it doesn't depend on the order).

- Fixed `wilcoxon.wilcoxon_rank_sum_test` (and `metrics.group_metrics`) ranking explicitly stored zeros of a sparse matrix above the implicit zeros, which gave wrong p-values. Explicit zeros are now removed from a copy of the matrix, with a warning.

- Fixed `gene_symbol.GeneInfo` giving no mouse-to-human conversions when created from a generator, and converting mouse symbols to "NA" (and "NA" to a human symbol) instead of None; missing symbols are now left out in both directions. Reading a gene info file with NA Entrez ids no longer fails, and looking up a mouse symbol (`info[symbol]`) or testing membership (`symbol in info`) no longer raises an `AttributeError`.

- Fixed `prediction.LigandActivityPredictor` silently accepting row and column names whose number doesn't match the shape of the ligand-target matrix or that contain duplicates (the names then pointed to wrong or missing rows/columns); it now raises a `ValueError`.

- Single genes (ligands, the ligand of evaluation data) and `val` of `ann_utils.subset_ann` now accept numpy integers (e.g. from a numpy array or DataFrame column), which are converted to `int`, and reject booleans (which were silently used as the gene ids 1 and 0).

- Fixed `evaluation.EvaluationData.get_applicable_evaluation_datasets` (and `parameter_optimization.evaluate_model`) failing with a `TypeError` on a combination of int gene ids; such a combination is matched to the model's column named by the tuple of its ids.

- `model_construction.construct_ligand_tf_matrix` now raises a `TypeError` when a ligand isn't an Iterable of genes; a string was split into its characters.

- `utils.ncycle` rejects an `n` that isn't an int with a clear `TypeError` (a bool was used as 0 or 1). It cycles through an iterator (e.g. a generator) `n` times instead of once, and checks its arguments when it's called instead of when it's iterated.

- Fixed `parameter_optimization.compute_evaluation_scores` with `ligands` as a generator: it's used twice (target and ligand prediction), the second time it was empty, which raised a `ValueError`. Fixed `ann_utils.subset_ann` with `layers` as a generator, which raised a `StopIteration`.

- Fixed `network.WeightedNetwork.get_all` including the link weights, and `to_dataframe` of `network.Network` and `network.WeightedNetwork` failing for an empty network. `to_dataframe` is ~4 times faster and its index now runs from 0 to the number of links.

- Fixed `ann_utils.subset_ann` failing with `subset_X=False` (the output now has no X, which saves subsetting it) and when `genes` is a generator.

- Fixed ligand combinations in `model_construction.construct_ligand_tf_matrix` (and `construct_ligand_target_matrix`) getting the same name as a single ligand: a combination with a member that isn't in the networks was named after the remaining member, and a combination of int gene ids after its first member. Combinations are now named after the requested members ("A-B" for gene symbols, the tuple of ids for int gene ids), two ligands with the same name raise a `ValueError`.

- Fixed `model_construction.construct_weighted_networks` accepting NaN source weights (they were dropped like a weight of 0); they now raise a `ValueError`.

- Fixed `normalization.relative_counts` (and therefore `log_normalize` and `prioritization.get_avg_exp`) turning cells without counts into NaN for dense data (with a divide-by-zero warning for all data); they now stay 0, as in Seurat and scanpy. The result now also has the same type as the input (it was always a `csr_matrix` for sparse input).

- Fixed `normalization.scale_quantile` (and `scale_quantile_adapted`) rejecting lists of numpy numbers (e.g. `list(arr)`) and lists of 1-dimensional arrays. Non-numeric data (bool, str, complex) now always raises a `ValueError`.

- Fixed `prioritization.generate_prioritization_table` failing with an `UnboundLocalError` when `lr_condition_de` is None but the `ligand_condition_specificity` or `receptor_condition_specificity` weight is nonzero; it now raises a `ValueError` that explains this, as NicheNetR.

- Fixed `parameter_optimization.compute_evaluation_scores` choosing a ligand importance metric with a NaN score (e.g. a negative mean `aupr_corrected`) as the best metric when it came first; NaN scores are now never chosen unless all scores are NaN. (NicheNetR selects no metric at all in this case, which makes the ligand prediction objectives NA.)

- Fixed `parameter_optimization.choose_pareto_optimal_solution` normalizing a numpy array of weights in place (changing the caller's array) and failing for an int array or a generator of weights.

- Fixed `normalization.scaling_zscore` with NaN values: a list became all 0 and a numpy array all NaN. NaN values are now ignored when computing the mean and standard deviation and stay NaN, as in NicheNetR (a pandas Series already behaved this way).

- Fixed `normalization.scale_quantile` (and `scale_quantile_adapted`) returning all NaN when the data contains a NaN value; the quantiles are now computed without the NaN values, which stay NaN, as in NicheNetR. In `prioritization.generate_prioritization_table`, a ligand with a NaN activity (e.g. a NaN pearson correlation) made the scaled activity and prioritization score NaN for every interaction; now only that ligand's interactions are NaN.

- Fixed `wrappers.run_nichenet` ignoring `condition_ref` for the gene set of interest: the receiver's condition of interest was compared with all other conditions instead of with the reference condition (as NicheNetR's `FindMarkers(ident.1 = condition_oi, ident.2 = condition_reference)`). This changes the results only with more than two conditions.

- Fixed `prediction.LigandActivityPredictor.predict_single_cell_ligand_activities` silently giving wrong activities when the number of row or column names doesn't match the shape of `expression_scaled` or a name occurs more than once (a name pointed to a wrong or missing row or column); it now raises a `ValueError`, and the error for a cell that isn't in `expression_scaled_rows` names that argument (it said the ligand-target matrix).

- Fixed unclear errors for edge cases: `evaluation.EvaluationData.to_dataframe` of empty evaluation data (a bare `StopIteration`; it now returns an empty data frame with the key, ligand and DE genes columns), `prediction.LigandActivityPredictor.get_weighted_ligand_target_links` with `n=0` (a numpy error; it now gives no targets, and a negative `n` raises a `ValueError`), `model_construction.construct_weighted_networks` with an empty dict of source weights (a zip error; it now gives empty networks, as weights of 0 do) and `extraction.average_expression` when none of the `keys` are values of the `groupby` column ("not enough values to unpack"; it now raises a `ValueError`, as for a missing `groupby` column when `keys` are given).

- Fixed `utils.df_grouped_apply` (used by `prioritization.generate_prioritization_table`) dropping the rows with a missing value (NaN) in the `groupby` column, or failing when the other values are strings; these rows now form a group of their own.

- `normalization.scaling_zscore` accepts any sequence of floats (e.g. a tuple), as `scaling_modified_zscore` does; only a list was accepted.

- Fixed `utils.ligand_activities_df` (and therefore `prioritization.generate_prioritization_table` with ligand activities as a dict or list) putting a ligand's values in the wrong columns when its metrics were in another order than those of the first ligand; the values are now matched by metric name, ligands with different metrics raise a `ValueError`, and no ligands give an empty data frame (it raised an unclear error).

- Dict subclasses (e.g. `collections.OrderedDict`) are accepted wherever a dict is accepted; they were rejected (or iterated as an Iterable): `evaluation.EvaluationData`, `utils.ligand_activities_df`, `utils.combine_dicts`, `prioritization.generate_prioritization_table` (`ligand_activities`, `prioritizing_weights`), `model_construction.construct_weighted_networks`, `construct_model_from_source_weights` and `parameter_optimization.construct_and_evaluate` (`source_weights`), `model_construction.construct_ligand_tf_matrix`, `construct_tf_target_matrix` and `construct_ligand_target_matrix` (`weighted_networks`), `parameter_optimization.compute_evaluation_scores` (`eval_res`, `objective_fs`), `prediction.LigandActivityPredictor.evaluate_target_prediction` (`response`), `gene_symbol.GeneAliasInfo`, `visualization.create_barcode_plot` and the circos plots in `wrappers` (`colors`).

- `visualization.marker_plot` accepts `labels` as any Iterable of str (annotated as `Sequence[str]`, documented as Iterable), also a generator without `c` (it raised a zip error); a single str raises a `TypeError`.

- `wilcoxon.wilcoxon_rank_sum_test` and `metrics.group_metrics` (and so `prioritization.calculate_de`) leave out cells without a value (NaN) in the `groupby` column, with a warning (for `group_metrics` only without `group_ref`; with `group_ref` they aren't used anyway). `wilcoxon_rank_sum_test` raised a `KeyError` or, when those cells only had zeros, returned wrong p-values (they were counted in the number of cells but in no group); `group_metrics` raised a `TypeError`.

- `visualization.create_mushroom_plot` with `use_absolute_rank=True` sorts the interactions by `prioritization_rank`, as with `use_absolute_rank=False`; it showed the first `max_rows` interactions in the order of `df`, so with a table that isn't sorted by rank the top-ranked interactions could be left out.

- Orders that changed between Python processes (they came from iterating a set) are reproducible; the results are the same: the ligands (columns) of `model_construction.construct_model_from_source_weights` without `ligands` and the groups of `extraction.average_expression` without `keys` are in the order of first appearance, the groups of `prioritization.get_avg_exp` too, the columns of `evaluation.EvaluationData.to_dataframe` in the order of the fields, the keys of `utils.combine_dicts` (and so the order of tied ligands in the activity heatmap) in the order of `dict1`, and the ligands of `visualization.assign_ligands_to_celltype` in the order of `ligands`. A set is sorted: `features` of `prioritization.get_avg_exp` (the row order), `potential_ligands` of `prediction.LigandActivityPredictor.predict_ligand_activities` and `predict_single_cell_ligand_activities` and `all_ligands` of `evaluation.get_single_ligand_importances` (the order of the ligands in the output, which decides the order of tied ligands when they're sorted by activity). `average_expression` with `keys` keeps the order of `keys`.

- `gene_symbol.GeneAliasInfo` created from a dict keeps a copy of it; `add` added the new aliases to the caller's dict.

- Fixed `visualization.get_ligand_signaling_path` choosing the path with a link that occurs more than once in `lr_sig` by the sum of the costs (1 / weight) of its copies, so a duplicated link was less likely to be on the path; the weights of a duplicated link are now summed before the path search, as in the returned signaling network. Networks made by `model_construction.construct_weighted_networks` have no duplicated links.

## [2.0.1] - 2026-12-10

### Changed

- Faster evaluation of ligand-target matrices, with the same results: `parameter_optimization.evaluate_model` (and so `parameter_optimization.construct_and_evaluate`) is about 12 times faster, `evaluation.get_single_ligand_importances` about 13 times (measured on a NicheNet v2 training file). The genes of a dataset's response are matched to the ligand-target matrix once for all ligands instead of once per ligand, and `metrics.calculate_aupr`, `metrics.calculate_auroc` and `metrics.calculate_evaluation_metrics` compute the precision-recall and ROC curves themselves, once for AUPR, corrected AUPR and AUROC together, instead of with scikit-learn's `precision_recall_curve` and `roc_curve`. The values, the inputs that raise a `ValueError` and the NaN for an undefined AUROC are the same as with scikit-learn.

- Faster model construction, with the same results: the genes of the networks are mapped to matrix rows and columns with vectorized pandas operations instead of a Python lookup per link (`model_construction.construct_ligand_tf_matrix`, `construct_tf_target_matrix`, and `remove_direct_links` and `split_direct` of `construct_ligand_target_matrix`). `construct_tf_target_matrix` is about 8 times faster, `construct_model_from_source_weights` about 1.2 times on the NicheNet v2 networks (1.3 times with gene symbols), `construct_ligand_target_matrix` with `remove_direct_links` about 4 times, with `algorithm="SPL"` 4 times and with `algorithm="direct"` 10 times.

### Fixed

- `extraction.average_expression` raises a `TypeError` when `norm_f` doesn't return a `nichenet_matrix`, instead of an unclear error (or a wrong result) during averaging. In the same way, `metrics.log_fold_change` (and so `metrics.group_metrics` and the wrappers with `lfc_denormalize`) raises a `TypeError` when `denormalize` doesn't return a `nichenet_matrix`.

## [2.0.2] - 2026-12-16

### Changed

- The docstring of `LigandActivityPredictor.matrix_density` documents the result for an empty ligand-target matrix (0 rows or 0 columns): nan, with a `RuntimeWarning` from numpy, as before.

- Corrected docstrings and error messages, the behaviour is the same:
    - `model_construction.construct_model_from_source_weights`: `ltf_cutoff` has no default (0.99 is the default of `construct_ligand_target_matrix`), and the model is always constructed with PPR (`damping_factor` and `ppr_implementation` mentioned an `algorithm` parameter that doesn't exist);
    - `model_construction.construct_tf_target_matrix`: `standalone_output` keeps only the rows of the regulators (it described the ligand-tf matrix);
    - `parameter_optimization.compute_evaluation_scores`: the summary (it said "Construct and evaluate the ligand-target matrix") and the `ValueError` and `KeyError` it raises;
    - `prediction.LigandActivityPredictor.predict_single_cell_ligand_activities` returns a `pandas.DataFrame` (it said a dict);
    - `wrappers.create_ligand_receptor_links_prioritization_circos_plot`: the keys of `colors` are the sender and receiver cell types (it said ligands, with 'General' and 'target'); the `TypeError` of `colors` in this function and in `create_ligand_links_circos_plot` says `dict[str, str]` instead of `dict[gene_t, str]`;
    - `model_construction.apply_hub_correction`: a typo in the `TypeError` of `df`.

- `model_construction.construct_ligand_tf_matrix` with `algorithm="SPL"` computes the link costs (1 / weight) with pandas instead of a Python loop, with the same results. A ligand-signaling link with weight 0, which only a network made by hand can contain (`construct_weighted_networks` drops sources with weight 0), counts as no link, as for `algorithm="PPR"`, instead of raising a `ZeroDivisionError`.

- Removed checks that could never fail, with the exceptions they documented: the ligand-target matrix shape being None in `LigandActivityPredictor` (`get_col` documented a `ValueError` for it) and `visualization.prepare_ligand_target_visualization`, the data shape being None in `metrics.log_fold_change`, and `ann_utils.subset_ann` returning None in `extraction.get_lfc_celltype` and `metrics.group_metrics` (both documented a `RuntimeError` for it). Also removed the unused circle frame of the radar plot.

### Fixed

- `io.read_ligand_target_matrix`, `io.read_csc_matrix` and `io.read_csr_matrix` return writeable arrays. They were read-only, so changing a matrix read from a file failed, e.g. `LigandActivityPredictor.replace_zero_col_by_noisy_scores` raised `ValueError: assignment destination is read-only`. A truncated file raises a `ValueError` that says so, instead of an unclear numpy error.

- The io writers (`io.write_ligand_target_matrix`, `io.write_sparse_matrix`, `io.write_network`, `io.write_weighted_network`) raise a `ValueError` for a single empty name, e.g. a matrix with one row named `""`: it was stored as 0 bytes and read back as no names, so the matrix lost its row. An empty name among other names is still written and read back.

- `utils.read_matrix_from_csv` with only one of `extract_row_name` and `extract_col_name` given reads unquoted names correctly. The default for the other one matched across commas: an unquoted row name took all fields but the last (`g1,1,2` became row `g1,1` with one value), and unquoted column names became a single name (`a,b,c`), without an error. The defaults now take the first field as the row name and the other header fields as the column names, quoted (may contain commas) or unquoted. A row with a different number of values than there are column names raises a `ValueError`.

- `LigandActivityPredictor.get_col` with a negative index counts from the last column, as for a list, for every matrix type. For a sparse ligand-target matrix it returned a wrong column without an error (e.g. all zeros for `-1`). An index below minus the number of columns raises the same `IndexError` as an index that is too large.

- `wilcoxon.wilcoxon_rank_sum_test_with_correlation` returns 1 for both tails when all statistics are tied, as limma's `rankSumTestWithCorrelation`. It skipped the tie adjustment in that case and returned a value somewhat above 0.5 for each tail (e.g. 0.61 for 5 values). The p-values of `metrics.group_metrics` with `wilcoxon_limma` don't change: they were already 1 for such genes.

- `LigandActivityPredictor.matrix_density` doesn't count explicitly stored zeros of a sparse ligand-target matrix as non-zero elements. As in `wilcoxon.wilcoxon_rank_sum_test`, `LigandActivityPredictor` removes explicitly stored zeros of a sparse ligand-target matrix from a copy, with a warning (the caller's matrix is not changed). A CSR matrix with many stored zeros was converted to a dense array instead of a CSC matrix, and a CSC matrix with many stored zeros gave a warning about its density. Predictions don't change.

- `LigandActivityPredictor.gene_presence` and `LigandActivityPredictor.ligand_presence` return the ratio of the distinct names that are present: a name that occurred more than once lowered the ratio (e.g. `["g1", "g1"]` with `g1` in the model gave 0.5 instead of 1). Empty input raises a `ValueError` instead of a `ZeroDivisionError`. A single `str` (which was split into its characters, e.g. ratio 0 for a ligand that is in the model) or an object that is not a `Collection` raises a `TypeError`.

- `model_construction.construct_model_from_source_weights` checks its arguments before it returns the dictionary of None values for source weights that are all 0: invalid weights that sum to 0 (e.g. 0.5 and -0.5) or a network that isn't a `pandas.DataFrame` raise the documented `ValueError` or `TypeError` instead of returning that dictionary. The dictionary leaves out the keys that `return_all_matrices` and `return_weighted_networks` leave out of a model (it always had all four keys).

- `LigandActivityPredictor` converts a `scipy.sparse.csr_array` to a `csc_array` (a `csr_matrix` to a `csc_matrix`, as before). A `csr_array` became a `csc_matrix`, which behaves differently, e.g. `*` is a matrix product for a sparse matrix and element-wise for a sparse array. This was the case for a model read with `io.read_csr_matrix`, which returns a `csr_array` by default.

- `LigandActivityPredictor.replace_zero_col_by_noisy_scores` gives a sparse ligand-target matrix the same noise as a dense one for the same seed. With more than one all-zero column, the sparse case assigned the random values column by column and the dense case row by row, so the noise (and the scores of ligands without targets) differed between the matrix types. Results for a dense matrix, as in `parameter_optimization.evaluate_model`, don't change; results for a sparse matrix with a seed and more than one all-zero column do.

- `visualization.visualize_ligand_signaling_graph` draws a link that is in both `tf_signaling` and `tf_regulatory` twice, in each color (one edge curved), as NicheNetR does. Such a link was drawn once, in the gene regulatory color with the gene regulatory weight, so the plot hid that it is a ligand-signaling link. The weights of duplicate links within a dataframe are summed, as in `visualization.get_ligand_signaling_path`: the edge had the weight of the last duplicate (NicheNetR draws an edge for each duplicate).

- `visualization.create_barcode_plot` raises a `ValueError` when `ligand_activities_focused` contains ligands that aren't in `ligand_activities_agnostic`. Such a ligand was drawn in the focused column without a line or a legend entry, added a segment to the barcode, which shows the agnostic ranking, and turned the rank labels into floats (`1.0` instead of `1`).

- `visualization.marker_plot` shows the values of a numpy float array `c` with 2 decimals in the color legend, as for a list of floats. They were shown with all their digits (e.g. `0.123456789` instead of `0.12`).

## [2.0.3] - 2026-12-17

### Fixed

- The wheels of 2.0.0, 2.0.1 and 2.0.2 on PyPI contain no code: `pip install nichenetpy` succeeds, but `import nichenetpy` raises `ModuleNotFoundError`. The sdist moved the package from `src/nichenetpy` to `nichenetpy`, and the wheel, which is built from the sdist, only looked for `src/nichenetpy`. The sdist keeps the `src` layout now. The build check in CI installs the wheel in a fresh environment and imports every module.

## [2.1.0] - 2026-12-21

### Added

- File names can be given as an `os.PathLike` (e.g. a `pathlib.Path`) as well as a str: the `filename` of the read and write functions of `io` (`read_ligand_target_matrix`, `write_ligand_target_matrix`, `read_csc_matrix`, `read_csr_matrix`, `write_sparse_matrix`, `read_network`, `write_network`, `read_weighted_network`, `write_weighted_network`), of `utils` (`read_list_from_csv`, `read_matrix_from_csv`, `read_csv_rows`, `read_csv_cols`, `read_network_file`) and of `network.Network`, `network.LigandReceptorNetwork` and `network.WeightedNetwork`, and the file name `arg` of `gene_symbol.GeneAliasInfo` and `gene_symbol.GeneInfo`. `utils.read_network_file` checks the type of `filename` (it failed inside `os.path`).

- `typing.validate_matrix_type` has an optional argument `name`: the name of the matrix in the message when its elements aren't bool, int or float.

- `visualization.prepare_ligand_receptor_visualization` and `wrappers.create_prior_interaction_potential_heatmap` have an optional argument `clustering`: `"binary"` orders the ligands and receptors as NicheNetR's `prepare_ligand_receptor_visualization`, by Ward clustering on the binary distance (whether there is a link); where the clustering has ties, R and scipy can order some rows or columns differently (see the Notes of `prepare_ligand_receptor_visualization`). The default, `"correlation"`, keeps the order of earlier versions (Ward clustering on the correlation of the weights). They also have the optional arguments `order_hclust` and `ligand_ranking`, like NicheNetR's `order_hclust` and `best_upstream_ligands`: `order_hclust` (`"both"`, the default, `"ligands"`, `"receptors"` or `"none"`) says which axes are clustered. The receptors that aren't clustered are sorted. The ligands that aren't clustered are in the reverse order of `ligand_ranking`, so the best ligand is at the top of the heatmap, or sorted without a ranking.

### Changed

- The minimum version of scikit-learn is 1.6 (it was 1.5.2): the newest versions of umap-learn and pynndescent, which scanpy installs, need it, so 1.5.2 couldn't be tested.

- Ligand-target matrix files written by `io.write_ligand_target_matrix` start with a header that stores whether the values are column-major or row-major, as sparse matrix files do since 2.0.0. `io.read_ligand_target_matrix` takes the layout from the file: its `column_major` defaults to None (from the file; column-major for a file without a header, as before), and a `column_major` that contradicts the file raises a `ValueError` (it silently returned a scrambled matrix). Files without a header (written before 2.1.0) can still be read, but versions before 2.1.0 can't read the new files. A sparse matrix file read with `read_ligand_target_matrix`, or a ligand-target matrix file read with `read_csc_matrix` or `read_csr_matrix`, raises a `ValueError` that names the right reader (the result was a wrong matrix or a numpy error). A matrix file with a header, version or format this version doesn't know raises a `ValueError` saying it was probably written by a newer version of NicheNetPy.

- Faster `prioritization.generate_prioritization_table` (and so `wrappers.run_nichenet` with `get_prioritization_table=True`), about 5 times for 12 cell types and 6,000 ligand-receptor links: the cell type specificity of the ligands and receptors is scaled for all genes at once instead of gene by gene. The results are unchanged, except for float32 average expressions (e.g. from `prioritization.get_avg_exp` with a float32 layer): `scaled_avg_exprs_ligand` and `scaled_avg_exprs_receptor` are computed in float64 (they were float32), which changes them by up to about 1e-7 and so `prioritization_score` in its last digits; ties in `prioritization_rank` can then be broken differently.

- Two internal checks that can't fail are removed: the length checks of the trapezoid rule behind the AUPR (`metrics.calculate_aupr`, `metrics.calculate_evaluation_metrics`) and the `TypeError` around the conversion of the matrix to a sparse matrix in `wilcoxon.wilcoxon_rank_sum_test`.

- `model_construction.construct_ligand_tf_matrix`: the second check of `algorithm` is removed, because the first one already rejects every other value.

- `ann_utils.prepare_ann`: the docstring listed an `AnnError`, which the function doesn't raise, and the check for missing `var_names` is removed, because an AnnData object always has them. The docstring says what the function does.

- Docstrings list the errors the functions raise: the `ValueError` of `metrics.calculate_aupr`, `metrics.calculate_auroc`, `network.WeightedNetwork` and `prioritization.process_table_to_ic`, the `TypeError` of `metrics.precision_at_k`, `metrics.average_precision_at_k`, `metrics.ndcg_at_k`, `normalization.log_normalize` and `evaluation.EvaluationData.get_applicable_evaluation_datasets`, and the `KeyError` of `network.Network.mapping_iter`. `network.Network.__getitem__`, `gene_symbol.GeneAliasInfo.__getitem__` and `evaluation.EvaluationData.__setitem__` have a docstring.

- Internal code that never ran is removed: the `direction` argument of the private function behind `metrics.gene_expression_pct`, and the handling of a `NoTrueSamplesError` in `parameter_optimization.evaluate_model` (every setting has an active ligand among the tested ligands, so the error can't occur).

- The docstrings document existing behaviour: `parameter_optimization.evaluate_model` returns a `performances_target_prediction` without rows and a `performances_ligand_prediction` of None when none of the evaluation data is applicable, and `parameter_optimization.construct_and_evaluate` returns the empty model (all values None) and scores of 0 also when the constructed ligand-target matrix is all 0 (e.g. all gene regulatory sources have weight 0).

### Fixed

- The minimum version of scipy is 1.16 (it was 1.14.1): with an older scipy, `nichenetpy.io`, `model_construction`, `utils` and `visualization` couldn't be imported on Python 3.12 and 3.13 (a `TypeError`: the type hints of their functions use `csr_matrix[...]` and the other sparse types, which scipy supports from 1.16).

- `parameter_optimization.compute_evaluation_scores` returns scores of 0 when `performances_target_prediction` has no rows (no setting could be evaluated, e.g. none of the evaluation data is applicable), as for a model that can't predict anything. It raised a `KeyError` for the first metric (selecting the settings of a ligand in an empty data frame selected columns instead of rows). The docstring documents that the ligand prediction scores are 0 when `performances_ligand_prediction` is None.

- Some `TypeError` messages named the wrong argument or didn't say what was expected: `visualization.visualize_ligand_signaling_graph` named `font_size` instead of `label_size`, `parameter_optimization.evaluate_model` named `settings` instead of `evaluation_data`, and `evaluation.EvaluationData` named `key` and `val` for a dict `obj` whose keys aren't str or whose values aren't dicts (it names the key and the data element now). `visualization.create_radar_plot` accepts a tuple or a list for `figsize`, its message and docstring said only a tuple. `utils.ncycle` showed the value of `it` instead of its type.

- The `TypeError` messages of `io.write_ligand_target_matrix`, `io.write_sparse_matrix`, `io.write_network`, `io.write_weighted_network` and `utils.subset_matrix` follow the "<argument> should have type ..., was ..." form of the other messages; a name that isn't a gene symbol (str) is reported with the argument it comes from (`row_names`, `col_names`, `predictor.row_names`, `predictor.col_names` or `mapping`).

- Arguments documented as `str` accept a numpy str as well (e.g. an element of a numpy array of cell types): the checks used `type(x) is str`, which a numpy str (a subclass of str) fails. As a result `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de` failed with a numpy array of `sender_celltypes` (documented as an Iterable of str), and with a numpy str for `receiver`, `condition_col`, `condition_oi` or `condition_ref`.

- Arguments documented as `int` accept a numpy integer (e.g. an element of a numpy array or a DataFrame column) with the same result as the Python int, and still reject a bool and a numpy bool: the checks used `type(x) is int`, which a numpy integer fails. This concerns `k` of `metrics.precision_at_k`, `metrics.average_precision_at_k`, `metrics.dcg_at_k` and `metrics.ndcg_at_k`, `n_output_networks` of `model_construction.construct_weighted_networks`, `index` of `LigandActivityPredictor.get_col`, `n` of `LigandActivityPredictor.get_weighted_ligand_target_links` and `utils.ncycle`, `folds`, `ntrees` and `random_state` of `prediction.assess_rf_class_probabilities`, `top_n_regulators` of `visualization.get_ligand_signaling_path`, `node_size`, `arrow_size`, `label_size` and `seed` of `visualization.visualize_ligand_signaling_graph`, `max_ligands` of `visualization.create_barcode_plot`, `top_n` and `max_rows` of `visualization.create_mushroom_plot`, `num_ticks_x` and `num_ticks_y` of `visualization.marker_plot`, `top_n` of `wrappers.create_ligand_activity_hist`, and `ligands_top_n` and `targets_top_n` of `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de`.

- `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de` check all their arguments before the analysis starts. Several arguments were only checked by the functions they're passed to, so a wrong value gave a message with another name (e.g. `celltype` for `receiver`, `pct` for `expression_pct`, `groupby` for `condition_col`), an `AttributeError` (`predictor`, `lr_network`) or a bare `KeyError` (`condition_col`, `target_evaluation_metric`), or was accepted (e.g. `get_ltl=7`). An `expression_pct` outside [0, 1], an unknown `target_evaluation_metric` and a negative `ligands_top_n` or `targets_top_n` raise a `ValueError` (a negative `ligands_top_n` dropped ligands from the end of the ranking without an error, e.g. -1 kept all but the last ligand; a negative `targets_top_n` was rejected as `n` after the analysis had run). `extraction.get_lfc_celltype` checks the type of `condition_ref` as well.

- `utils.subset_matrix` checks the type of `mat` first. Without `rows` and `cols` it returned any object unchecked, and an object without a shape (e.g. a list) raised an `AttributeError` instead of the documented `TypeError`.

- `io.write_ligand_target_matrix` checks the type of `filename`, as the other io functions do. `open()` takes an int as the descriptor of an open file, so an int filename wrote the matrix into that file and closed it.

- `metrics.calculate_evaluation_metrics` raises a `ValueError` for a metric name that isn't one of the supported metrics, also with `allow_nan`. It raised a bare `KeyError` during the computation.

- `metrics.dcg_at_k` checks the type of `k`, as the other metrics at k do (`k=1.0` failed with a slicing error, `k=True` was taken as 1). `metrics.precision_at_k`, `metrics.average_precision_at_k`, `metrics.dcg_at_k` and `metrics.ndcg_at_k` raise a `ValueError` for a negative `k` (the index of the last position in the top, 0 is the top 1): it sliced from the end of the ranking, which gave wrong values without an error (e.g. a negative precision, or for 4 genes `k=-3` the result of `k=1`), NaN or a `ZeroDivisionError`. The docstring of `metrics.precision_at_k` says that positions after the end of the ranking count as false, and `metrics.average_precision_at_k` returns the average precision (its docstring said the precision). `normalization.scaling_modified_zscore` rejects a str with a `TypeError`, as `scaling_zscore` does; it failed inside numpy.

- `network.Network`, `network.LigandReceptorNetwork` and `network.WeightedNetwork` check the links of `mapping`. A dataframe without the required columns raised a bare `KeyError`, and links that weren't tuples of the right length or weights that weren't numbers were accepted and failed later, e.g. when writing or plotting the network (`ValueError`, or `TypeError` for a link that isn't a tuple or a weight that isn't a float, bools included; in a dataframe also a complex weight column or a missing weight (`pd.NA`) in a nullable column).

- Matrices (`ann.X`, layers and matrix arguments) with elements that aren't bool, int or float, e.g. str, object or complex, raise a `TypeError` that names the matrix. They passed the type check: a str layer gave wrong results in `extraction.get_expressed_genes` (every value counted as expressed), other functions failed with numpy or scipy errors, e.g. `wilcoxon.wilcoxon_rank_sum_test`, `extraction.average_expression` and `normalization.log_normalize`. `ann_utils.subset_ann` (and so `extraction.get_lfc_celltype`) names the layer or `ann.X` in its `TypeError` instead of `mat`.

- `metrics.calculate_auroc` returns NaN with an `UndefinedMetricWarning` for an empty response and prediction, as it does when there are no positives or no negatives, and as `metrics.calculate_aupr` does. It raised an `IndexError`.

- Arguments documented as `float` reject a `bool` and a complex number with a `TypeError`. The checks accepted any number, so e.g. `pct=True` was taken as 1 and a complex number failed later with an unclear error.

- `wilcoxon.wilcoxon_rank_sum_test` returns a float p-value of 1 for a gene with the same value in every cell (e.g. 0 everywhere) and for a group that contains every cell. It returned the int 1, so the lists of p-values mixed ints and floats, and with a single group the dataframe had an int column. The docstring documents this p-value of 1 (as limma's `rankSumTestWithCorrelation`; `scipy.stats.mannwhitneyu` gives NaN there).

## [2.2.0] - 2026-12-30

### Added

- An argument for the function that undoes the log of the data, with expm1 (for natural-log data) as the default: `denormalize` of `extraction.get_lfc_celltype`, `prioritization.get_avg_exp` (used with `log_normalized=True`) and `wrappers.generate_info_tables` (for the differential expression, the condition specificity and the average expression), and `lfc_denormalize` of `prioritization.calculate_de`. They always used expm1, so data with another log (e.g. log2, with `lambda x: 2**x - 1`) gave wrong log fold changes and average expression. With the default the results don't change and match NicheNetR, which assumes natural-log data (Seurat; NicheNetR can change this for the log fold changes, but not for the average expression). The log fold changes that scanpy computes (`use_scanpy=True`, `scanpy_lfc=True`) don't use it.

- `visualization.assign_ligands_to_celltype` has a `denormalize` argument: the function that undoes the log of the layer before the expression is averaged, or None to average the layer as it is. The default, `"auto"`, keeps the behaviour of NicheNetR and of before: expm1 for the layer "data" (Seurat's log-normalized slot) and the values as they are for any other layer. AnnData layer names are free, so log data in another layer (e.g. "logcounts") was averaged in log space, which can assign a ligand differently (e.g. "General" instead of the cell type); pass `numpy.expm1` (or the inverse of another log) for such a layer.

### Fixed

- Docstrings that didn't match the code: `prioritization.generate_prioritization_table` named the columns `p_val_adapted_*` and `scaled_p_val_adapted_*` (NicheNetR's names), the columns are `pval_adapted_*` and `scaled_pval_adapted_*`; `wrappers.normalize_single_cell_ligand_activities` described columns cell, ligand and pearson, it returns the per-cell normalized aupr with the cells as index and the ligands as columns; `network.Network`, `network.LigandReceptorNetwork` and `network.WeightedNetwork` listed an attribute `mapping`, the attribute is `_mapping`. `visualization.prepare_ligand_receptor_visualization` and `wrappers.create_prior_interaction_potential_heatmap` say that a link that occurs more than once in `ligand_receptor_links` gets its last weight, as in `network.WeightedNetwork.to_dataframe`; `visualization.prepare_ligand_receptor_visualization` says that `clustering="binary"` counts a link with weight 0 as no link.

- Ligands with a NaN activity (e.g. the pearson correlation of a ligand whose ligand-target column is constant on the background genes) are ranked last. The sort compared the NaN with the other activities, which left the ligands around it out of order, so `best_upstream_ligands` (and `best_upstream_ligands_focused`) of `wrappers.run_nichenet` and `wrappers.run_nichenet_cluster_de` could contain the wrong ligands (e.g. the activities -0.26, NaN, -0.18 gave the order -0.26, NaN, -0.18). This also concerns `ligand_activities_sorted` and `ligand_activities_sorted_focused` of `wrappers.run_nichenet`, the order of the rows of `wrappers.create_lfc_heatmap` and the ranks of `visualization.create_barcode_plot`.

- A response of -1/1 (-1 for false, as the docstrings of `metrics.calculate_aupr` and `metrics.calculate_auroc` allow) gives the same metrics as the same response as 0/1. The true samples were counted as the sum of the response, which is only right for 0/1: `metrics.calculate_aupr` returned NaN (with the "no true samples" warning) for a -1/1 response whose sum is 0 and 0.5 for one without true samples, and `metrics.calculate_evaluation_metrics` (and so `LigandActivityPredictor.evaluate_target_prediction`, `evaluation.get_single_ligand_importances` and `parameter_optimization.evaluate_model` with -1/1 responses in the evaluation data) raised a `NoTrueSamplesError` for such a response or gave a wrong `aupr_corrected` (the prevalence counted -1) and `map`. `evaluation.EvaluationData.get_applicable_evaluation_datasets` took a gene with -1 as a true target. 0/1 and bool responses give the same results as before. `metrics.calculate_aupr` now rejects a response of str and a response and prediction of different lengths with a `ValueError`, as `metrics.calculate_auroc` does (a str response raised a `TypeError`; an empty response with a non-empty prediction returned NaN).

- `extraction.get_lfc_celltype` raises a `ValueError` when `condition_oi` or `condition_ref` has no cells of the cell type (e.g. a cell type that only occurs in one condition, or a misspelled condition), when `condition_ref` is `condition_oi`, and when `condition_col` isn't a column of `obs`. It returned infinite log fold changes (-inf without cells of `condition_ref`, inf without cells of `condition_oi`, NaN without either, with only numpy's divide-by-zero warning), log fold changes of 0 for the same condition twice, and a bare `KeyError` for an unknown column; with `scanpy_lfc=True` the error came from scanpy. `wrappers.run_nichenet` with `get_lfc=True` checks this for every cell type of `sender_celltypes` before the analysis starts: the infinite log fold changes ended up in `lfcs`, which `wrappers.create_lfc_heatmap` draws in the most extreme colour. `wrappers.run_nichenet` also checks the types of `ann` and `celltype_col` before the analysis starts.

- `gene_symbol.GeneAliasInfo.alias_to_symbol` returns unique names for unique input names, as intended: genes that would get the same symbol keep their original names, but a kept name could be the new symbol of another gene (an alias that is another gene's symbol but maps to a third one), e.g. the aliases A -> B, B -> C and D -> C gave B, B, D for A, B, D (and duplicate `var_names` for an AnnData object). The names are now restored until no duplicates are left (A, B, D). This only concerns alias tables that don't map every symbol to itself: NicheNet's mouse and human alias tables do, and give the same results as before. The docstring says that the result only has duplicate names where the input has them.

- The readers of `io` raise a `ValueError` saying the file is truncated for every file that ends too early (e.g. an interrupted download or a full disk while writing). Only a cut in the values of a matrix was detected: `io.read_network` and `io.read_weighted_network` returned a network without its last links, or with a wrong last link (the missing bytes of a gene id were read as 0), or failed with a `struct.error`; `io.read_ligand_target_matrix` returned an empty matrix or a matrix without columns for a file cut before its values (an empty file gave a 0 x 0 matrix), or said a file cut in its header was written by a newer version; `io.read_csc_matrix` and `io.read_csr_matrix` raised errors of scipy. A length in the file larger than the rest of the file is rejected before it is allocated. `io.read_ligand_target_matrix` raises a `ValueError` when the number of values doesn't match the number of row and column names (numpy's reshape error).

- `evaluation.get_single_ligand_importances` and `parameter_optimization.evaluate_model` list all the errors they raise: the `ValueError` for an unknown metric name and the `NotInModelError` for a ligand that isn't in the ligand-target matrix (both), and the `NoTrueSamplesError` for a setting without true targets in the ligand-target matrix (`get_single_ligand_importances`).

- `extraction.average_expression` and `prioritization.get_avg_exp` leave out cells without a group (NaN in the `groupby` or `celltype_col` column). The missing value was taken as a group without cells: `average_expression` returned a column of NaN for it (with numpy's "Mean of empty slice" warning) and `get_avg_exp` rows of NaN, which also ended up in `sender_receiver_info` of `wrappers.generate_info_tables` as a NaN sender and receiver. The prioritization table of `prioritization.generate_prioritization_table` doesn't change: the NaN rows didn't change the scaled expression of the other cell types and were dropped by its merges.

- `model_construction.construct_ligand_target_matrix` and `model_construction.construct_ligand_tf_matrix` raise a `ValueError` when `weighted_networks` doesn't contain "lr_sig" and "gr", e.g. for the three networks of `model_construction.construct_weighted_networks` with `n_output_networks=3` (a bare `KeyError`). Their docstrings said they accept the output of `construct_weighted_networks`; they say now that they need the two networks it returns with `n_output_networks=2` (the default).

- `gene_symbol.GeneAliasInfo` reads a missing value in an alias file as missing. A missing entrez id (NA or empty, as NicheNetR writes it for unknown aliases) raised an `IndexError`; it's now None, as the docstring of `GeneAliasInfo.__getitem__` says. A missing symbol or alias (an unquoted NA, as R's `write.csv` writes it) was read as the name "NA"; the row is now left out, as `gene_symbol.GeneInfo` does. NicheNet's human alias table has one such row ("XK",7504,NA), so a gene named "NA" was converted to XK; NicheNetR leaves it unchanged. Blank lines are skipped, and any other line that isn't a row of symbol, entrez and alias raises a `ValueError` naming the line (an `IndexError`). NicheNet's mouse alias table gives the same results as before.

- Duplicate `var_names` (a gene name that occurs more than once, which AnnData allows with a warning): `ann_utils.subset_ann` with `genes` failed with pandas' "cannot reindex on an axis with duplicate labels", also for genes that occur once; it now selects them. `metrics.group_metrics`, which returns a row per gene name, gave several rows with mixed values of the copies for a duplicated gene (and with `features` used the last copy); `wilcoxon.wilcoxon_rank_sum_test` with `genes` used the last copy. A gene whose name occurs more than once can't be selected: these functions (and `group_metrics` without `features`, which uses every gene) raise a `ValueError` naming the genes, e.g. `ann.var_names_make_unique()` makes them unique. Results for unique `var_names` don't change.

- `utils.read_network_file` reads csv files with `pandas.read_csv` (every value as a str, as before), which is 7 to 20 times faster for NicheNet's networks (e.g. 12.5 s to 1.7 s and 15.1 s to 0.7 s for `lr_sig_mouse.csv` with two pandas versions) and gives the same networks. A trailing blank line or a file with only a header raised a `ValueError` of `zip()`, and a comma in a quoted field (e.g. `"AKR1B10L, AK1R1B7"` in NicheNet's alias tables) split the value. `utils.read_csv_cols`, `utils.read_csv_rows` and `utils.read_list_from_csv` skip blank lines and whitespace at the start and end of a line: a blank line (e.g. at the end of the file) gave an extra empty row or element, or a `ValueError` of `zip()` in `read_csv_cols`, which also failed on a file with only a header (now empty columns). `read_csv_cols` and `read_csv_rows` raise a `ValueError` for a file without header (an `IndexError` for an empty file).

- `utils.read_matrix_from_csv` with a function as `extract_row_name` keeps every character of the row name. The last character was removed (it was taken to be the comma before the values, which a function that returns the row name and the rest of the line, as the docstring says, leaves out): unquoted row names lost their last character. Patterns and functions that include the comma give the same row names as before. With `extract_row_name` or `extract_col_name`, "NA" and empty values become NaN and blank lines are skipped, as without them (a `ValueError` of `float` and an `AttributeError`), a line that doesn't match the `extract_row_name` pattern raises a `ValueError` naming it (an `AttributeError`), and a file with only a header gives a matrix without rows.

- `utils.read_matrix_from_csv` returns the column names as written: with the default arguments a column name that occurs more than once was renamed by `pandas.read_csv` (the second "a" became "a.1", or "a.2" when the file has an "a.1"), since 2.0.0. Duplicate names are kept, as with `extract_row_name` or `extract_col_name`, as before 2.0.0 and as the row names; functions that need unique names check them.

- `evaluation.EvaluationData.to_dataframe` has a column for every field of the data elements: the columns were the fields of the first data element, so a field that only a later one has was dropped, and a field that a later one doesn't have raised a `KeyError`. A data element without a field gets NaN in its column. The key, ligand and DE genes columns come first (as without data elements), then the other fields in the order in which they first occur; the columns were in the order of the fields of the first data element.

- `parameter_optimization.construct_and_evaluate` returns the model without the noise of the evaluation. The evaluation replaces the all-zero columns of the ligand-target matrix (ligands without a path to a target) by random scores (`prediction.LigandActivityPredictor.replace_zero_col_by_noisy_scores`), in place, and the column-major copy it works on was only made for a row-major matrix; since 1.0.0 the model construction returns a column-major matrix, so the returned model had the noise in those columns. NicheNetR only adds it to the matrix it evaluates. The scores don't change.

- `wrappers.run_nichenet` uses `lfc_denormalize` for all its log fold changes and for the average expression of the prioritization table. It was only used for the gene set of interest: `lfcs` (`get_lfc=True`) and the prioritization table (`get_prioritization_table=True`) always undid the log with expm1, so for data that isn't natural-log (e.g. log2 with `lfc_denormalize=lambda x: 2**x - 1`) the log fold changes of the senders' ligands, `lfc_ligand`, `lfc_receptor`, `ligand_receptor_lfc_avg`, the average expression and the ranking built on them were wrong (e.g. 2.15 instead of 1.58). It now passes `lfc_denormalize` to the new `denormalize` arguments of `extraction.get_lfc_celltype` and `wrappers.generate_info_tables` (see Added). With the default (expm1) the results don't change.

- `visualization.assign_ligands_to_celltype` assigns a ligand that occurs more than once in `ligands` once, as if it occurred once. Each copy was assigned to its cell type, and a ligand assigned more than once is a general ligand, so a repeated ligand always became "General". It raises a `ValueError` when only one of `condition_oi` and `condition_col` is given, as `prioritization.get_avg_exp` does; the one given was ignored, so the cells of all conditions were used.

- Fixed `wilcoxon.wilcoxon_rank_sum_test` (and so `metrics.group_metrics` with its default settings) raising a `ValueError` on large datasets for a gene with the same value in every cell (e.g. 0 everywhere), with tie correction. The tie term of the variance was computed in floats, and from about 208,000 cells on n³ can't be represented exactly, so for such a gene the variance came out slightly negative instead of 0 for some numbers of cells (the first at 330,292 cells, about 6% of the numbers between 200,000 and 500,000). It is now computed exactly, so such a gene gets p-value 1 at any number of cells. With a single cell the p-values are now 1 (the group contains every cell, as documented) instead of NaN.

- Fixed `metrics.group_metrics` with `group_ref` raising a `TypeError` when `X` or a layer other than `layer` had an unsupported type (e.g. a layer of strings), and copying `X` and every layer for each compared group. Only `layer` and the tested genes are used now, as without `group_ref`.

- Fixed `gene_symbol.GeneInfo` failing with an `IndexError` on a blank line or a line that isn't a row of quoted symbols and entrez ids (e.g. unquoted symbols). Blank lines are skipped, as in `gene_symbol.GeneAliasInfo`, and an invalid line raises a `ValueError` with its line number. `GeneInfo` and `GeneAliasInfo` raise a `ValueError` for a file without rows (only a header); `GeneAliasInfo` returned an empty mapping.

- `utils.df_grouped_apply` raises a `ValueError` for an empty dataframe (was "No objects to concatenate") and for a `groupby` that isn't a column (was a `KeyError`); `wrappers.normalize_single_cell_ligand_activities` raises a `ValueError` for empty `ligand_activities`.

- Fixed `visualization.assign_ligands_to_celltype` failing with a `TypeError` when cells have no cell type (NaN in `celltype_col`): they're left out with a warning, as in `metrics.group_metrics`. It raises a `ValueError` when `celltype_col` isn't a column of `ann.obs` (was a `KeyError`) or no cell has a cell type.

- `prediction.LigandActivityPredictor.replace_zero_col_by_noisy_scores` raises a clear `ValueError` for a ligand-target matrix without a positive score, from which no noise range can be taken (was "zero-size array to reduction operation minimum").

- Fixed `utils.read_csv_rows` and `utils.read_csv_cols` splitting some files wrongly. A `str` separator was used as a regular expression, so `sep="|"` split between every character and `sep="."` gave only empty fields; it is now taken literally (a `re.Pattern` is still a regular expression). A comma inside a double-quoted field split the field; a single-character separator is now parsed as csv. Whitespace at the start and end of a line was stripped including tabs, so empty first and last fields of a tab-separated file were lost (and `read_csv_cols` failed); only blank lines are skipped now. Quotes around the fields are still removed. An empty `sep` raises a `ValueError`, a `sep` of the wrong type a `TypeError`.

- Fixed `visualization.heatmap_2d` drawing an empty plot for a matrix with one row (and several columns), and so `wrappers.create_regulatory_potential_heatmap`, `wrappers.create_prior_interaction_potential_heatmap` and `wrappers.create_lfc_heatmap` for a single ligand. The cell centres were passed to matplotlib's `pcolormesh`, which derives the cell edges from the distance between neighbouring centres, so a single row got height 0. The cell edges are passed now; heatmaps with more than one row and column look the same as before.

- `visualization.create_mushroom_plot` raises a `ValueError` for a table with more than one receiver, or with more than one row for a sender and ligand-receptor pair. The plot has one glyph per sender and ligand-receptor pair and ignores the receiver, so the rows of several receivers were drawn on top of each other (with overlapping ranks), and `top_n` and `max_rows` counted the rows of all receivers. The message says to select the rows of one receiver, as NicheNetR's documentation of `make_mushroom_plot` does. The docstring says which table `df` should be. A table of one receiver gives the same plot as before.

- `metrics.group_metrics` considers a gene listed more than once in `features` once, as the result has a row per gene name. The result had a row per pair of copies (e.g. `["g0", "g0", "g1"]` gave four identical rows of `g0` per group), and with `group_ref` it raised a `ValueError` saying that the gene occurs more than once in the `var_names`. Features listed once give the same results as before.

- Docstrings that had the rows and columns of the ligand-regulator matrix the wrong way round: `visualization.get_ligand_signaling_path` said that `ltf_matrix` has the ligands as rows (`all_ligands`) and the targets as columns (`all_targets`); it needs the regulators as rows and the ligands as columns (as NicheNetR's default `ligands_position = "cols"`), so `all_ligands` are the names of the regulators and `all_targets` those of the ligands. `model_construction.construct_ligand_tf_matrix` said it returns ligand-target probability scores; it returns ligand-regulator scores with a row per ligand and a column per gene, so its matrix has to be transposed for `get_ligand_signaling_path`, as both docstrings now say.

## [2.2.1] - 2026-12-31

### Fixed

- Fixed importing the modules of nichenetpy on Python 3.12 and 3.13: in 2.2.0, `ann_utils` and every module that imports it (all but `exception`, `normalization`, `typing` and `utils`, e.g. `wrappers`, `evaluation` and `prediction`) failed with `TypeError: type 'Index' is not subscriptable`. A type annotation of `ann_utils` subscripted `pandas.Index`, which these Python versions evaluate when the module is imported; Python 3.14 evaluates annotations only when they are accessed.

[2.2.1]: https://github.com/saeyslab/nichenetpy/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/saeyslab/nichenetpy/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/saeyslab/nichenetpy/compare/v2.0.3...v2.1.0
[2.0.3]: https://github.com/saeyslab/nichenetpy/compare/v2.0.2...v2.0.3
[2.0.2]: https://github.com/saeyslab/nichenetpy/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/saeyslab/nichenetpy/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/saeyslab/nichenetpy/compare/v1.0.4...v2.0.0
[1.0.4]: https://github.com/saeyslab/nichenetpy/compare/v1.0.3...v1.0.4
[1.0.3]: https://github.com/saeyslab/nichenetpy/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/saeyslab/nichenetpy/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/saeyslab/nichenetpy/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/saeyslab/nichenetpy/releases/tag/v1.0.0
