# Optimization of the source weights

To run on the ugent high performance computer

```
# select cluster
module swap cluster/doduo
# set up virtual environment
qsub nichenetpy/install_venv.pbs -v cluster=doduo
# run the optimization (you can customize the optimization procedure by altering the script)
qsub nichenetpy/run_optimization.pbs -v cluster=doduo
```

# optv3: nested cross-validation

`run_optimization_optv3.py` implements the optv3 plan (version 3.3, §9.1 of the optv2 document in the handover
documentation of NicheNetPy-notebooks): NicheNet v2 and Lignature pooled, a grouped part set aside as evaluation data,
nested cross-validation on the rest, one weight per database, two objectives (target AUPR (corrected) and ligand
NDCG), the GP sampler with one coordinator, and a stopping rule on the hypervolume. `run_optv3.pbs` runs one search
with the standard networks of NicheNet v2 (none of the experimental options).

Before the first run: implement step 4 of the selection of version 3.4 of the plan in `select` (the medoid of the
near-optimal trials; `select` still takes their scored average, or else the tie-break, of version 3.3); fix
`--n_candidates` (the number of candidate ligands per dataset, default 30); add the
margins relative to the gain over a random ranking to `compare` and compute them, with the check against the standard
error (step 5); the test of step 5, its margins included, is to be checked by Ruth; and the folds
are to be designed and checked with la Dani (step 1). A trial of a search in the outer loop (4 training folds, NicheNet v2 networks) takes about 20–50 s
on one core, depending on the parameters (measured on a PC, not on the HPC).

1. Split the data, once. The split is designed, not random: every dataset is assigned to the evaluation data, a fold
   or `excluded`, and the assignment is checked by la Dani, then frozen; every run uses the same split. The metadata
   csv holds the columns `name`, `dataAcc` (GEO series) and `database` of `GS_metadata_lignature_added.pkl` (that
   pickle needs pyarrow).

    a. Draw a random draft, grouped by ligand (grouping by ligand and series puts 166 of the 389 ligands in one group),
    as a starting point. It writes `split/draft_assignment.csv` (`name`, `part`, `ligand`, `origin`):

    ```
    POOL="--pool D:/Data/nichenetpy/v3/golden_standard/evaluation/datasets/all_evaluation_data.pkl \
        --metadata D:/Data/nichenetpy/v3/golden_standard/GS_metadata_lignature_added.csv --origin_column database"
    python run_optimization_optv3.py split --draft $POOL --out split/draft
    ```

    b. Review and edit the `part` column with la Dani (`evaluation`, a fold number `0`…`4`, or `excluded`), e.g. put
    related ligands (one family, shared receptors) in the same part, and save it as `split/parts.csv`. Keep this
    file under version control.
    c. Check it and write the split that the searches read:

    ```
    python run_optimization_optv3.py split --assignment split/parts.csv $POOL --out split/optv3
    ```

    This stops with an error if a dataset is assigned twice or not at all, or if the datasets of a ligand are in
    more than one part. It warns if a data source is missing from the evaluation data or if the folds are unbalanced.

    Copy `split/optv3.json` and `split/optv3_data.pkl` to `$VSC_SCRATCH_VO_USER/nichenetpy/optv3/split/` and the
    script to `$VSC_HOME/nichenetpy`.
2. Run the searches: 5 held-out folds × 3 seeds (`outer` is the held-out fold; the other 4 are the training folds),
   and the final run on all training data with 3 seeds (it can run at the same time; it is only used if step 5
   decides so). Every search stops when it has converged (at least 500 trials, then less than 1% growth of the
   hypervolume over the last 100); a search that hits the walltime continues from its log when the same job is
   submitted again. A search whose hypervolume stays 0 (no trial better than the baseline model on both objectives)
   stops after 500 trials ("the hypervolume stayed 0"): it has finished and isn't submitted again; `select` then
   usually gives the baseline model as its solution.

    ```
    for outer in 0 1 2 3 4 final; do
        for seed in 0 1 2; do
            qsub run_optv3.pbs -v cluster=doduo,outer=$outer,seed=$seed
        done
    done
    ```

3. Choose one solution per held-out fold (and one for the final run) from the pooled trials of its 3 seeds. `select`
   checks that the logs can be pooled (the same setup and the same scores for the baseline model) and also reports
   each seed's own choice. Add `--max_trials n` to use the first n trials of each log, to compare runs at a common
   number of trials:

    ```
    LOG=$VSC_SCRATCH_VO_USER/log/optv3
    python run_optimization_optv3.py select $LOG/_standard_outer0_seed0.log $LOG/_standard_outer0_seed1.log \
        $LOG/_standard_outer0_seed2.log --out results/outer0.json
    ```

4. Score the solution of every search of the outer loop on its held-out fold, and the baseline model (all weights 1) on the same
   fold; these scores are validation data and decide between variants of the procedure:

    ```
    NETWORKS="gr_human_optimization.csv lr_network_human.csv lr_sig_human.csv"
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
        --params results/outer0.json --out results/outer0_fold0.json
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
        --out results/all_ones_fold0.json
    ```

5. Decide whether the optimization holds up on the held-out folds, with the score files of all 5 held-out folds (the
   decision is fixed in advance: §9.1, point 9). Per ligand, `compare` takes the paired difference between the
   solution and the baseline model, and tests the mean difference per objective (bootstrap intervals, resampling
   ligands, 10,000 samples by default). The final model is the solution of the final run if the solutions are superior on at least one
   objective (97.5% interval above 0) and non-inferior on both (95% interval above −margin); otherwise the baseline
   model is shipped. The margins (`--margin target ligand`, in score units or, with `--relative_margin`, as a fraction
   of the baseline model's mean score) must be fixed before the results are seen. The plan (§9.1, point 9) sets them
   to 10% of the baseline model's gain over a random ranking (for NDCG: minus the expected NDCG of a random ranking),
   checked to be at least about 3 standard errors; `compare` doesn't support the gain over random yet, so the example
   below uses a fraction of the mean score:

    ```
    python run_optimization_optv3.py compare --solution results/outer?_fold?.json \
        --baseline results/all_ones_fold?.json --margin 0.02 0.02 --relative_margin --out results/compare.json
    ```

6. Evaluate the final model and the baseline model once on the evaluation data (`--on evaluation`), at the very end.

nichenetr's model is not part of the procedure: no choice depends on its scores. It is used twice, with the same
split, networks and settings:

- before the run, for the check of the margins of `compare` (step 5): the bootstrap standard error of the mean
  per-ligand difference between nichenetr's model and the baseline model on the training data (only the spread of
  the differences is used, not how good the model is);
- after the run, as a report only (its scores must not change which model is shipped; on the NicheNet v2 ligands
  they are optimistic, since it was fitted on those datasets):

```
python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
    --source_weights optimized_source_weights.csv --out results/nichenetr_fold0.json
```

For the standard error, score nichenetr's model and the baseline model on all 5 folds this way, and run `compare`
with nichenetr's scores as the solutions; its output has the standard errors under `bootstrap` → `se` (the margins
and the decision in that output mean nothing here):

```
python run_optimization_optv3.py compare --solution results/nichenetr_fold?.json \
    --baseline results/all_ones_fold?.json --margin 0 0 --out results/se_check.json
```

The scores are reported in total and per data source (`database` of the metadata: NicheNet, CytoSig, Lignature),
with a bootstrap over the ligands. With the networks of NicheNet v2, about 86% of the ligands are in the
ligand-receptor network; datasets of the other ligands are not scored.

# Construct model after optimization

The optimization will have one log per fold as a result. `construct_final_model_from_logs.py` processes these log files into a nichenet model. A shell script is provided as an example of how to use this script, see `construct_model_from_logs/construct_v2.sh`. You can build a mouse model using the same source weights if you convert the networks using `../scripts/networks_human2mouse.py`. Note that the substring "human" will be replaced by "mouse" in the filename.
Illustrative example:

```
python C:/Users/victorm/Documents/nichenetpy/scripts/networks_human2mouse.py \
	D:/Data/nichenetpy/v3/networks/mouse \
	--network D:/Data/nichenetpy/v3/networks/human/lr_network_human.csv \
    --network D:/Data/nichenetpy/v3/networks/human/gr_network_human.csv \
    --network D:/Data/nichenetpy/v3/networks/human/sig_network_human.csv
```
