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

`run_optimization_optv3.py` implements the optv3 plan (version 3.4, §9.1 of the optv2 document in the handover
documentation of NicheNetPy-notebooks): NicheNet v2 and Lignature pooled, a grouped part set aside as evaluation data,
nested cross-validation on the rest, one weight per database, two objectives (target AUPR (corrected) and ligand
NDCG), the GP sampler with one coordinator, and a stopping rule on the hypervolume. `run_optv3.pbs` runs one search
with the standard networks of NicheNet v2 (none of the experimental options).

Before the first run: the folds are to be designed and checked with la Dani (step 1); fix `--n_candidates` (the
number of candidate ligands per dataset, default 30); check the margins against the standard error with the power
target (step 2); the test of step 6, the margins and the power target included, is to be checked by Ruth. A trial of a search in the outer loop (4 training folds, NicheNet v2 networks) takes about 20–50 s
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
2. Check the margins, before any search (§9.1, point 9). The margins of the held-out test are fixed in advance: 10%
   of the baseline model's gain over a random ranking per objective (`--gain_fraction 0.1`; for the AUPR
   (corrected) the baseline model's mean score, for the NDCG its mean score minus the mean expected NDCG of a random
   ranking of the candidate ligands), with the power target of 90%: a margin of at least 3.24 standard errors of the
   mean paired difference. The standard error is estimated from nichenetr's model against the baseline model on all
   training data (each fold scored with its own direct links removed); only the spread of the differences is used,
   not how good nichenetr's model is:

    ```
    NETWORKS="gr_human_optimization.csv lr_network_human.csv lr_sig_human.csv"
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on training \
        --source_weights optimized_source_weights.csv --out results/nichenetr_training.json
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on training \
        --out results/baseline_training.json
    python run_optimization_optv3.py compare --solution results/nichenetr_training.json \
        --baseline results/baseline_training.json --gain_fraction 0.1 --power_target 0.9 \
        --out results/margin_check.json
    ```

    `power_check` in the output gives, per objective, the margin in standard errors, the number needed for the
    power target and whether the margin is large enough (the test result in that output means nothing here). If a
    margin is too small, the margins are reconsidered with Ruth before the run.
3. Run the searches: 5 held-out folds × 3 seeds (`outer` is the held-out fold; the other 4 are the training folds),
   and the final run on all training data with 3 seeds (it can run at the same time; it is only used if step 6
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

4. Choose one solution per held-out fold (and one for the final run) from the pooled trials of its 3 seeds: the
   medoid of the near-optimal trials, or the baseline model if no trial dominates it (§9.1, point 8). `select`
   checks that the logs can be pooled (the same setup and the same scores for the baseline model), measures the noise
   of the all-zero columns (10 trials scored again with 3 other `random_state` values, 30 scorings, run in parallel
   with `--n_process`; it needs the networks and the data of the searches, `--gr_network_file` etc. if they moved),
   reports the trials of the band that don't dominate the baseline model, and also reports each seed's own choice.
   Add `--max_trials n` to use the first n trials of each log, to compare runs at a common number of trials:

    ```
    LOG=$VSC_SCRATCH_VO_USER/log/optv3
    python run_optimization_optv3.py select $LOG/_standard_outer0_seed0.log $LOG/_standard_outer0_seed1.log \
        $LOG/_standard_outer0_seed2.log --out results/outer0.json
    ```

    The alternative settings that are compared on the held-out folds are replayed on the same logs, without new
    searches: `--wsf_weights 0.5 0.5` (the weights of the stress function) and `--solution compromise` (the plain
    compromise solution instead of the medoid).
5. Score the solution of every pooled search of the outer loop on its held-out fold, and the baseline model (all
   weights 1) on the same fold; these scores are validation data:

    ```
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
        --params results/outer0.json --out results/outer0_fold0.json
    python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
        --out results/all_ones_fold0.json
    ```

6. Choose the settings and decide whether the optimization is shipped, with the score files of all 5 held-out folds
   (fixed in advance: §9.1, points 8 and 9). Per ligand, `compare` takes the paired difference between the solutions
   and the reference, and tests the mean difference per objective (bootstrap intervals, resampling ligands, 10,000
   samples by default): statistical dominance is superiority on at least one objective (97.5% interval above 0) and
   non-inferiority on both (95% interval above −margin).

    a. The shipping decision, against the baseline model, with the margins of step 2: the final model is the
    solution of the final run if the solutions statistically dominate the baseline model; otherwise the baseline
    model is shipped. The output gives the margins in score units (`margin`), for b:

    ```
    python run_optimization_optv3.py compare --solution results/outer?_fold?.json \
        --baseline results/all_ones_fold?.json --gain_fraction 0.1 --out results/compare.json
    ```

    b. The choice between settings, one at a time (the weights of the stress function, then the medoid or the plain
    compromise solution): the default setting is kept unless the solutions with the alternative statistically
    dominate those with the default setting. `--baseline` gets the default setting's score files and `--margin` the
    margins in score units of a; the settings chosen are used in the final run, and the shipping decision (a) uses the
    solutions with the chosen settings:

    ```
    python run_optimization_optv3.py compare --solution results/equal_weights_outer?_fold?.json \
        --baseline results/outer?_fold?.json --margin <target margin> <ligand margin> --out results/compare_wsf.json
    ```

7. Evaluate the final model and the baseline model once on the evaluation data (`--on evaluation`), at the very end;
   no decision follows from it.

nichenetr's model is not part of the procedure: no choice depends on its scores. It is used twice, with the same
split and networks: for the check of the margins before the run (step 2), and after the run as a report only (its
scores must not change which model is shipped; on the NicheNet v2 ligands they are optimistic, since it was fitted
on those datasets):

```
python run_optimization_optv3.py score $NETWORKS --split split/optv3.json --on fold:0 \
    --source_weights optimized_source_weights.csv --out results/nichenetr_fold0.json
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
