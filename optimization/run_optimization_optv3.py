"""
optv3: the source weight optimization with nested cross-validation, as planned in version 3.4 of the optv3 proposal
(§9.1 of nichenetpy_optimization_optv2.md in NicheNetPy-notebooks/maintainer_handover_documentation).

The script has five subcommands, run in this order:

split
    Pool the ligand treatment datasets (NicheNet v2 and Lignature) and split them into evaluation data and folds. The
    split is designed, not random: `--assignment` reads a file that assigns every dataset to the evaluation data, a
    fold or "excluded" (designed and checked by la Dani), and checks it (every dataset once, all datasets of a ligand
    in the same part, a summary per part). `--draft` draws a random split grouped by ligand as a first draft for the
    review and writes it as an assignment file (`--group_by ligand_and_series` also keeps the datasets of a GEO
    series together, which on the pooled data chains most ligands into one group). Writes the split (json) and a
    compact copy of the datasets (pkl) that the other subcommands read; the final split is frozen and used unchanged
    by every run.
search
    One search: fold k is held out and the other folds are the training folds, each one a scoring unit (the outer
    loop of the nested cross-validation), or all folds are training folds (`--outer final`, the final run). Scoring
    unit j is scored with only the direct
    links of its own ligands removed from the GRN; all units are combined into one objective vector, so every
    dataset is scored once per trial. Two objectives: target AUPR (corrected) and ligand NDCG, each the median per
    ligand and then the mean over the ligands. One weight per database and the 4 hyperparameters, GPSampler with a
    seed, the baseline model (all weights 1, NicheNet v2's hyperparameters) as the first trial, one coordinator
    (ask-and-tell, one GP) with worker processes, and the stopping rule on the hypervolume. The log records the setup
    the scores depend on (setup_fingerprint: the code, the contents of the network and data files, the datasets of
    the scoring units, the scoring settings); a search continued with -c stops if its setup has changed since, rather
    than mix trials scored differently in one log.
select
    Choose the solution of a pooled search from the logs of its seeds (a trial's score doesn't depend on the seed;
    the logs are checked to have the same setup and the same baseline model scores):
    1. the front solutions that dominate the baseline model (Pareto dominance); if none does, the baseline model is
       the solution;
    2. normalized against the baseline model, the weighted stress function (0.25 / 0.75) picks the compromise
       solution (the equal-weights compromise is reported too);
    3. the near-optimal trials, from all pooled trials: per trial and objective, the mean of the per-ligand
       differences d with the compromise solution is at least -sqrt(SE(d)^2 + 2 sigma^2), with SE(d) = sd(d)/sqrt(n)
       (the paired standard error) and sigma the noise of the all-zero columns (measured here: 10 trials scored
       again with 3 other random_state values); they must also dominate the baseline model;
    4. their medoid (Euclidean distances over the normalized database weights and the hyperparameters scaled to
       their search ranges).
    The solution is therefore the medoid or the baseline model. Database weights are compared after normalizing them
    by their maximum (the model doesn't change when all weights are multiplied by the same factor; the
    ligand-signaling and the GRN weights are normalized separately if no database has sources in both networks).
    The settings chosen on the held-out folds are options: `--wsf_weights` and `--solution` (the medoid or the plain
    compromise solution). Each seed's own choice is reported too.
score
    Score a solution (from select) or the baseline model (all weights 1) on one held-out fold (validation data), on
    all training data (`--on training`, for the check of the margins before the run) or on the evaluation data. The
    evaluation data is evaluated once, at the end, with the final model. A file of source weights
    (`--source_weights`, e.g. nichenetr's) can be scored with the same setup.
compare
    Statistical dominance on paired per-ligand differences (bootstrap intervals, resampling ligands): superior on at
    least one objective (97.5% interval above 0) and non-inferior on both (95% interval above -margin, the margins
    fixed before the results are seen). Used for:
    - the check of the margins before the run: nichenetr's model against the baseline model on all training data
      (`--on training`): is the margin at least the multiple of the standard error that the power target needs?
    - the choice between settings: the solutions with the alternative setting against those with the default setting
      on the held-out folds (`--baseline` gets the default setting's score files, `--margin` the margins in score
      units of the shipping decision);
    - the shipping decision: the solutions against the baseline model on the held-out folds; the final run follows
      if they statistically dominate it, otherwise the baseline model is shipped.
    The margins are a fraction of the baseline model's gain over a random ranking (`--gain_fraction`, 0.1 in the
    plan), or given in score units (`--margin`).

Example (held-out fold 0; every seed of every held-out fold is a separate search job):

    python run_optimization_optv3.py split --draft --pool all_evaluation_data.pkl --metadata GS_metadata.csv \
        --origin_column database --out split/draft
    (review and edit split/draft_assignment.csv, e.g. with la Dani, save it as parts.csv)
    python run_optimization_optv3.py split --assignment parts.csv --pool all_evaluation_data.pkl \
        --metadata GS_metadata.csv --origin_column database --out split/optv3
    (before any search: the check of the margins on all training data)
    python run_optimization_optv3.py score gr.pkl lr.pkl sig.pkl --split split/optv3.json --on training \
        --source_weights optimized_source_weights.csv --out nichenetr_training.json
    python run_optimization_optv3.py score gr.pkl lr.pkl sig.pkl --split split/optv3.json --on training \
        --out baseline_training.json
    python run_optimization_optv3.py compare --solution nichenetr_training.json --baseline baseline_training.json \
        --gain_fraction 0.1 --power_target 0.9 --out margin_check.json
    python run_optimization_optv3.py search optv3 gr.pkl lr.pkl sig.pkl --split split/optv3.json --outer 0 --seed 0
    (and --seed 1, --seed 2)
    python run_optimization_optv3.py select log/_optv3_outer0_seed0.log log/_optv3_outer0_seed1.log \
        log/_optv3_outer0_seed2.log --out outer0.json
    python run_optimization_optv3.py score gr.pkl lr.pkl sig.pkl --split split/optv3.json --on fold:0 \
        --params outer0.json --out outer0_scores.json
    python run_optimization_optv3.py score gr.pkl lr.pkl sig.pkl --split split/optv3.json --on fold:0 \
        --out baseline_fold0_scores.json
    (the same for the held-out folds 1 to 4, then)
    python run_optimization_optv3.py compare --solution outer*_scores.json --baseline baseline_fold*_scores.json \
        --gain_fraction 0.1 --out compare.json
"""

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from glob import glob
from itertools import chain
from multiprocessing import get_context
from statistics import NormalDist

import numpy as np
import pandas as pd
from optuna import create_study, load_study
from optuna.distributions import FloatDistribution
from optuna.samplers import GPSampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import TrialState

from nichenetpy.evaluation import EvaluationData
from nichenetpy.metrics import calculate_evaluation_metrics, ndcg_at_k
from nichenetpy.model_construction import (
    apply_hub_correction,
    construct_ligand_target_matrix,
    construct_weighted_networks,
)
from nichenetpy.parameter_optimization import choose_pareto_optimal_solution
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.utils import _ligand_sort_key, read_csv_rows, read_network_file

# the search ranges of the hyperparameters (as in optv2)
HYPERPARAMETER_RANGES = {
    "lr_sig_hub": (0.0, 1.0),
    "gr_hub": (0.0, 1.0),
    "ltf_cutoff": (0.9, 0.999),
    "damping_factor": (0.01, 0.99),
}
# NicheNet v2's hyperparameters, used by the baseline model
NNV2_HYPERPARAMETERS = {"lr_sig_hub": 0.115, "gr_hub": 0.0803, "ltf_cutoff": 0.926, "damping_factor": 0.789}
# the databases of the GRN whose links come from the ligand treatment datasets themselves
DIRECT_DATABASES = ("NicheNet_LT", "CytoSig", "Lignature")
OBJECTIVES = ("target_aupr_corrected", "ligand_ndcg")


# ---------------------------------------------------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------------------------------------------------


def read_settings_file(path):
    """The datasets of a settings file as (name, ligand, response) tuples: a json file with a "settings" list (the
    format of the NicheNet v2 training files), or a pickle with an EvaluationData or a dict with an EvaluationData
    under "data" (the format of the optv2 training files).
    """
    ext = path.rsplit(".", 1)[-1]
    if ext == "json":
        with open(path, "rb") as file:
            data = EvaluationData(json.loads(file.read())["settings"])
    elif ext in ("pkl", "pickle"):
        with open(path, "rb") as file:
            obj = pickle.load(file)
        data = obj["data"] if isinstance(obj, dict) else obj
        if type(data) is not EvaluationData:
            raise TypeError(f"{path} should hold an EvaluationData, held {type(data)}")
    else:
        raise ValueError(f"{path}: the settings files should be json (.json) or pickle (.pkl) files")
    for name, setting in data.items():
        yield name, setting[data.ligand_name], setting[data.de_genes_name]


def is_single_ligand(ligand):
    """Whether a ligand is one gene (a str or an int), not a combination of genes."""
    return isinstance(ligand, (str, int, np.integer))


def ligand_members(ligand):
    """The single ligands of a ligand (a gene or a combination of genes)."""
    return (ligand,) if is_single_ligand(ligand) else tuple(ligand)


def ligand_label(ligand):
    """A ligand as text: the gene, or the genes of a combination joined by "-"."""
    return "-".join(str(m) for m in ligand_members(ligand))


def compact_pool(pool_files, origins):
    """
    Read the datasets of all pool files into a compact form: the genes as ids into one sorted gene vocabulary, the
    background (all measured genes) of every dataset as a shared array (datasets of one series usually share it) and
    the positives (the regulated genes) as an array per dataset.
    """
    gene_id = {}  # gene -> id in the order of appearance; renumbered in name order at the end
    backgrounds = {}  # the bytes of a background -> its index
    background_list = []
    datasets = {}
    for path, origin in zip(pool_files, origins, strict=True):
        n = 0
        for name, ligand, response in read_settings_file(path):
            if name in datasets:
                raise ValueError(f"dataset {name} is in more than one pool file")
            ids = np.fromiter((gene_id.setdefault(g, len(gene_id)) for g in response), dtype=np.int64)
            positives = np.fromiter(
                (gene_id[g] for g, v in response.items() if v), dtype=np.int64
            )  # a positive is a gene with a truthy response
            key = np.sort(ids).tobytes()
            b = backgrounds.get(key)
            if b is None:
                b = backgrounds[key] = len(background_list)
                background_list.append(np.sort(ids))
            datasets[name] = {
                "ligand": ligand if is_single_ligand(ligand) else tuple(ligand),
                "origin": origin,
                "background": b,
                "positives": positives,
            }
            n += 1
        print(f"{path}: {n} datasets ({origin})", flush=True)
    # renumber the genes in name order, so that sorting gene ids sorts gene symbols (the order the package uses to
    # match predictions and responses)
    genes = np.array(list(gene_id.keys()), dtype=object)
    order = np.argsort(genes, kind="stable")
    new_id = np.empty(len(order), dtype=np.int64)
    new_id[order] = np.arange(len(order))
    background_list = [np.sort(new_id[bg]) for bg in background_list]
    for d in datasets.values():
        d["positives"] = np.sort(new_id[d["positives"]])
    return {"genes": genes[order].tolist(), "backgrounds": background_list, "datasets": datasets}


def read_metadata(path):
    """A table with metadata of the datasets, from a csv, tsv or pandas pickle file."""
    ext = path.rsplit(".", 1)[-1]
    if ext == "csv":
        df = pd.read_csv(path, dtype=str)
    elif ext == "tsv":
        df = pd.read_csv(path, sep="\t", dtype=str)
    elif ext in ("pkl", "pickle"):
        df = pd.read_pickle(path)
    else:
        raise ValueError(f"{path}: the metadata file should be a csv, tsv or pickle file")
    return df


def metadata_column(df, name_column, column):
    """A column of the metadata as a dict: dataset name -> value (missing values left out)."""
    df = df[[name_column, column]].dropna()
    return dict(zip(df[name_column].astype(str).tolist(), df[column].astype(str).tolist(), strict=True))


def grouped_components(datasets, groups):
    """
    The datasets in connected groups: two datasets are in the same group if they share a ligand (also a member of a
    combination) or a group (series). Returns a list of (dataset names, single ligands) per component.
    """
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for name, d in datasets.items():
        nodes = [("ligand", m) for m in ligand_members(d["ligand"])]
        nodes.append(("group", groups.get(name, f"dataset:{name}")))
        for node in nodes[1:]:
            union(nodes[0], node)
    names = defaultdict(list)
    for name in sorted(datasets):
        names[find(("ligand", ligand_members(datasets[name]["ligand"])[0]))].append(name)
    return [
        (ns, sorted({m for n in ns for m in ligand_members(datasets[n]["ligand"])}))
        for ns in sorted(names.values(), key=lambda x: x[0])
    ]


def run_split(args):
    origins = args.origin if len(args.origin) > 0 else [os.path.splitext(os.path.basename(p))[0] for p in args.pool]
    if len(origins) != len(args.pool):
        raise ValueError("give one --origin per --pool file, or none")
    data = compact_pool(args.pool, origins)
    datasets = data["datasets"]
    metadata = read_metadata(args.metadata) if args.metadata is not None else None
    if args.origin_column is not None:
        # the data source of every dataset from the metadata (e.g. when one pool file holds several sources)
        if metadata is None:
            raise ValueError("--origin_column needs --metadata")
        origin_of = metadata_column(metadata, args.name_column, args.origin_column)
        missing = [name for name in datasets if name not in origin_of]
        if len(missing) > 0:
            raise ValueError(
                f"{len(missing)} datasets have no {args.origin_column} in the metadata, e.g. {missing[:3]}"
            )
        for name, d in datasets.items():
            d["origin"] = origin_of[name]
        origins = sorted({origin_of[name] for name in datasets})
    if args.assignment is not None:
        evaluation, folds, excluded = read_assignment(args.assignment, args.name_column, args.part_column, datasets)
        largest = None
    else:
        evaluation, folds, largest = draft_split(args, datasets, metadata)
        excluded = []
    check_split(datasets, evaluation, folds)

    def describe(names):
        ligs = {m for n in names for m in ligand_members(datasets[n]["ligand"])}
        per_origin = defaultdict(set)
        for n in names:
            per_origin[datasets[n]["origin"]].update(ligand_members(datasets[n]["ligand"]))
        return {
            "datasets": len(names),
            "ligands": len(ligs),
            "ligands_per_origin": {o: len(s) for o, s in sorted(per_origin.items())},
        }

    split = {
        "pool": [os.path.abspath(p) for p in args.pool],
        "origins": origins,
        "metadata": None if args.metadata is None else os.path.abspath(args.metadata),
        "origin_column": args.origin_column,
        "n_folds": len(folds),
        "data_file": os.path.abspath(args.out + "_data.pkl"),
        "evaluation": evaluation,
        "folds": folds,
        "excluded": excluded,
    }
    if args.assignment is not None:
        split["assignment"] = os.path.abspath(args.assignment)
    else:
        # a random draft, to be reviewed (by la Dani) and fed back with --assignment
        split["draft"] = {
            "group_by": args.group_by,
            "group_column": args.group_column,
            "seed": args.seed,
            "eval_fraction": args.eval_fraction,
        }
    split["summary"] = {
        "evaluation": describe(evaluation),
        "folds": [describe(f) for f in folds],
        "excluded": len(excluded),
    }
    if largest is not None:
        split["summary"]["largest_group_ligands"] = largest
    for origin in sorted(set(origins)):
        if split["summary"]["evaluation"]["ligands_per_origin"].get(origin, 0) == 0:
            print(f"warning: the evaluation data has no ligands from {origin}", flush=True)
    fold_ligands = [s["ligands"] for s in split["summary"]["folds"]]
    if max(fold_ligands) > 1.5 * min(fold_ligands):
        print(f"warning: the folds are unbalanced, ligands per fold: {fold_ligands}", flush=True)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    # the data first: the split (json) is written last, so its existence means both are complete
    write_atomically(
        args.out + "_data.pkl", lambda file: pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL), binary=True
    )
    write_json(split, args.out + ".json")
    if args.assignment is None:
        # the draft as an assignment file, for the review: one row per dataset, edit the part and pass it to
        # --assignment
        parts = [(n, "evaluation") for n in evaluation] + [(n, str(k)) for k, f in enumerate(folds) for n in f]
        rows = [
            {
                args.name_column: n,
                args.part_column: part,
                "ligand": ligand_label(datasets[n]["ligand"]),
                "origin": datasets[n]["origin"],
            }
            for n, part in sorted(parts)
        ]
        pd.DataFrame(rows).to_csv(args.out + "_assignment.csv", index=False)
        print(f"draft written; review {args.out}_assignment.csv and pass it to split --assignment", flush=True)
    print(json.dumps(split["summary"], indent=1), flush=True)


def draft_split(args, datasets, metadata):
    """
    A random split, grouped (by ligand, or by ligand and series), as a first draft for the review: the evaluation data
    first (groups in random order until about eval_fraction of the ligands), then the folds balanced by number of
    ligands. Returns (evaluation names, fold names per fold, ligands of the largest group).
    """
    if args.group_by == "ligand_and_series":
        if metadata is None:
            raise ValueError("--group_by ligand_and_series needs --metadata")
        groups = metadata_column(metadata, args.name_column, args.group_column)
    else:
        groups = {}  # every dataset is its own series: grouped by ligand only
    n_without = sum(name not in groups for name in datasets)
    if args.group_by == "ligand_and_series" and n_without > 0:
        print(f"warning: {n_without} datasets have no group, each of them is its own group", flush=True)
    components = grouped_components(datasets, groups)
    n_ligands = sum(len(ligs) for _, ligs in components)
    largest = max(len(ligs) for _, ligs in components)
    print(f"{len(datasets)} datasets, {n_ligands} ligands, {len(components)} groups", flush=True)
    if largest > n_ligands / args.n_folds:
        print(
            f"warning: the largest group has {largest} ligands, more than a fold should hold "
            f"({n_ligands / args.n_folds:.0f}); series with many ligands join them, check the grouping "
            "(and consider --group_by ligand)",
            flush=True,
        )
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(components))
    # the evaluation data: groups in random order until about eval_fraction of the ligands; a group is only taken if it
    # overshoots the target by at most half its size
    target = args.eval_fraction * n_ligands
    evaluation, n_eval = [], 0
    rest = []
    for i in order:
        ns, ligs = components[i]
        if n_eval < target and n_eval + len(ligs) <= target + len(ligs) / 2:
            evaluation.append(i)
            n_eval += len(ligs)
        else:
            rest.append(i)
    # the folds: the largest groups first, each to the fold with the fewest ligands (ties: random order of the groups)
    rest.sort(key=lambda i: -len(components[i][1]))
    folds = [[] for _ in range(args.n_folds)]
    fold_ligands = [0] * args.n_folds
    for i in rest:
        k = int(np.argmin(fold_ligands))
        folds[k].append(i)
        fold_ligands[k] += len(components[i][1])

    def names_of(idxs):
        return sorted(chain.from_iterable(components[i][0] for i in idxs))

    return names_of(evaluation), [names_of(f) for f in folds], largest


def read_assignment(path, name_column, part_column, datasets):
    """
    A designed split: a table (csv, tsv or pandas pickle) with a dataset name and a part per row; the part is
    "evaluation", a fold number (0, 1, ..., K - 1) or "excluded" (left out of the optimization and the evaluation).
    Every dataset of the pool must be assigned exactly once. Returns (evaluation names, fold names per fold, excluded
    names).
    """
    df = read_metadata(path)
    for col in (name_column, part_column):
        if col not in df.columns:
            raise ValueError(f"{path} has no column {col}")
    names = df[name_column].astype(str).tolist()
    parts = df[part_column].astype(str).str.strip().tolist()
    duplicates = sorted(n for n, c in Counter(names).items() if c > 1)
    if len(duplicates) > 0:
        raise ValueError(f"{len(duplicates)} datasets are assigned more than once, e.g. {duplicates[:3]}")
    unknown = sorted(set(names).difference(datasets))
    if len(unknown) > 0:
        raise ValueError(f"{len(unknown)} assigned datasets aren't in the pool, e.g. {unknown[:3]}")
    unassigned = sorted(set(datasets).difference(names))
    if len(unassigned) > 0:
        raise ValueError(
            f"{len(unassigned)} datasets of the pool aren't assigned, e.g. {unassigned[:3]} (part 'excluded' leaves a "
            "dataset out on purpose)"
        )
    fold_parts = sorted({p for p in parts if p not in ("evaluation", "excluded")})
    if not all(p.isdigit() for p in fold_parts):
        bad = [p for p in fold_parts if not p.isdigit()]
        raise ValueError(f"parts should be 'evaluation', 'excluded' or a fold number, found {bad[:3]}")
    n_folds = len(fold_parts)
    if sorted(int(p) for p in fold_parts) != list(range(n_folds)) or n_folds < 2:
        raise ValueError(f"the folds should be numbered 0, 1, ..., K - 1 with K >= 2, found {fold_parts}")
    by_part = defaultdict(list)
    for name, part in zip(names, parts, strict=True):
        by_part[part].append(name)
    return (
        sorted(by_part["evaluation"]),
        [sorted(by_part[str(k)]) for k in range(n_folds)],
        sorted(by_part["excluded"]),
    )


def check_split(datasets, evaluation, folds):
    """Every ligand (also a member of a combination) is in one part only, and every part has datasets."""
    if len(evaluation) == 0:
        raise ValueError("the evaluation data is empty")
    part_of = {}
    conflicts = defaultdict(set)
    for part, names in [("evaluation", evaluation)] + [(f"fold {k}", f) for k, f in enumerate(folds)]:
        if len(names) == 0:
            raise ValueError(f"{part} is empty")
        for n in names:
            for m in ligand_members(datasets[n]["ligand"]):
                first = part_of.setdefault(m, part)
                if first != part:
                    conflicts[m].update((first, part))
    if len(conflicts) > 0:
        examples = [f"{m} ({', '.join(sorted(p))})" for m, p in sorted(conflicts.items())[:5]]
        raise ValueError(
            f"{len(conflicts)} ligands are in more than one part (all datasets of a ligand, also of the combinations "
            f"it is in, must be in the same part), e.g. {examples}"
        )


def load_split(path):
    with open(path) as file:
        return json.load(file)


def units_of(split, on):
    """
    The scoring units as (label, dataset names): "outer:k" -> the folds other than k (the training folds of a search
    in the outer loop), "final" or "training" -> all folds (the training folds of the final run; all training data),
    "fold:k" -> fold k alone (scoring the held-out fold k), "evaluation" -> the evaluation data.
    """
    folds = split["folds"]
    if on in ("final", "training"):
        return [(f"fold{j}", folds[j]) for j in range(len(folds))]
    if on == "evaluation":
        return [("evaluation", split["evaluation"])]
    kind, k = on.split(":")
    k = int(k)
    if not 0 <= k < len(folds):
        raise ValueError(f"fold {k} doesn't exist, the split has {len(folds)} folds")
    if kind == "outer":
        return [(f"fold{j}", folds[j]) for j in range(len(folds)) if j != k]
    if kind == "fold":
        return [(f"fold{k}", folds[k])]
    raise ValueError(f"unknown scoring units {on}")


# ---------------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------------


class Scorer:
    """
    Builds the models of a trial (one per scoring unit) and scores them.

    The networks are loaded once. Genes are mapped to int ids (in name order, so sorting ids sorts symbols) to save
    memory, as in optv2. The GRN is stored once, with a mask per scoring unit that removes the direct links
    (`direct_databases`) of the unit's own ligands; a filtered copy exists only while its model is built.

    A model is built as construct_model_from_source_weights builds it (the same matrix), but the weighted and
    hub-corrected ligand-signaling network is built once per trial: it doesn't depend on the GRN, so it's the same for
    every unit. The GRN is weighted and hub-corrected per unit, and so is the ligand-tf matrix (its genes are those of
    both networks, so they depend on the unit's GRN).

    Ligand prediction uses a fixed set of candidate ligands per dataset: the true ligand and a random sample of the
    other ligands of the same scoring unit (n_candidates in total), drawn with a seed from the dataset's name, so the
    set is the same in every trial and every search. The candidates come from the same unit, so all of them have
    their direct links removed, as the true ligand has (candidates from other units would keep theirs and outrank
    the true ligand for that reason alone).

    The ligand importance measure is AUPR (corrected), fixed. Per dataset: the target score is the AUPR (corrected)
    of the true ligand, the ligand score is the NDCG of the ranking of the candidates. Per ligand: the median over
    its datasets. Objective: the mean over the ligands. For the margins of compare, the same is computed for a random
    ranking: per dataset the expected NDCG of a random ranking of its candidates (all scores tied), and 0 for the
    AUPR (corrected).

    A candidate ligand that isn't in the model (e.g. its only database has weight 0) is a random predictor: its AUPR
    (corrected) is 0, the score of a random ranking, and it keeps its place in the candidate list. Every dataset is
    therefore scored in every trial, over the same candidates, so that the objectives are means over the same
    ligands and dropping a ligand from the model can't raise them by leaving it out of the average or out of the
    rankings of the others (get_applicable_evaluation_datasets, which evaluates one model, leaves such datasets out;
    here models with different ligands are compared). Removing a ligand whose prediction was worse than random does
    raise them, as it should: no prediction is better than a misleading one. A dataset of which no regulated gene is
    in the model has no gradable response: all its candidates are tied, which gives the expected NDCG of a random
    ranking. Only a trial without any model at all (no ligand of a unit in the weighted networks, or an all-zero
    matrix) scores 0 on both objectives, as construct_and_evaluate does.

    The noise in the all-zero columns of the ligand-target matrix has the fixed seed `random_state`; score can take
    another one, to measure that noise (select).
    """

    def __init__(self, config):
        self.config = config
        with open(config["data_file"], "rb") as file:
            data = pickle.load(file)
        lr_network = read_network_file(config["lr_network_file"])
        sig_network = read_network_file(config["sig_network_file"])
        gr_network = read_network_file(config["gr_network_file"])
        # one weight per database: the database of every source
        self.database_of = {}
        for network in (lr_network, sig_network, gr_network):
            pairs = network[["source", "database"]].drop_duplicates()
            for source, database in zip(pairs["source"].tolist(), pairs["database"].tolist(), strict=True):
                if self.database_of.setdefault(source, database) != database:
                    raise ValueError(f"source {source} belongs to databases {self.database_of[source]} and {database}")
        self.databases = sorted(set(self.database_of.values()))
        self.lr_sig_sources = set(lr_network["source"].tolist()) | set(sig_network["source"].tolist())
        # the gene vocabulary: the genes of the datasets and of the networks, in name order
        units = config["units"]
        needed = set(chain.from_iterable(names for _, names in units))
        missing = needed.difference(data["datasets"])
        if len(missing) > 0:
            raise ValueError(
                f"{len(missing)} datasets of the split aren't in the data file, e.g. {sorted(missing)[:3]}"
            )
        ligand_genes = {m for n in needed for m in ligand_members(data["datasets"][n]["ligand"])}
        network_genes = set()
        for network in (lr_network, sig_network, gr_network):
            network_genes.update(network["from"].unique().tolist())
            network_genes.update(network["to"].unique().tolist())
        self.genes = sorted(set(data["genes"]) | network_genes | ligand_genes)
        gene_id = {g: i for i, g in enumerate(self.genes)}
        data_to_id = np.array([gene_id[g] for g in data["genes"]], dtype=np.int64)
        self.backgrounds = [data_to_id[bg] for bg in data["backgrounds"]]  # still sorted: both vocabularies sorted

        def to_ids(network, keep_database=False):
            columns = ["from", "to", "source"] + (["database"] if keep_database else [])
            network = network[columns].copy()
            for col in ("from", "to"):
                network[col] = pd.Categorical(network[col], categories=self.genes).codes.astype(np.int64)
            return network

        self.lr_network = to_ids(lr_network)
        self.sig_network = to_ids(sig_network)
        del lr_network, sig_network
        gr_network = to_ids(gr_network, keep_database=True)
        is_direct = gr_network["database"].isin(config["direct_databases"]).to_numpy()
        self.gr_network = gr_network[["from", "to", "source"]]
        gr_from = self.gr_network["from"].to_numpy()
        del gr_network

        def ligand_key(ligand):
            # the ligand as the predictor names it: an id, or the tuple of ids of a combination
            members = tuple(gene_id[m] for m in ligand_members(ligand))
            return members[0] if is_single_ligand(ligand) else members

        self.units = []
        for label, names in units:
            ds = [(n, data["datasets"][n]) for n in names]
            single = sorted({gene_id[m] for _, d in ds for m in ligand_members(d["ligand"])})
            mask = ~(is_direct & np.isin(gr_from, single))
            model_ligands = sorted({ligand_key(d["ligand"]) for _, d in ds} | set(single), key=_ligand_sort_key)
            entries = []
            for name, d in ds:
                true_key = ligand_key(d["ligand"])
                members = set(ligand_members(true_key))
                pool = [lig for lig in single if lig not in members]
                rng = np.random.default_rng([config["candidate_seed"], zlib.crc32(name.encode())])
                k = min(config["n_candidates"] - 1, len(pool))
                decoys = [pool[i] for i in sorted(rng.choice(len(pool), size=k, replace=False).tolist())]
                active = np.zeros(k + 1)
                active[0] = 1  # the true ligand is the first candidate
                entries.append(
                    {
                        "name": name,
                        "ligand": ligand_label(d["ligand"]),
                        "origin": d["origin"],
                        "true": true_key,
                        "candidates": [true_key, *decoys],
                        "active": active,
                        # a random ranking: all candidates tied, ndcg_at_k then gives the expected value over all
                        # orders (the same in every trial: the candidates are)
                        "random_ndcg": float(ndcg_at_k(active, np.zeros(k + 1))),
                        "background": d["background"],
                        "positives": data_to_id[d["positives"]],
                    }
                )
            self.units.append({"label": label, "mask": mask, "ligands": model_ligands, "datasets": entries})
        del data

    def source_weights(self, params):
        """The source weights of a trial's parameters (one weight per database)."""
        return {source: float(params[database]) for source, database in self.database_of.items()}

    def score(self, source_weights, hyperparameters, random_state=None):
        """
        Score a model given by its source weights and hyperparameters on all scoring units, with the noise of the
        all-zero columns from random_state (default: the one of the configuration).
        """
        if random_state is None:
            random_state = self.config["random_state"]
        start = time.time()
        empty = {
            "values": [0.0, 0.0],
            "ligand_scores": {},
            "random_ligand_scores": {},
            "origin_values": {},
            "n_datasets": 0,
        }
        if sum(source_weights.values()) == 0 or all(source_weights.get(s, 0) == 0 for s in self.lr_sig_sources):
            # an empty model (e.g. no ligand-signaling links): all scores 0, as in construct_and_evaluate
            return {**empty, "seconds": time.time() - start}
        # the weighted, hub-corrected ligand-signaling network, the same for every unit (an empty GRN: only its
        # columns are used, weighting it per unit is done in _score_unit)
        lr_sig = construct_weighted_networks(
            self.lr_network, self.sig_network, self.gr_network.iloc[:0], source_weights
        )["lr_sig"]
        lr_sig = apply_hub_correction(lr_sig, hub=hyperparameters["lr_sig_hub"])
        records = []
        for unit in self.units:
            unit_records = self._score_unit(unit, source_weights, hyperparameters, lr_sig, random_state)
            if unit_records is None:
                return {**empty, "seconds": time.time() - start}
            records.extend(unit_records)
        res = summarize(records)
        res["seconds"] = time.time() - start
        return res

    def _score_unit(self, unit, source_weights, hp, lr_sig, random_state):
        # the model of construct_model_from_source_weights(..., ligands=unit["ligands"], return_all_matrices=False),
        # with the trial's ligand-signaling network and the unit's GRN (empty ligand-receptor and signaling
        # networks: only their columns are used)
        gr = construct_weighted_networks(
            self.lr_network.iloc[:0], self.sig_network.iloc[:0], self.gr_network[unit["mask"]], source_weights
        )["gr"]
        gr = apply_hub_correction(gr, hub=hp["gr_hub"])
        network_genes = set(
            chain(lr_sig["from"].tolist(), lr_sig["to"].tolist(), gr["from"].tolist(), gr["to"].tolist())
        )
        if not any(ligand in network_genes for ligand in unit["ligands"] if not isinstance(ligand, tuple)):
            # none of the unit's ligands is in the weighted networks (e.g. all ligand-receptor weights 0): there is no
            # model, so all scores are 0 (construct_ligand_target_matrix raises an error for it)
            return None
        matrix, row_names, col_names = construct_ligand_target_matrix(
            {"lr_sig": lr_sig, "gr": gr},
            self.lr_network,
            unit["ligands"],
            damping_factor=hp["damping_factor"],
            ltf_cutoff=hp["ltf_cutoff"],
        )
        if matrix.flags.c_contiguous:
            matrix = np.array(matrix, order="F")  # column-major: the scoring takes columns
        if np.sum(matrix) == 0:
            return None
        predictor = LigandActivityPredictor(matrix, row_names, col_names)
        predictor.replace_zero_col_by_noisy_scores(random_state=random_state)
        # the row of every gene id in the matrix (-1: not in the model), and per background the rows of its genes
        gene_rows = np.full(len(self.genes), -1, dtype=np.int64)
        for gene in predictor.get_genes():
            gene_rows[gene] = predictor.gene2index(gene)
        model_ligands = predictor.get_ligands()
        background_rows = {}
        records = []
        for d in unit["datasets"]:
            b = d["background"]
            if b not in background_rows:
                rows = gene_rows[self.backgrounds[b]]
                keep = rows >= 0
                background_rows[b] = (self.backgrounds[b][keep], rows[keep])
            genes, rows = background_rows[b]
            response = np.isin(genes, d["positives"]).astype(np.float64)
            if response.sum() == 0:
                # no regulated gene of the dataset is in the model: all candidates tie, a random ranking
                records.append((d["ligand"], d["origin"], 0.0, d["random_ndcg"], d["random_ndcg"]))
                continue
            # a candidate that isn't in the model predicts at random: the AUPR (corrected) of a random ranking is 0
            candidates = d["candidates"]
            scores = np.array(
                [
                    calculate_evaluation_metrics(
                        predictor.get_col(c, is_index=False)[rows], response, ("aupr_corrected",), allow_nan=True
                    )["aupr_corrected"]
                    if c in model_ligands
                    else 0.0
                    for c in candidates
                ]
            )
            ndcg = ndcg_at_k(d["active"], np.nan_to_num(scores, nan=-np.inf))
            records.append((d["ligand"], d["origin"], float(scores[0]), float(ndcg), d["random_ndcg"]))
        return records


def summarize(records):
    """The objectives from the per-dataset scores: the median per ligand, then the mean over the ligands (NaN left
    out); also per origin (data source), the per-ligand medians (for the bootstrap), and the per-ligand medians of a
    random ranking (0 for the AUPR (corrected), the expected NDCG of a random ranking of the candidates).
    """
    if len(records) == 0:
        return {
            "values": [0.0, 0.0],
            "ligand_scores": {},
            "random_ligand_scores": {},
            "origin_values": {},
            "n_datasets": 0,
        }
    df = pd.DataFrame(records, columns=["ligand", "origin", "target", "ligand_score", "random_ndcg"])

    def objectives(frame):
        medians = frame.groupby("ligand")[["target", "ligand_score"]].median()
        return [float(np.nan_to_num(medians[c].mean(), nan=0.0)) for c in ("target", "ligand_score")], medians

    values, medians = objectives(df)
    origin_values = {}
    for origin in sorted(set(df["origin"].tolist())):
        origin_values[origin] = objectives(df[df["origin"] == origin])[0]
    ligand_scores = {
        lig: [t, n]
        for lig, t, n in zip(
            medians.index.tolist(), medians["target"].tolist(), medians["ligand_score"].tolist(), strict=True
        )
    }
    random_medians = df.groupby("ligand")["random_ndcg"].median()
    random_ligand_scores = {
        lig: [0.0, r] for lig, r in zip(random_medians.index.tolist(), random_medians.tolist(), strict=True)
    }
    return {
        "values": values,
        "ligand_scores": ligand_scores,
        "random_ligand_scores": random_ligand_scores,
        "origin_values": origin_values,
        "n_datasets": len(df),
    }


def bootstrap(ligand_scores, n_bootstrap, seed):
    """Bootstrap over the ligands (whole ligands are resampled): the standard error and the 95% and 97.5% intervals
    (percentile intervals) of both objectives.
    """
    arr = np.array(list(ligand_scores.values()), dtype=np.float64)
    if len(arr) == 0:
        nan_interval = [[np.nan, np.nan], [np.nan, np.nan]]
        return {"se": [np.nan, np.nan], "ci95": nan_interval, "ci97_5": nan_interval}
    rng = np.random.default_rng(seed)
    means = np.array([np.nanmean(arr[rng.integers(0, len(arr), len(arr))], axis=0) for _ in range(n_bootstrap)])
    return {
        "se": np.std(means, axis=0, ddof=1).tolist(),
        "ci95": np.percentile(means, [2.5, 97.5], axis=0).T.tolist(),
        "ci97_5": np.percentile(means, [1.25, 98.75], axis=0).T.tolist(),
    }


# the scorer of a worker process, built once per process
_SCORER = None


def _init_worker(config):
    global _SCORER
    _SCORER = Scorer(config)


def _worker_databases():
    return _SCORER.databases


def _score_params(params, random_state=None):
    hp = {k: params[k] for k in HYPERPARAMETER_RANGES}
    return _SCORER.score(_SCORER.source_weights(params), hp, random_state)


def scorer_config(args, units):
    return {
        "gr_network_file": os.path.abspath(args.gr_network_file),
        "lr_network_file": os.path.abspath(args.lr_network_file),
        "sig_network_file": os.path.abspath(args.sig_network_file),
        "data_file": os.path.abspath(args.data_file),
        "units": units,
        "direct_databases": list(args.direct_database) if len(args.direct_database) > 0 else list(DIRECT_DATABASES),
        "n_candidates": args.n_candidates,
        "candidate_seed": args.candidate_seed,
        "random_state": args.random_state,
    }


def file_digest(path):
    """The SHA-256 of a file's contents."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_digest():
    """A hash of the code that computes the scores: this script and the nichenetpy package it imports."""
    package = os.path.dirname(os.path.abspath(sys.modules["nichenetpy"].__file__))
    digest = hashlib.sha256()
    for path in [os.path.abspath(__file__), *sorted(glob(os.path.join(package, "**", "*.py"), recursive=True))]:
        digest.update(f"{os.path.basename(path)}:{file_digest(path)};".encode())
    return digest.hexdigest()


def setup_fingerprint(config, databases):
    """
    What the scores of a search depend on besides the parameters of a trial: the code, the network and data files
    (by their contents, so a file moved elsewhere is still the same file), the datasets of the scoring units, the
    scoring settings, the databases and the hyperparameter ranges. Recorded in the log when a search starts, and
    compared when it is continued (-c) and when the logs of its seeds are pooled (select), so that trials scored with
    different setups are never mixed.
    """
    units = [[label, sorted(names)] for label, names in config["units"]]
    files = ("gr_network_file", "lr_network_file", "sig_network_file", "data_file")
    fingerprint = {
        "code": code_digest(),
        **{key: {"file": os.path.basename(config[key]), "sha256": file_digest(config[key])} for key in files},
        "scoring_units": {
            "datasets": [[label, len(names)] for label, names in units],
            "sha256": hashlib.sha256(json.dumps(units).encode()).hexdigest(),
        },
        **{key: config[key] for key in ("direct_databases", "n_candidates", "candidate_seed", "random_state")},
        "databases": list(databases),
        "hyperparameter_ranges": HYPERPARAMETER_RANGES,
    }
    return json.loads(json.dumps(fingerprint))  # as the log stores it (tuples become lists)


def setup_differences(recorded, current):
    """The differences between two setups (setup_fingerprint), as text."""
    out = []
    for key in sorted(set(recorded) | set(current)):
        old, new = recorded.get(key), current.get(key)
        if old == new:
            continue
        if key == "code":
            out.append("the code (run_optimization_optv3.py or nichenetpy)")
        elif key == "scoring_units" and isinstance(old, dict) and isinstance(new, dict):
            sizes = f": {old['datasets']} -> {new['datasets']}" if old["datasets"] != new["datasets"] else ""
            out.append(f"the datasets of the scoring units{sizes}")
        elif isinstance(old, dict) and isinstance(new, dict) and "file" in old and "file" in new:
            out.append(
                f"{key}: {old['file']} -> {new['file']}"
                if old["file"] != new["file"]
                else f"{key}: {new['file']} has other contents"
            )
        else:
            out.append(f"{key}: {old} -> {new}")
    return out


def check_continued_setup(study, fingerprint, log_file):
    """A continued search (-c) must have the setup its log was started with: else its trials aren't comparable."""
    advice = "start a new search instead (another --name, or remove the log first)"
    recorded = study.user_attrs.get("setup")
    if recorded is None:
        raise ValueError(
            f"{log_file} doesn't record its setup: it was started by an older version of this script (which also "
            f"scored differently); {advice}"
        )
    differences = setup_differences(recorded, fingerprint)
    if len(differences) > 0:
        raise ValueError(
            f"{log_file} was started with another setup ({'; '.join(differences)}); continuing would mix trials "
            f"scored differently in one log: {advice}"
        )


# ---------------------------------------------------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------------------------------------------------


def pareto_front(values):
    """The indices of the non-dominated rows of values (all objectives maximized)."""
    values = np.asarray(values, dtype=np.float64)
    return [
        i
        for i in range(len(values))
        if not np.any(np.all(values >= values[i], axis=1) & np.any(values > values[i], axis=1))
    ]


def hypervolume_2d(values, reference):
    """The area dominated by the points (both objectives maximized) and bounded by the reference point."""
    points = sorted((p for p in values if p[0] > reference[0] and p[1] > reference[1]), key=lambda p: -p[0])
    hv, best_y = 0.0, reference[1]
    for x, y in points:
        if y > best_y:
            hv += (x - reference[0]) * (y - best_y)
            best_y = y
    return hv


def completed_trials(study):
    trials = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    return sorted(trials, key=lambda t: (t.datetime_complete, t.number))


def baseline_trial(trials):
    for t in trials:
        if t.user_attrs.get("baseline", False):
            return t
    return None


def hypervolume_growth(hv_before, hv_now):
    """The relative growth of the hypervolume: from 0 to 0 no growth (no trial is better than the baseline model on
    both objectives, the front doesn't change), from 0 to a positive hypervolume infinite growth.
    """
    if hv_before > 0:
        return hv_now / hv_before - 1
    return 0.0 if hv_now == 0 else float("inf")


def convergence(study, args):
    """None while the search goes on; otherwise the reason to stop: the hypervolume (from the baseline model's
    scores) grew less than min_growth over the last `window` trials, after at least min_trials trials. A
    hypervolume that stays 0 (no trial is better than the baseline model on both objectives) counts as no growth.
    """
    trials = completed_trials(study)
    ref = baseline_trial(trials)
    n = len(trials)
    if ref is None or n < args.min_trials or n <= args.window:
        return None
    hv_now = hypervolume_2d([t.values for t in trials], ref.values)
    hv_before = hypervolume_2d([t.values for t in trials[: n - args.window]], ref.values)
    growth = hypervolume_growth(hv_before, hv_now)
    print(
        f"hypervolume {hv_now:.6g} ({n} trials), {hv_before:.6g} {args.window} trials ago (growth {growth:.2%})",
        flush=True,
    )
    if growth >= args.min_growth:
        return None
    if hv_now == 0:
        return (
            f"converged: the hypervolume stayed 0 after {n} trials "
            "(no trial is better than the baseline model on both objectives)"
        )
    return f"converged: the hypervolume grew {growth:.2%} over the last {args.window} trials"


def run_search(args):
    split = load_split(args.split)
    if args.data_file is None:
        args.data_file = split["data_file"]
    outer = "final" if args.outer == "final" else f"outer:{int(args.outer)}"
    units = units_of(split, outer)
    config = scorer_config(args, units)
    os.makedirs(args.log_dir, exist_ok=True)
    label = "final" if args.outer == "final" else f"outer{int(args.outer)}"
    log_file = os.path.join(args.log_dir, f"{args.id}_{args.name}_{label}_seed{args.seed}.log")
    with open(log_file, "a" if args.c else "w"):
        pass  # the file is created, if not args.c the file is emptied if it already existed
    storage = JournalStorage(JournalFileBackend(log_file, JournalFileOpenLock(log_file, grace_period=120)))
    # a continued search gets another seed (the seed plus the number of trials so far), otherwise its first random
    # trials would repeat those of the earlier run
    n_existing = 0
    if args.c and any(s.study_name == args.name for s in storage.get_all_studies()):
        n_existing = len(load_study(study_name=args.name, storage=storage).trials)
    sampler = GPSampler(
        seed=args.seed + n_existing,
        n_startup_trials=args.n_startup_trials,
        deterministic_objective=args.deterministic_objective,
    )
    study = create_study(
        sampler=sampler,
        directions=["maximize"] * len(OBJECTIVES),
        study_name=args.name,
        storage=storage,
        load_if_exists=args.c,
    )
    study.set_metric_names(list(OBJECTIVES))
    n_workers = args.n_process if args.n_process > 0 else os.cpu_count()
    # spawn: every worker loads the networks itself (the same on Linux and Windows)
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=get_context("spawn"), initializer=_init_worker, initargs=(config,)
    ) as executor:
        databases = executor.submit(_worker_databases).result()
        distributions = {db: FloatDistribution(0.0, 1.0) for db in databases}
        for hp, (low, high) in HYPERPARAMETER_RANGES.items():
            if hp in distributions:
                raise ValueError(f"a database is called {hp}, like a hyperparameter")
            distributions[hp] = FloatDistribution(low, high)
        baseline_params = {**dict.fromkeys(databases, 1.0), **NNV2_HYPERPARAMETERS}
        fingerprint = setup_fingerprint(config, databases)
        if len(study.trials) == 0:
            study.set_user_attr("setup", fingerprint)
            # the arguments of the run, so the log is enough to rebuild and score its models
            study.set_user_attr("args", {k: v for k, v in vars(args).items() if k != "func"})
            study.set_user_attr("scorer_config", {k: v for k, v in config.items() if k != "units"})
            study.set_user_attr("units", [[lab, len(names)] for lab, names in units])
            study.set_user_attr("scoring", outer)
            study.set_user_attr("databases", databases)
            study.set_user_attr("baseline_params", baseline_params)
            # the baseline model is the first trial
            study.enqueue_trial(baseline_params, user_attrs={"baseline": True})
        else:
            check_continued_setup(study, fingerprint, log_file)  # before anything in the log is changed
            # trials that were running when an earlier run stopped are lost
            for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
                study.tell(t.number, state=TrialState.FAIL)
            # the baseline model again if it was lost that way: the stopping rule and select need it
            if not any(
                t.user_attrs.get("baseline", False)
                for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.WAITING))
            ):
                study.enqueue_trial(baseline_params, user_attrs={"baseline": True})
        print(f"{len(databases)} databases, {len(distributions)} parameters, {n_workers} workers, log {log_file}")
        running = {}
        stop = convergence(study, args)
        while True:
            n_complete = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
            while (
                stop is None
                and len(running) < n_workers
                and (args.max_trials is None or n_complete + len(running) < args.max_trials)
            ):
                trial = study.ask(distributions)
                running[executor.submit(_score_params, trial.params)] = trial
            if len(running) == 0:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                trial = running.pop(future)
                try:
                    res = future.result()
                except Exception as ex:  # a failed trial is logged as failed, the search goes on
                    print(f"trial {trial.number} failed: {ex!r}", flush=True)
                    study.tell(trial, state=TrialState.FAIL)
                    if trial.user_attrs.get("baseline", False):
                        # without the baseline model the search would never stop and select can't use the log
                        raise RuntimeError(f"the baseline model failed: {ex!r}") from ex
                    continue
                trial.set_user_attr("ligand_scores", res["ligand_scores"])
                trial.set_user_attr("origin_values", res["origin_values"])
                trial.set_user_attr("n_datasets", res["n_datasets"])
                trial.set_user_attr("seconds", res["seconds"])
                study.tell(trial, res["values"])
                print(
                    f"trial {trial.number}: {OBJECTIVES[0]} {res['values'][0]:.4f}, {OBJECTIVES[1]} "
                    f"{res['values'][1]:.4f} ({res['seconds']:.0f} s)",
                    flush=True,
                )
            if stop is None:
                stop = convergence(study, args)
                if stop is not None:
                    print(f"{stop}; waiting for the {len(running)} running trials", flush=True)
    print(stop or "stopped: --max_trials reached", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# select
# ---------------------------------------------------------------------------------------------------------------------


def load_log(path, name, max_trials):
    """The study of a log and its completed trials (in order of completion, the first max_trials if given)."""
    storage = JournalStorage(JournalFileBackend(path, JournalFileOpenLock(path, grace_period=120)))
    names = [s.study_name for s in storage.get_all_studies()]
    study = load_study(study_name=name or names[0], storage=storage)
    trials = completed_trials(study)
    if max_trials is not None:
        trials = trials[:max_trials]  # truncated, to compare runs at a common number of trials
    if baseline_trial(trials) is None:
        raise ValueError(f"{path} has no completed baseline trial")
    return study, trials


def check_poolable(logs):
    """
    The logs of the seeds of one search can be pooled if a trial's score doesn't depend on the log: the same scoring
    setup (split, networks, data, scoring settings, scoring units, databases, and the setup fingerprint with the code
    and the contents of the files), and the same scores for the baseline model, which every log scores as its first
    trial.
    """
    (path0, study0, trials0), *rest = logs
    ref0 = baseline_trial(trials0).values
    for path, study, trials in rest:
        for key in ("scorer_config", "scoring", "units", "databases"):
            if study.user_attrs[key] != study0.user_attrs[key]:
                raise ValueError(f"{path} and {path0} can't be pooled: their {key} differ")
        setup, setup0 = study.user_attrs.get("setup"), study0.user_attrs.get("setup")
        if setup != setup0:
            what = (
                "; ".join(setup_differences(setup0, setup))
                if setup is not None and setup0 is not None
                else "one of them doesn't record its setup (started by an older version of this script)"
            )
            raise ValueError(f"{path} and {path0} can't be pooled: they were scored with different setups ({what})")
        if study.user_attrs["args"]["split"] != study0.user_attrs["args"]["split"]:
            raise ValueError(f"{path} and {path0} can't be pooled: their splits differ")
        if baseline_trial(trials).values != ref0:
            raise ValueError(
                f"{path} and {path0} can't be pooled: the baseline model scores differently "
                f"({baseline_trial(trials).values} and {ref0})"
            )


def weight_groups(scorer, databases):
    """
    The databases whose weights share a redundant scale: multiplying all ligand-signaling weights by one factor, or
    all GRN weights by another, gives the same model (personalized PageRank normalizes the outgoing weights, the
    ligand-target matrix is linear in the GRN weights, and the scores only use rankings). With one weight per
    database, that holds for the two groups separately only if no database has sources in both networks; otherwise
    (e.g. omnipath in the NicheNet v2 networks) only a common factor of all weights is redundant, and all databases
    form one group.
    """
    lr_sig = {scorer.database_of[s] for s in scorer.lr_sig_sources}
    gr = {db for s, db in scorer.database_of.items() if s not in scorer.lr_sig_sources}
    lr_sig, gr = sorted(lr_sig.intersection(databases)), sorted(gr.intersection(databases))
    if len(set(lr_sig) & set(gr)) > 0:
        return [sorted(databases)]
    return [g for g in (lr_sig, gr) if len(g) > 0]


def normalize_weights(params, groups):
    """The parameters with the database weights of every group divided by their maximum (the same model); the
    hyperparameters, and a group whose weights are all 0, are left as they are.
    """
    out = dict(params)
    for group in groups:
        top = max(params[db] for db in group)
        if top > 0:
            for db in group:
                out[db] = params[db] / top
    return out


def paired_differences(trials, reference):
    """
    Per trial and objective, the paired comparison with a reference trial (the compromise solution): the per-ligand
    differences d = the trial's score of a ligand - the reference's score of that ligand, over the ligands both have
    a score for. Returns the mean of d, its standard error SE(d) = sd(d)/sqrt(n) (sd with n - 1) and n, each an array
    of shape (number of trials, number of objectives); SE is NaN with fewer than 2 ligands.
    """
    ligands = sorted(reference)
    ref = np.array([reference[lig] for lig in ligands], dtype=np.float64)
    mean = np.full((len(trials), len(OBJECTIVES)), np.nan)
    se = np.full((len(trials), len(OBJECTIVES)), np.nan)
    n = np.zeros((len(trials), len(OBJECTIVES)), dtype=np.int64)
    for i, t in enumerate(trials):
        scores = t.user_attrs["ligand_scores"]
        arr = np.array([scores.get(lig, [np.nan] * len(OBJECTIVES)) for lig in ligands], dtype=np.float64)
        d = arr - ref
        for j in range(len(OBJECTIVES)):
            dj = d[~np.isnan(d[:, j]), j]
            n[i, j] = len(dj)
            if len(dj) > 0:
                mean[i, j] = float(np.mean(dj))
            if len(dj) > 1:
                se[i, j] = float(np.std(dj, ddof=1) / np.sqrt(len(dj)))
    return mean, se, n


def scaled_parameters(params, groups, databases):
    """The parameters as one vector for the distances of the medoid: the normalized database weights, then the
    hyperparameters scaled to their search ranges (0 to 1).
    """
    norm = normalize_weights(params, groups)
    hp = [(params[k] - low) / (high - low) for k, (low, high) in HYPERPARAMETER_RANGES.items()]
    return np.array([norm[db] for db in databases] + hp, dtype=np.float64)


def medoid_index(vectors, prefer=None):
    """
    The index of the vector with the smallest sum of Euclidean distances to the others. If several are tied (e.g.
    with two vectors), prefer if it is one of them, otherwise the first.
    """
    x = np.asarray(vectors, dtype=np.float64)
    sums = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)).sum(axis=1)
    tied = np.flatnonzero(np.isclose(sums, sums.min(), rtol=1e-12, atol=0.0)).tolist()
    return prefer if prefer in tied else tied[0]


def choose(trials, labels, baseline_values, databases, groups, args, measure_sigma=None, sigma=None):
    """
    The selection steps on a set of trials (the pooled trials of the seeds of a pooled search, or one seed's trials);
    labels name the trials in the output. Returns the output dict; its "final" is the solution: the medoid of the
    near-optimal trials, or the baseline model when no trial dominates it ("model" says which; with --solution
    compromise, the plain compromise solution). "Dominates" is Pareto dominance: at least as good on both objectives
    and better on one.

    The noise of the all-zero columns (sigma, per objective) is measured by measure_sigma(indices), which scores the
    trials of the indices again with other random_state values, unless sigma is given (a seed's own choice uses the
    sigma of its pooled search).
    """
    values = np.array([t.values for t in trials], dtype=np.float64)
    out = {
        "n_trials": len(trials),
        "wsf_weights": list(args.wsf_weights),
        "solution_rule": args.solution,
        "near_optimal_rule": args.near_optimal_rule,
    }
    baseline = baseline_trial(trials)

    def dominates_baseline(v):
        v = np.asarray(v)
        return bool(np.all(v >= baseline_values) and np.any(v > baseline_values))

    def trial_solution(model, i):
        t = trials[i]
        return {
            "model": model,
            "choice": f"{model} ({labels[i]})",
            "params": dict(t.params),
            "normalized_params": normalize_weights(t.params, groups),
            "values": list(t.values),
            "ligand_scores": t.user_attrs["ligand_scores"],
            "origin_values": t.user_attrs["origin_values"],
            "dominates_baseline_model": dominates_baseline(t.values),
        }

    def baseline_model_solution(reason):
        t = baseline
        return {
            "model": "baseline model",
            "choice": f"baseline model ({reason})",
            "params": dict(t.params),
            "normalized_params": normalize_weights(t.params, groups),
            "values": list(t.values),
            "ligand_scores": t.user_attrs["ligand_scores"],
            "origin_values": t.user_attrs["origin_values"],
            "dominates_baseline_model": False,
        }

    # step 1: the front solutions that dominate the baseline model; if there are none, the baseline model is the
    # solution
    front = pareto_front(values)
    better = [i for i in front if dominates_baseline(values[i])]
    out["front_size"] = len(front)
    out["front_dominating_baseline"] = len(better)
    if len(better) == 0:
        out["final"] = baseline_model_solution("no trial dominates it")
        return out
    # step 2: normalized against the baseline model, the weighted stress function picks the compromise solution. An
    # objective on which no kept solution is better than the baseline model has no spread (possible with dominance:
    # they all tie the baseline model on it); it is left out, and the best solution on the other objective is taken
    best = values[better].max(axis=0)
    spread = best > baseline_values

    def pick(weights):
        if np.all(spread):
            normalized = (values[better] - baseline_values) / (best - baseline_values)
            return better[choose_pareto_optimal_solution(normalized.tolist(), weights)]
        k = int(np.flatnonzero(spread)[0])
        return better[int(np.argmax(values[better][:, k]))]

    chosen = pick(args.wsf_weights)
    equal = pick((1.0, 1.0))
    compromise = trials[chosen]
    out["compromise_solution"] = {"trial": labels[chosen], "values": values[chosen].tolist()}
    out["equal_weights_compromise"] = {"trial": labels[equal], "values": values[equal].tolist()}
    if args.solution == "compromise":
        # the setting "the plain compromise solution": no steps 3 and 4
        out["final"] = trial_solution("compromise solution", chosen)
        return out

    # step 3: the near-optimal trials, from all trials: per objective, the mean of the per-ligand differences with the
    # compromise solution is at least -sqrt(SE(d)^2 + 2 sigma^2)
    mean, se, n = paired_differences(trials, compromise.user_attrs["ligand_scores"])
    band0 = [i for i in range(len(trials)) if np.all(mean[i] >= -se[i]) or i == chosen]
    if sigma is None:
        # the noise of the all-zero columns: the compromise solution and 9 trials of the band without the noise,
        # drawn at random with a fixed seed; if there are fewer, all of them and the front solutions closest to the
        # compromise solution (normalized objectives of step 2), up to 10
        others = [i for i in band0 if i != chosen]
        rng = np.random.default_rng(args.sigma_seed)
        if len(others) >= args.sigma_trials - 1:
            drawn = sorted(rng.choice(len(others), size=args.sigma_trials - 1, replace=False).tolist())
            picked = [others[k] for k in drawn]
        else:
            picked = list(others)
            scale = np.where(spread, best - baseline_values, 1.0)
            normalized = (values - baseline_values) / scale
            closest = sorted(
                (i for i in front if i != chosen and i not in picked),
                key=lambda i: float(np.sum((normalized[i] - normalized[chosen]) ** 2)),
            )
            picked += closest[: args.sigma_trials - 1 - len(picked)]
        sigma_trials = [chosen, *picked]
        measured = measure_sigma(sigma_trials)
        sigma = measured["sigma"]
        out["sigma"] = {**measured, "trials": [labels[i] for i in sigma_trials]}
    sigma = np.asarray(sigma, dtype=np.float64)
    width = np.sqrt(se**2 + 2 * sigma**2)
    band = [i for i in range(len(trials)) if np.all(mean[i] >= -width[i]) or i == chosen]
    if args.near_optimal_rule == "dominate_baseline":
        near = [i for i in band if dominates_baseline(values[i])]
    else:
        near = list(band)
    out["band_size"] = len(band)
    # the trials of the band that the condition "dominates the baseline model" left out (a gain within the noise on
    # one objective); reported, nothing is chosen on it
    out["band_left_out"] = [labels[i] for i in band if i not in near]
    out["near_optimal_trials"] = [
        {
            "trial": labels[i],
            "values": values[i].tolist(),
            "mean_difference": mean[i].tolist(),
            "standard_error": se[i].tolist(),
            "n_ligands": n[i].tolist(),
        }
        for i in near
    ]
    # step 4: the medoid of the near-optimal trials (a tie goes to the compromise solution if it is tied)
    k = medoid_index(
        [scaled_parameters(trials[i].params, groups, databases) for i in near],
        prefer=near.index(chosen) if chosen in near else None,
    )
    final = trial_solution("medoid", near[k])
    if not final["dominates_baseline_model"]:
        # only possible with the rule "fallback_to_baseline": the baseline model is the solution then
        final = baseline_model_solution("the medoid doesn't dominate it")
    out["final"] = final
    return out


def measure_sigma(trials, indices, config, random_states, n_process):
    """
    The noise of the all-zero columns, per objective: the trials of the indices are scored again with the other
    random_state values; with the score of the search, every trial has 1 + len(random_states) scores. sigma^2 is the
    mean over the trials of the variance of their scores.
    """
    jobs = [(i, rs) for i in indices for rs in random_states]
    n_workers = min(len(jobs), n_process if n_process > 0 else os.cpu_count())
    print(f"measuring the noise of the all-zero columns: {len(jobs)} scorings, {n_workers} workers", flush=True)
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=get_context("spawn"), initializer=_init_worker, initargs=(config,)
    ) as executor:
        futures = {(i, rs): executor.submit(_score_params, dict(trials[i].params), rs) for i, rs in jobs}
        rescored = {key: f.result()["values"] for key, f in futures.items()}
    scores = [[list(trials[i].values)] + [rescored[(i, rs)] for rs in random_states] for i in indices]
    variances = [np.var(np.array(s, dtype=np.float64), axis=0, ddof=1) for s in scores]
    sigma = np.sqrt(np.mean(variances, axis=0))
    return {
        "sigma": sigma.tolist(),
        "random_states": [config["random_state"], *random_states],
        "scores": scores,
        "degrees_of_freedom": len(indices) * len(random_states),
    }


def run_select(args):
    # the seeds of one pooled search (one held-out fold, or the final run): the solution is chosen once from all
    # their trials (a trial's score doesn't depend on the seed); each seed's own choice is reported as well
    logs = [(path, *load_log(path, args.name, args.max_trials)) for path in args.log]
    check_poolable(logs)
    study0, trials0 = logs[0][1], logs[0][2]
    baseline_values = np.array(baseline_trial(trials0).values, dtype=np.float64)
    databases = study0.user_attrs["databases"]
    # the scoring setup of the searches, for the noise measurement
    stored = study0.user_attrs["scorer_config"]
    config = {
        **stored,
        **{k: os.path.abspath(v) for k, v in vars(args).items() if k in stored and k.endswith("_file") and v},
    }
    split = load_split(args.split or study0.user_attrs["args"]["split"])
    config["units"] = units_of(split, study0.user_attrs["scoring"])
    scorer = Scorer(config)
    groups = weight_groups(scorer, databases)
    del scorer
    random_states = args.sigma_random_states or [config["random_state"] + k for k in (1, 2, 3)]
    if config["random_state"] in random_states:
        raise ValueError(
            f"--sigma_random_states should differ from the random_state of the searches ({config['random_state']})"
        )
    # the pooled trials, with the baseline model once (it is the same trial in every log)
    pooled, labels = [], []
    for j, (_, _, trials) in enumerate(logs):
        for t in trials:
            if j > 0 and t.user_attrs.get("baseline", False):
                continue
            pooled.append(t)
            labels.append(f"log {j} trial {t.number}")
    out = {
        "logs": [os.path.abspath(path) for path, _, _ in logs],
        "baseline_model": baseline_values.tolist(),
        **choose(
            pooled,
            labels,
            baseline_values,
            databases,
            groups,
            args,
            measure_sigma=lambda idx: measure_sigma(pooled, idx, config, random_states, args.n_process),
        ),
    }
    if len(logs) > 1:
        sigma = out.get("sigma", {}).get("sigma")
        out["per_seed"] = []
        for path, _, trials in logs:
            seed_out = choose(
                trials, [f"trial {t.number}" for t in trials], baseline_values, databases, groups, args, sigma=sigma
            )
            out["per_seed"].append({"log": os.path.abspath(path), **seed_out})
    final = out["final"]
    print(f"{final['choice']}: {final['values']} (baseline model {baseline_values.tolist()})", flush=True)
    if "sigma" in out:
        print(f"noise of the all-zero columns: sigma {out['sigma']['sigma']}", flush=True)
    if "band_size" in out:
        print(
            f"{len(out['near_optimal_trials'])} near-optimal trials; {len(out['band_left_out'])} trials of the band "
            "left out because they don't dominate the baseline model",
            flush=True,
        )
    for seed in out.get("per_seed", []):
        print(f"  {seed['log']}: {seed['final']['choice']} {seed['final']['values']}", flush=True)
    write_json(out, args.out)


def write_atomically(path, write, binary=False):
    """Write a file through a temporary file and a rename, so that an interruption leaves the whole file or none,
    never a part of it (an existing output file then means the step finished).
    """
    tmp = f"{path}.tmp"
    with open(tmp, "wb" if binary else "w") as file:
        write(file)
    os.replace(tmp, path)


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    write_atomically(path, lambda file: json.dump(obj, file, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------------------------------------------------


def run_score(args):
    split = load_split(args.split)
    if args.data_file is None:
        args.data_file = split["data_file"]
    if args.on == "evaluation":
        print(
            "note: the evaluation data is used once, to evaluate the final model (and the baseline model)", flush=True
        )
    elif args.on != "training" and not args.on.startswith("fold:"):
        raise ValueError("--on should be fold:k, training or evaluation")
    scorer = Scorer(scorer_config(args, units_of(split, args.on)))
    hp = dict(NNV2_HYPERPARAMETERS)
    if args.params is not None:
        with open(args.params) as file:
            obj = json.load(file)
        if "result" in obj and "final" not in obj:
            raise ValueError(f"{args.params} has no final solution: {obj['result']}")
        params = obj["final"]["params"] if "final" in obj else obj
        source_weights = scorer.source_weights(params)
        hp = {k: params[k] for k in HYPERPARAMETER_RANGES}
        what = os.path.abspath(args.params)
    elif args.source_weights is not None:
        rows = read_csv_rows(args.source_weights)[1]
        source_weights = {row[0]: float(row[1]) for row in rows}
        unknown = sorted(set(scorer.database_of).difference(source_weights))
        if len(unknown) > 0:
            print(f"warning: {len(unknown)} sources of the networks have no weight (left out): {unknown}", flush=True)
        what = os.path.abspath(args.source_weights)
    else:
        source_weights = scorer.source_weights(dict.fromkeys(scorer.databases, 1.0))
        what = "all weights 1"
    if args.hyperparameters is not None:
        hp = dict(zip(HYPERPARAMETER_RANGES, args.hyperparameters, strict=True))
    res = scorer.score(source_weights, hp)
    res["bootstrap"] = bootstrap(res["ligand_scores"], args.n_bootstrap, args.bootstrap_seed)
    res["model"] = what
    res["hyperparameters"] = hp
    res["on"] = args.on
    print(
        f"{what} on {args.on}: {OBJECTIVES[0]} {res['values'][0]:.4f}, {OBJECTIVES[1]} {res['values'][1]:.4f}; "
        f"per origin {res['origin_values']}",
        flush=True,
    )
    write_json(res, args.out)


# ---------------------------------------------------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------------------------------------------------


def run_compare(args):
    """
    Statistical dominance on paired differences: per ligand and objective, the score with the solution of its part
    minus the score with the reference (the baseline model, or the default setting when two settings are compared)
    on that part. The test statistic is the mean difference over the ligands, per objective, with bootstrap
    intervals (resampling ligands).

    - superiority, per objective (null hypothesis: mean difference <= 0): rejected if the lower bound of the 97.5%
      interval is above 0 (one-sided 1.25%, Bonferroni over the two objectives);
    - non-inferiority, per objective (null hypothesis: mean difference <= -margin): rejected if the lower bound of the
      95% interval is above -margin (one-sided 2.5%).

    The solutions statistically dominate the reference if they are superior on at least one objective and
    non-inferior on both (the overall level is at most 2.5%). Against the baseline model on the held-out folds this
    is the shipping decision: the final run follows, otherwise the baseline model is shipped.

    The margins are fixed before the results are seen: in score units (--margin), or a fraction of the baseline
    model's gain over a random ranking (--gain_fraction): for the AUPR (corrected) the baseline model's mean score (a
    random ranking scores 0), for the NDCG its mean score minus the mean expected NDCG of a random ranking of the
    candidate ligands. The power check reports, per objective, the margin in standard errors of the mean
    difference, the power of the non-inferiority test for solutions exactly as good as the reference
    (Phi(margin/SE - 1.96)), and whether the margin reaches the multiple that --power_target needs.
    """

    def load(paths, kind):
        by_part = {}
        for path in paths:
            with open(path) as file:
                res = json.load(file)
            if res["on"] in by_part:
                raise ValueError(f"two {kind} files on {res['on']}: {by_part[res['on']][0]} and {path}")
            by_part[res["on"]] = (path, res)
        return by_part

    solutions = load(args.solution, "solution")
    references = load(args.baseline, "reference")
    if set(solutions) != set(references):
        raise ValueError(f"the solution files are on {sorted(solutions)}, the reference files on {sorted(references)}")
    is_baseline_model = all(
        res["model"] == "all weights 1" and res["hyperparameters"] == NNV2_HYPERPARAMETERS
        for _, res in references.values()
    )
    if not is_baseline_model:
        print("note: the reference files aren't the baseline model (e.g. the default setting)", flush=True)
        if args.gain_fraction is not None:
            raise ValueError(
                "--gain_fraction needs the baseline model as the reference; to compare settings, give the margins "
                "of the shipping decision in score units (--margin)"
            )

    differences = {}
    per_part = {}
    for part in sorted(solutions):
        solution_scores = solutions[part][1]["ligand_scores"]
        reference_scores = references[part][1]["ligand_scores"]
        if set(solution_scores) != set(reference_scores):
            raise ValueError(f"the solution and the reference on {part} have different ligands")
        overlap = set(differences).intersection(solution_scores)
        if len(overlap) > 0:
            raise ValueError(f"ligands in more than one part (the parts must be different folds): {sorted(overlap)}")
        part_differences = {
            lig: (np.array(solution_scores[lig], dtype=np.float64) - np.array(reference_scores[lig], dtype=np.float64))
            for lig in solution_scores
        }
        differences.update(part_differences)
        per_part[part] = {
            "solution": os.path.abspath(solutions[part][0]),
            "reference": os.path.abspath(references[part][0]),
            "n_ligands": len(part_differences),
            "mean_difference": np.nanmean(np.array(list(part_differences.values())), axis=0).tolist()
            if len(part_differences) > 0
            else [np.nan, np.nan],
        }

    mean = np.nanmean(np.array(list(differences.values())), axis=0).tolist()
    reference_mean = np.nanmean(
        np.array([s for _, res in references.values() for s in res["ligand_scores"].values()], dtype=np.float64),
        axis=0,
    ).tolist()
    if args.gain_fraction is not None:
        random_scores = [s for _, res in references.values() for s in res.get("random_ligand_scores", {}).values()]
        if len(random_scores) == 0:
            raise ValueError("the reference files have no random_ligand_scores (scored with an older version of score)")
        random_mean = np.nanmean(np.array(random_scores, dtype=np.float64), axis=0).tolist()
        gain = [r - b for r, b in zip(reference_mean, random_mean, strict=True)]
        margin = [args.gain_fraction * g for g in gain]
    else:
        random_mean, gain = None, None
        margin = list(args.margin)
    boot = bootstrap(differences, args.n_bootstrap, args.bootstrap_seed)
    superior = [bool(boot["ci97_5"][j][0] > 0) for j in range(len(OBJECTIVES))]
    non_inferior = [bool(boot["ci95"][j][0] > -margin[j]) for j in range(len(OBJECTIVES))]
    # statistical dominance: superior on at least one objective, non-inferior on both
    statistically_dominates = any(superior) and all(non_inferior)
    # the power check: the margin in standard errors, and the multiple the power target needs
    z = NormalDist()
    z_alpha = z.inv_cdf(0.975)
    needed = z_alpha + z.inv_cdf(args.power_target)
    margin_in_se = [m / s if s > 0 else math.inf for m, s in zip(margin, boot["se"], strict=True)]
    power = [z.cdf(k - z_alpha) if math.isfinite(k) else 1.0 for k in margin_in_se]
    out = {
        "objectives": list(OBJECTIVES),
        "reference": "baseline model" if is_baseline_model else "not the baseline model",
        "n_ligands": len(differences),
        "mean_difference": mean,
        "reference_mean": reference_mean,
        "random_mean": random_mean,
        "gain_over_random": gain,
        "gain_fraction": args.gain_fraction,
        "margin": margin,
        "bootstrap": boot,
        "superior": superior,
        "non_inferior": non_inferior,
        "statistically_dominates": statistically_dominates,
        "power_check": {
            "power_target": args.power_target,
            "margin_in_standard_errors": margin_in_se,
            "needed_standard_errors": needed,
            "power_if_exactly_as_good": power,
            "margin_large_enough": [k >= needed for k in margin_in_se],
        },
        "parts": per_part,
    }
    if is_baseline_model and all(part.startswith("fold:") for part in solutions):
        out["decision"] = "final run" if statistically_dominates else "ship the baseline model"
    for j, objective in enumerate(OBJECTIVES):
        low, high = boot["ci95"][j]
        low975, high975 = boot["ci97_5"][j]
        print(
            f"{objective}: mean paired difference {mean[j]:.4f}, 97.5% interval [{low975:.4f}, {high975:.4f}] "
            f"(superior: {superior[j]}), 95% interval [{low:.4f}, {high:.4f}] vs margin -{margin[j]:.4f} "
            f"(non-inferior: {non_inferior[j]}); margin {margin_in_se[j]:.2f} standard errors, "
            f"{needed:.2f} needed for a power of {args.power_target:.0%} (power {power[j]:.0%})",
            flush=True,
        )
    print(
        f"{len(differences)} ligands in {len(solutions)} parts; statistically dominates: {statistically_dominates}",
        flush=True,
    )
    if "decision" in out:
        print(f"decision: {out['decision']}", flush=True)
    write_json(out, args.out)


# ---------------------------------------------------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------------------------------------------------


def add_scoring_arguments(parser):
    parser.add_argument("--data_file", help="the compact datasets written by split (default: the one in the split)")
    parser.add_argument(
        "--direct_database",
        help=f"databases of the GRN with direct ligand-target links, removed per scoring unit (default: {DIRECT_DATABASES})",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--n_candidates",
        help="the number of candidate ligands per dataset for ligand prediction, the true ligand included (fixed "
        "before the first run, after timing a trial)",
        type=int,
        default=30,
    )
    parser.add_argument("--candidate_seed", help="the seed of the candidate ligands", type=int, default=0)
    parser.add_argument(
        "--random_state", help="the seed of the noise in the all-zero columns (fixed)", type=int, default=0
    )


def add_network_arguments(parser):
    parser.add_argument("gr_network_file", help="path to the gr_network file")
    parser.add_argument("lr_network_file", help="path to the lr_network file")
    parser.add_argument("sig_network_file", help="path to the sig_network file")
    parser.add_argument("--split", help="the split (json) written by split", required=True)


def main():
    parser = argparse.ArgumentParser(description="optv3: nested cross-validation of the source weight optimization")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser(
        "split",
        help="the split into evaluation data and folds: check a designed assignment (--assignment), or draw a random "
        "grouped draft for the review (--draft)",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--assignment",
        help="a designed split: a csv, tsv or pandas pickle with a dataset name (--name_column) and a part "
        "(--part_column: evaluation, a fold number 0..K-1, or excluded) per dataset",
    )
    mode.add_argument(
        "--draft",
        help="draw a random grouped split as a first draft; also writes <out>_assignment.csv for the review",
        action="store_true",
    )
    p.add_argument("--part_column", help="the column with the part in --assignment", default="part")
    p.add_argument("--pool", help="a settings file (json or pkl) of the pool", action="append", required=True)
    p.add_argument(
        "--origin", help="the data source of each --pool file (e.g. NicheNetV2, Lignature)", action="append", default=[]
    )
    p.add_argument(
        "--group_by",
        help="--draft only. ligand_and_series: datasets that share a ligand or a series (--group_column) are kept "
        "together; ligand: only datasets that share a ligand",
        choices=("ligand_and_series", "ligand"),
        default="ligand",
    )
    p.add_argument("--metadata", help="a csv, tsv or pandas pickle with metadata of the datasets (series, source)")
    p.add_argument(
        "--name_column", help="the column with the dataset names in --metadata and --assignment", default="name"
    )
    p.add_argument("--group_column", help="--draft only: the column with the series in --metadata", default="dataAcc")
    p.add_argument(
        "--origin_column",
        help="the column with the data source in --metadata (overrides --origin), e.g. database",
        default=None,
    )
    p.add_argument(
        "--eval_fraction", help="--draft only: the share of the ligands in the evaluation data", type=float, default=0.2
    )
    p.add_argument("--n_folds", help="--draft only: the number of folds", type=int, default=5)
    p.add_argument("--seed", help="--draft only: the seed of the draft", type=int, default=0)
    p.add_argument(
        "--out",
        help="the output prefix: <out>.json and <out>_data.pkl (and <out>_assignment.csv with --draft)",
        required=True,
    )
    p.set_defaults(func=run_split)

    p = sub.add_parser("search", help="one search of the nested cross-validation, or the final run")
    p.add_argument("name", help="name of the study (used by optuna and part of the log filename)")
    add_network_arguments(p)
    add_scoring_arguments(p)
    p.add_argument("--outer", help="the held-out fold (0, 1, ...), or 'final' for the final run", required=True)
    p.add_argument("--seed", help="the seed of the GPSampler", type=int, default=0)
    p.add_argument("--n_process", help="the number of worker processes (-1: all cores)", type=int, default=-1)
    p.add_argument("-c", help="continue from an existing log", action=argparse.BooleanOptionalAction)
    p.add_argument("--log_dir", help="directory of the log", default="./log")
    p.add_argument("--id", help="identifier of the log", default="")
    p.add_argument("--n_startup_trials", help="random trials before the GP is used", type=int, default=10)
    p.add_argument(
        "--deterministic_objective",
        help="tell the GP that the scores have no noise (they don't, with a fixed --random_state)",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p.add_argument("--min_trials", help="stopping: the minimum number of trials", type=int, default=500)
    p.add_argument(
        "--window", help="stopping: the number of trials over which the growth is measured", type=int, default=100
    )
    p.add_argument(
        "--min_growth", help="stopping: the minimum relative growth of the hypervolume", type=float, default=0.01
    )
    p.add_argument(
        "--max_trials",
        help="stop after this many completed trials (for tests; default: no maximum)",
        type=int,
        default=None,
    )
    p.set_defaults(func=run_search)

    p = sub.add_parser(
        "select",
        help="choose the solution of a pooled search from the logs of its seeds (one held-out fold or the final run)",
    )
    p.add_argument(
        "log", help="the logs of the seeds of one pooled search (pooled; each seed is also reported)", nargs="+"
    )
    p.add_argument("--name", help="the study name (default: the first study in the log)", default=None)
    p.add_argument("--out", help="the output json", required=True)
    p.add_argument(
        "--wsf_weights",
        help="the weights (target, ligand) of the weighted stress function",
        type=float,
        nargs=2,
        default=(0.25, 0.75),
    )
    p.add_argument(
        "--solution",
        help="the solution of the pooled search: the medoid of the near-optimal trials (the default setting), or the "
        "plain compromise solution (the alternative setting, compared on the held-out folds)",
        choices=("medoid", "compromise"),
        default="medoid",
    )
    p.add_argument(
        "--near_optimal_rule",
        help="dominate_baseline (the plan): the near-optimal trials must also dominate the baseline model; "
        "fallback_to_baseline (versions 3.2 to 3.3, kept to replay them): they needn't, and the baseline model is the "
        "solution if the medoid doesn't dominate it",
        choices=("dominate_baseline", "fallback_to_baseline"),
        default="dominate_baseline",
    )
    p.add_argument(
        "--sigma_trials",
        help="the number of trials scored again to measure the noise of the all-zero columns (the compromise "
        "solution included)",
        type=int,
        default=10,
    )
    p.add_argument(
        "--sigma_random_states",
        help="the other random_state values of the noise measurement (default: the searches' random_state + 1, 2, 3)",
        type=int,
        nargs=3,
        default=None,
    )
    p.add_argument(
        "--sigma_seed", help="the seed of the draw of the trials of the noise measurement", type=int, default=0
    )
    p.add_argument(
        "--n_process", help="worker processes for the noise measurement (-1: all cores)", type=int, default=-1
    )
    p.add_argument(
        "--max_trials",
        help="use only the first n completed trials of each log (to compare runs)",
        type=int,
        default=None,
    )
    p.add_argument("--split", help="the split (default: the one of the search)", default=None)
    for f in ("gr_network_file", "lr_network_file", "sig_network_file", "data_file"):
        p.add_argument(f"--{f}", help=f"override the {f} of the search (e.g. another machine)", default=None)
    p.set_defaults(func=run_select)

    p = sub.add_parser("score", help="score a solution or a baseline on a held-out fold or the evaluation data")
    add_network_arguments(p)
    add_scoring_arguments(p)
    p.add_argument(
        "--on",
        help="fold:k (the held-out fold k), training (all training data, each fold with its own direct links "
        "removed; for the check of the margins before the run) or evaluation",
        required=True,
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--params", help="the output of select (or a json of parameters)")
    group.add_argument(
        "--source_weights", help="a csv of source weights (e.g. nichenetr's optimized_source_weights.csv)"
    )
    p.add_argument(
        "--hyperparameters",
        help="lr_sig_hub gr_hub ltf_cutoff damping_factor (default: NicheNet v2's)",
        type=float,
        nargs=4,
        default=None,
    )
    p.add_argument("--n_bootstrap", type=int, default=1000)
    p.add_argument("--bootstrap_seed", type=int, default=0)
    p.add_argument("--out", help="the output json", required=True)
    p.set_defaults(func=run_score)

    p = sub.add_parser(
        "compare",
        help="statistical dominance, paired per ligand (superior on at least one objective, non-inferior on both): "
        "the shipping decision, the choice between settings, and the check of the margins before the run",
    )
    margins = p.add_mutually_exclusive_group(required=True)
    margins.add_argument(
        "--gain_fraction",
        help="the non-inferiority margins as a fraction of the baseline model's gain over a random ranking, per "
        "objective (0.1 in the plan); fixed before the results are seen",
        type=float,
    )
    margins.add_argument(
        "--margin",
        help="the non-inferiority margins (target, ligand) in score units, e.g. those of the shipping decision when "
        "two settings are compared",
        type=float,
        nargs=2,
    )
    p.add_argument(
        "--power_target",
        help="the power target of the check of the margins (fixed before the run with the margins)",
        type=float,
        default=0.9,
    )
    p.add_argument(
        "--solution", help="the score files of the solutions, one per part (held-out fold)", nargs="+", required=True
    )
    p.add_argument(
        "--baseline",
        help="the score files of the reference, one per part: the baseline model, or the default setting's solutions "
        "when two settings are compared",
        nargs="+",
        required=True,
    )
    p.add_argument(
        "--n_bootstrap",
        help="bootstrap samples for the intervals; the lower bound of the 97.5%% interval is the 1.25th percentile, "
        "so it needs more samples than a standard error",
        type=int,
        default=10000,
    )
    p.add_argument("--bootstrap_seed", type=int, default=0)
    p.add_argument("--out", help="the output json", required=True)
    p.set_defaults(func=run_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
