"""
The report of an optv3 run (run_optimization_optv3.py): the steps after the searches and a PowerPoint presentation
with the slides of the check_log notebooks (check_log_optv2.ipynb of NicheNetPy-notebooks), from the output of the run
alone. The single search of the notebook is the final run here (its seeds pooled), and its validation data are the
held-out folds. The slides follow the procedure, with the notebook's slides in their own order:
1. the searches: a summary per search (stopped, trials without a model, failed trials, time);
2. the held-out folds: the choice of the settings, the solution per fold (training and held-out scores, the baseline
   and reference models), the held-out scores over time compared to the reference model (notebook), the shipping
   decision and the evaluation;
3. the final run: the objectives over time, the Pareto set per time step and the chosen solution over time
   (notebook), the Pareto set with the solutions of select, the near-optimal band in units of the tolerance of its
   test (where it is an area), the parameters over time (per timestep the Pareto front as a box with its median and
   average, the chosen solution and the reference model), and a table of the parameters of the solution per held-out
   fold, of the final run and of the reference model. Trials of the near-optimal band are blue; a special solution in
   it has a blue border.

The input is the directory of a run, $VSC_SCRATCH_VO_USER/nichenetpy/optv3/runs/<name>, with the logs of its searches
in log/ (run_optv3.pbs). Everything else is read from the logs: the scoring units, the seeds, the split, the networks,
the datasets and the scoring options. The output goes to the same directory:

results/   the output of select, score and compare. An output is reused if it was made from the same inputs (code,
           options, trials of the logs, input files; manifest.json keeps them, see Steps), otherwise its step runs
           again and overwrites it: the report can be run again after an interruption (it continues) or after a
           change (it redoes what the change affects):
           - timesteps/: per pooled search and timestep (every --step trials of each search, and the end) the solution
             chosen with the chosen settings from the first trials of its searches (select --max_trials), and for a
             held-out fold its scores on that fold (validation data);
           - the procedure (§9.1 of the optv3 proposal, README.md): the check of the margins (--reference_weights
             against the baseline model on all training data), the solutions of the held-out folds with both weights
             of the stress function, their scores and those of the baseline model on the held-out folds, the choice of
             the settings one at a time (compare with the margins of the shipping decision in score units), the
             shipping decision, the solution of the final run with the chosen settings, and the evaluation of the
             final model (only if it is shipped) and of the baseline model on the evaluation data;
           - the model of --reference_weights (nichenetr's) on the held-out folds and the evaluation data, as a report.
report/    the figures (images/) and the presentation (<name>_report.pptx).

The reference model is not nichenetr's output: this pipeline builds and scores it from the weights of
--reference_weights and NicheNet v2's hyperparameters, like every other model. The slides name it by --reference_label
(the notebook's "NNv2 (R version)").

The timesteps are absolute numbers of trials, the same in every run, so the presentations of different runs can be
compared.
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import defaultdict
from glob import glob
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import colormaps as cm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.util import Cm, Pt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_optimization_optv3 as opt  # noqa: E402


OPTV3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_optimization_optv3.py")
DEFAULT_WSF = ("0.25", "0.75")
ALTERNATIVE_WSF = ("0.5", "0.5")


# ---------------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------------


class Search:
    """One search (one log): its pooled search (scoring), seed and completed trials (in order of completion)."""

    def __init__(self, path):
        self.path = path
        storage = opt.JournalStorage(opt.JournalFileBackend(path, opt.JournalFileOpenLock(path, grace_period=120)))
        self.study = opt.load_study(study_name=storage.get_all_studies()[0].study_name, storage=storage)
        self.args = self.study.user_attrs["args"]
        self.scoring = self.study.user_attrs["scoring"]  # "outer:k" or "final"
        self.seed = self.args["seed"]
        self.trials = opt.completed_trials(self.study)

    def finished(self):
        """Whether the search stopped: converged, or --max_trials reached."""
        if self.args.get("max_trials") is not None and len(self.trials) >= self.args["max_trials"]:
            return True
        with contextlib.redirect_stdout(io.StringIO()):  # convergence prints the hypervolume
            return opt.convergence(self.study, argparse.Namespace(**self.args)) is not None


def label_of(scoring):
    return "final run" if scoring == "final" else f"held-out fold {scoring.split(':')[1]}"


def short_of(scoring):
    return "final" if scoring == "final" else f"outer{scoring.split(':')[1]}"


def read_run(run_dir, allow_unfinished):
    searches = [Search(path) for path in sorted(glob(os.path.join(run_dir, "log", "*.log")))]
    if len(searches) == 0:
        raise ValueError(f"no logs in {os.path.join(run_dir, 'log')}")
    unfinished = [os.path.basename(s.path) for s in searches if not s.finished()]
    if len(unfinished) > 0:
        message = f"{len(unfinished)} searches haven't finished: {unfinished}"
        if not allow_unfinished:
            raise ValueError(message + " (resubmit them, or pass --allow_unfinished)")
        print("warning: " + message, flush=True)
    pooled = defaultdict(list)
    for s in searches:
        pooled[s.scoring].append(s)
    for scoring in pooled:
        pooled[scoring].sort(key=lambda s: s.seed)
    order = sorted(pooled, key=lambda sc: (sc == "final", sc))
    return {sc: pooled[sc] for sc in order}


def search_summary(run):
    """Per search: its completed trials, whether it stopped, its trials scored 0 on all objectives (no model), its
    other trials (failed, or running when its job ended), the time from its first start to its last end (with the
    waits between resubmitted jobs) and the median time of a trial; per pooled search, its searches in order of seed."""
    summary = {}
    for scoring, searches in run.items():
        rows = summary[label_of(scoring)] = []
        for s in searches:
            all_trials = s.study.get_trials(deepcopy=False)
            starts = [t.datetime_start for t in all_trials if t.datetime_start is not None]
            ends = [t.datetime_complete for t in all_trials if t.datetime_complete is not None]
            seconds = [t.user_attrs["seconds"] for t in s.trials if "seconds" in t.user_attrs]
            rows.append(
                {
                    "seed": s.seed,
                    "trials": len(s.trials),
                    "stopped": s.finished(),
                    "zero": sum(all(v == 0 for v in t.values) for t in s.trials),
                    "other": len(all_trials) - len(s.trials),
                    "hours": (max(ends) - min(starts)).total_seconds() / 3600 if len(ends) > 0 else float("nan"),
                    "trial_seconds": float(np.median(seconds)) if len(seconds) > 0 else float("nan"),
                }
            )
    return summary


def scoring_options(search):
    """The options of score that make it score as the search did (networks, split, datasets, scoring)."""
    config = search.study.user_attrs["scorer_config"]
    networks = [config["gr_network_file"], config["lr_network_file"], config["sig_network_file"]]
    options = [
        "--split",
        search.args["split"],
        "--data_file",
        config["data_file"],
        "--n_candidates",
        str(config["n_candidates"]),
        "--candidate_seed",
        str(config["candidate_seed"]),
        "--random_state",
        str(config["random_state"]),
    ]
    for db in config["direct_databases"]:
        options += ["--direct_database", db]
    return networks, options


# ---------------------------------------------------------------------------------------------------------------------
# the steps (run_optimization_optv3.py), each run again only if what its output was made from changed
# ---------------------------------------------------------------------------------------------------------------------

MANIFEST = "manifest.json"
# input files up to this size are identified by their contents, larger ones (networks, the data file) by size and time
HASH_LIMIT = 50 * 2**20


def read_json(path):
    with open(path) as file:
        return json.load(file)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_inside(path, folder):
    folder = os.path.abspath(folder)
    try:
        return os.path.commonpath([os.path.abspath(path), folder]) == folder
    except ValueError:  # on another drive (Windows)
        return False


def code_digest():
    """A hash of the code that computes the results: run_optimization_optv3.py and the nichenetpy package it imports
    (the steps run with this Python, so with this package).
    """
    package = os.path.dirname(os.path.abspath(sys.modules["nichenetpy"].__file__))
    digest = hashlib.sha256()
    for path in [OPTV3, *sorted(glob(os.path.join(package, "**", "*.py"), recursive=True))]:
        digest.update(f"{os.path.basename(path)}:{file_digest(path)};".encode())
    return digest.hexdigest()


class Steps:
    """
    The steps of the report, each a call of run_optimization_optv3.py with its output in results/. An existing output
    is reused if it was made from the same inputs, otherwise the step runs again and overwrites it. The inputs are the
    step's arguments (without --n_process, which doesn't change the result), the code (code_digest), the networks and
    the data file of the search, and every file among the arguments: a log by its search and number of completed
    trials (only by its search if the step reads only its first --max_trials trials, which don't change when the
    search goes on), an output of another step by its contents (so whatever was made from an output that changed runs
    again too), other files by their contents, or size and time if larger than HASH_LIMIT. results/manifest.json keeps
    what every output was made from. A report that was interrupted continues where it stopped; one after a change (the
    code, an option, more trials, another reference model) redoes what the change affects. Outputs that aren't in the
    manifest (written before it existed) are made again.
    """

    def __init__(self, run, results_dir, n_process):
        self.run = run
        self.results = results_dir
        self.n_process = n_process
        first = next(iter(run.values()))[0]
        self.networks, self.options = scoring_options(first)
        self.inputs = [*self.networks, self.options[self.options.index("--data_file") + 1]]
        self.logs = {os.path.abspath(s.path): s for searches in run.values() for s in searches}
        self.code = code_digest()
        manifest = self.path(MANIFEST)
        self.manifest = read_json(manifest) if os.path.exists(manifest) else {}
        self.used = set()

    def path(self, *parts):
        return os.path.join(self.results, *parts)

    def name_of(self, path):
        return os.path.relpath(path, self.results).replace(os.sep, "/")

    def describe(self, arg, whole_logs):
        """An argument as it enters the fingerprint of a step: a file by what identifies its contents."""
        if not os.path.isfile(arg):
            return arg
        path = os.path.abspath(arg)
        if path in self.logs:
            search = self.logs[path]
            trials = search.study.get_trials(deepcopy=False)
            log = {"log": os.path.basename(path), "started": str(trials[0].datetime_start) if trials else None}
            if whole_logs:
                log["completed_trials"] = len(search.trials)
            return log
        if is_inside(path, self.results):
            return {"output": self.name_of(path), "sha256": file_digest(path)}
        stat = os.stat(path)
        if stat.st_size <= HASH_LIMIT:
            return {"file": os.path.basename(path), "sha256": file_digest(path)}
        return {"file": os.path.basename(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def fingerprint(self, args):
        whole_logs = "--max_trials" not in args
        kept = [a for i, a in enumerate(args) if a != "--n_process" and (i == 0 or args[i - 1] != "--n_process")]
        return {
            "code": self.code,
            "inputs": [self.describe(f, whole_logs) for f in self.inputs],
            "args": [self.describe(a, whole_logs) for a in kept],
        }

    def call(self, out, *args):
        name = self.name_of(out)
        self.used.add(name)
        fingerprint = self.fingerprint(args)
        if os.path.exists(out):
            if self.manifest.get(name) == fingerprint:
                return read_json(out)
            reason = "made from other inputs" if name in self.manifest else "not in the manifest"
            print(f"{name}: {reason} (code, options, trials or input files), run again", flush=True)
        subprocess.run([sys.executable, OPTV3, *args, "--out", out], check=True)
        self.manifest[name] = fingerprint
        opt.write_json(self.manifest, self.path(MANIFEST))
        return read_json(out)

    def unused(self):
        """The outputs in results/ that this report didn't use: left from an earlier report (e.g. of other settings)."""
        names = {self.name_of(p) for p in glob(self.path("**", "*.json"), recursive=True)}
        return sorted(names - self.used - {MANIFEST})

    def select(self, out, scoring, *options):
        logs = [s.path for s in self.run[scoring]]
        return self.call(out, "select", *logs, "--n_process", str(self.n_process), *options)

    def score(self, out, on, *options):
        return self.call(out, "score", *self.networks, *self.options, "--on", on, *options)

    def compare(self, out, solutions, references, *options):
        return self.call(out, "compare", "--solution", *solutions, "--baseline", *references, *options)


def outer_folds(run):
    return [sc for sc in run if sc != "final"]


def fold_of(scoring):
    return f"fold:{scoring.split(':')[1]}"


def timesteps_of(run, step):
    """The timesteps (numbers of trials) shared by all pooled searches: every `step` trials, up to the shortest
    search; the end (all trials) is added as None."""
    shortest = min(len(s.trials) for searches in run.values() for s in searches)
    return [*range(step, shortest, step), None]


def t_label(t):
    return "end" if t is None else str(t)


def settings_tag(settings):
    # e.g. "wsf0.25-0.75_medoid", so the timesteps of other settings are kept apart
    return f"wsf{'-'.join(str(w) for w in settings['wsf_weights'])}_{settings['solution']}"


def run_timesteps(steps, run, timesteps, settings):
    """Per pooled search and timestep the solution (with the chosen settings), and per held-out fold its scores
    there."""
    chosen = {}
    wsf = [str(w) for w in settings["wsf_weights"]]
    for scoring in run:
        chosen[scoring] = []
        for t in timesteps:
            name = f"{short_of(scoring)}_t{t_label(t)}_{settings_tag(settings)}"
            options = ["--wsf_weights", *wsf, "--solution", settings["solution"]]
            if t is not None:
                options += ["--max_trials", str(t)]
            print(f"timestep {t_label(t)}: {label_of(scoring)}", flush=True)
            sel = steps.select(steps.path("timesteps", f"{name}.json"), scoring, *options)
            scores = None
            if scoring != "final":
                scores = steps.score(
                    steps.path("timesteps", f"{name}_scores.json"),
                    fold_of(scoring),
                    "--params",
                    steps.path("timesteps", f"{name}.json"),
                )
            chosen[scoring].append({"t": t, "select": sel, "scores": scores})
    return chosen


def run_procedure(steps, run, reference_weights, gain_fraction, power_target, evaluate_final):
    """The steps of the procedure after the searches, as in README.md (steps 2 and 4 to 7)."""
    p = steps.path
    folds = outer_folds(run)
    out = {"folds": folds}
    gain = ["--gain_fraction", str(gain_fraction), "--power_target", str(power_target)]
    # the check of the margins (before the run in the procedure; here as a record)
    if reference_weights is not None:
        out["reference_training"] = steps.score(
            p("reference_training.json"), "training", "--source_weights", reference_weights
        )
        steps.score(p("baseline_training.json"), "training")
        out["margin_check"] = steps.compare(
            p("margin_check.json"), [p("reference_training.json")], [p("baseline_training.json")], *gain
        )
    # the solutions of the held-out folds with both weights of the stress function, and the scores on the folds
    for k, scoring in enumerate(folds):
        s = short_of(scoring)
        for tag, wsf in (("wsf_default", DEFAULT_WSF), ("wsf_alternative", ALTERNATIVE_WSF)):
            steps.select(p(f"{s}_{tag}.json"), scoring, "--wsf_weights", *wsf, "--solution", "medoid")
            steps.score(p(f"{s}_{tag}_scores.json"), fold_of(scoring), "--params", p(f"{s}_{tag}.json"))
        steps.score(p(f"baseline_{s}_scores.json"), fold_of(scoring))
        if reference_weights is not None:
            steps.score(p(f"reference_{s}_scores.json"), fold_of(scoring), "--source_weights", reference_weights)

    def files(tag):
        return [p(f"{short_of(sc)}_{tag}_scores.json") for sc in folds]

    baseline_files = [p(f"baseline_{short_of(sc)}_scores.json") for sc in folds]
    # the margins of the shipping decision in score units (they depend only on the baseline model's scores)
    margins = steps.compare(p("compare_wsf_default_vs_baseline.json"), files("wsf_default"), baseline_files, *gain)
    margin = [str(m) for m in margins["margin"]]
    # the choice of the settings, one at a time: the weights, then (with the chosen weights) the solution
    out["compare_wsf"] = steps.compare(
        p("compare_wsf.json"), files("wsf_alternative"), files("wsf_default"), "--margin", *margin
    )
    use_alternative = out["compare_wsf"]["statistically_dominates"]
    wsf, wsf_tag = (ALTERNATIVE_WSF, "wsf_alternative") if use_alternative else (DEFAULT_WSF, "wsf_default")
    for scoring in folds:
        s = short_of(scoring)
        steps.select(p(f"{s}_{wsf_tag}_compromise.json"), scoring, "--wsf_weights", *wsf, "--solution", "compromise")
        steps.score(
            p(f"{s}_{wsf_tag}_compromise_scores.json"), fold_of(scoring), "--params", p(f"{s}_{wsf_tag}_compromise.json")
        )
    out["compare_solution"] = steps.compare(
        p("compare_solution.json"), files(f"{wsf_tag}_compromise"), files(wsf_tag), "--margin", *margin
    )
    solution = "compromise" if out["compare_solution"]["statistically_dominates"] else "medoid"
    chosen_tag = f"{wsf_tag}_compromise" if solution == "compromise" else wsf_tag
    out["settings"] = {"wsf_weights": [float(w) for w in wsf], "solution": solution}
    # the shipping decision
    out["shipping"] = steps.compare(p("compare_shipping.json"), files(chosen_tag), baseline_files, *gain)
    out["decision"] = out["shipping"]["decision"]
    # the final run with the chosen settings, and the evaluation
    if "final" in run:
        out["final"] = steps.select(p("final.json"), "final", "--wsf_weights", *wsf, "--solution", solution)
        out["evaluation"] = {"baseline model": steps.score(p("baseline_evaluation_scores.json"), "evaluation")}
        if out["decision"] == "final run" or evaluate_final:
            out["evaluation"]["final model"] = steps.score(
                p("final_evaluation_scores.json"), "evaluation", "--params", p("final.json")
            )
        if reference_weights is not None:
            out["evaluation"]["reference model"] = steps.score(
                p("reference_evaluation_scores.json"), "evaluation", "--source_weights", reference_weights
            )
    out["chosen_tag"] = chosen_tag
    out["reference_held_out"] = (
        [p(f"reference_{short_of(sc)}_scores.json") for sc in folds] if reference_weights is not None else None
    )
    out["baseline_held_out"] = baseline_files
    # per held-out fold: the solution with the chosen settings (its training scores and parameters), its scores on the
    # fold, and those of the baseline and reference models (all computed above)
    out["per_fold"] = [
        {
            "scoring": sc,
            "selection": read_json(p(f"{short_of(sc)}_{chosen_tag}.json")),
            "held_out": read_json(p(f"{short_of(sc)}_{chosen_tag}_scores.json")),
            "baseline": read_json(p(f"baseline_{short_of(sc)}_scores.json")),
            "reference": read_json(p(f"reference_{short_of(sc)}_scores.json")) if reference_weights is not None else None,
        }
        for sc in folds
    ]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------------------------------------------


def database_info(search):
    """The database of every source, and the groups of databases whose weights share a scale (weight_groups)."""
    config = search.study.user_attrs["scorer_config"]
    database_of = {}
    lr_sig_sources = set()
    for key in ("lr_network_file", "sig_network_file", "gr_network_file"):
        df = pd.read_csv(config[key], usecols=["source", "database"], dtype="category").drop_duplicates()
        sources = df["source"].tolist()
        database_of.update(zip(sources, df["database"].tolist(), strict=True))
        if key != "gr_network_file":
            lr_sig_sources.update(sources)
    # as weight_groups of run_optimization_optv3.py
    databases = search.study.user_attrs["databases"]
    lr_sig = {database_of[s] for s in lr_sig_sources}
    gr = {db for s, db in database_of.items() if s not in lr_sig_sources}
    lr_sig, gr = sorted(lr_sig.intersection(databases)), sorted(gr.intersection(databases))
    groups = [sorted(databases)] if len(set(lr_sig) & set(gr)) > 0 else [g for g in (lr_sig, gr) if len(g) > 0]
    return database_of, groups


# the median hyperparameters of NicheNet v2 (R version), next to their averages (NNV2_HYPERPARAMETERS)
NNV2_MEDIAN_HYPERPARAMETERS = {
    "lr_sig_hub": 0.08502071,
    "gr_hub": 0.05254573,
    "ltf_cutoff": 0.91966693,
    "damping_factor": 0.83007930,
}


def reference_parameters(reference_weights, database_of, groups):
    """The model of --reference_weights (one weight per source) as parameters of the search, for the average and the
    median weight of nichenetr (columns avg_weight and median_weight; a file with one weight column gives both): per
    database the mean weight of its sources, normalized like the solutions; the hyperparameters of NicheNet v2."""
    df = pd.read_csv(reference_weights)
    out = {}
    for kind, column, hyperparameters in (
        ("average", "avg_weight", opt.NNV2_HYPERPARAMETERS),
        ("median", "median_weight", NNV2_MEDIAN_HYPERPARAMETERS),
    ):
        if column not in df.columns:
            column, hyperparameters = df.columns[1], opt.NNV2_HYPERPARAMETERS
        per_db = defaultdict(list)
        for source, weight in zip(df[df.columns[0]].tolist(), df[column].tolist(), strict=True):
            if source in database_of:
                per_db[database_of[source]].append(float(weight))
        params = {db: float(np.mean(ws)) for db, ws in per_db.items()}
        out[kind] = opt.normalize_weights(
            {**params, **hyperparameters}, [[db for db in g if db in params] for g in groups]
        )
    return out


# ---------------------------------------------------------------------------------------------------------------------
# figures (as in check_log_optv2.ipynb of NicheNetPy-notebooks)
# ---------------------------------------------------------------------------------------------------------------------


def title_of(objective):
    # "target_aupr_corrected" -> "target prediction AUPR (corrected)"
    pred, metric = objective.split("_", 1)
    metric = {"aupr_corrected": "AUPR (corrected)", "auroc": "AUROC", "ndcg": "NDCG"}.get(metric, metric.upper())
    return f"{pred} prediction {metric}"


def file_part_of(objective):
    pred, metric = objective.split("_", 1)
    return f"{pred}_prediction_{metric}"


def savefig(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, bbox_inches="tight")
    plt.close("all")
    return path


def pooled_front(searches, t):
    """The trials of a pooled search with each search truncated to its first t trials (all if t is None), the
    baseline model once, and the indices of its Pareto front."""
    trials = []
    for j, s in enumerate(searches):
        for trial in s.trials if t is None else s.trials[:t]:
            if j > 0 and trial.user_attrs.get("baseline", False):
                continue
            trials.append(trial)
    values = np.array([trial.values for trial in trials], dtype=np.float64)
    return trials, values, opt.pareto_front(values)


def parameter_grid(title, n):
    # as in the notebook: 8 columns, no ticks
    ncols = 8
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(15, 12), squeeze=False)
    fig.suptitle(title, x=3, y=2.2, fontsize=24)
    fig.set_size_inches(4, 6)
    plt.subplots_adjust(top=2, right=6)
    for ax in axs.flat:
        ax.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labeltop=False,
            labelleft=False,
            labelright=False,
        )
    return axs


def labelled_trials(searches, selection):
    """The trials of the pooled search (as pooled_front, all trials) and their labels in select's output, "log k trial
    n" with k the position of the search's log in the selection's logs."""
    log_of = {os.path.basename(path): k for k, path in enumerate(selection["logs"])}
    trials, labels = [], []
    for j, s in enumerate(searches):
        for trial in s.trials:
            if j > 0 and trial.user_attrs.get("baseline", False):
                continue
            trials.append(trial)
            labels.append(f"log {log_of[os.path.basename(s.path)]} trial {trial.number}")
    return trials, labels


def trial_of(choice):
    """The trial label of a solution of select, e.g. "log 2 trial 84" of "medoid (log 2 trial 84)"; None if the
    solution is not a trial (the baseline model when no trial dominates it)."""
    label = choice.split("(")[-1].rstrip(")")
    return label if label.startswith("log ") else None


# the width of the blue border of a special solution in the near-optimal band, in points
RING = 1.6
NEAR_OPTIMAL_COLOR = "tab:blue"


def special_marker(ax, x, y, marker, color, size, near_optimal):
    """A special solution: its marker; in the near-optimal band with a blue border inside its outline (the marker in
    blue at full size and in its own colour on top, smaller), so it is exactly as large as without the border."""
    if near_optimal:
        ax.plot(x, y, marker, color=NEAR_OPTIMAL_COLOR, markersize=size, markeredgewidth=0, zorder=4)
        ax.plot(x, y, marker, color=color, markersize=size - 2 * RING, markeredgewidth=0, zorder=4)
    else:
        ax.plot(x, y, marker, color=color, markersize=size, markeredgewidth=0, zorder=4)


def legend_marker(marker, color, size):
    return Line2D([], [], marker=marker, color=color, markersize=size, markeredgewidth=0, linestyle="none")


def special_solutions(trials, labels, selection, procedure, objectives, reference_label):
    """The special solutions: (legend label, values, marker, colour, size, in the near-optimal band); drawn in this
    order, so the chosen solution is on top. The reference model is not a trial, so not in the band. Without a band
    (the plain compromise solution or the baseline model was chosen) none is in the band, and without the compromises
    (the baseline model was chosen because no trial dominates it) they are left out."""
    band = {t["trial"] for t in selection.get("near_optimal_trials", [])}
    baseline = [label for trial, label in zip(trials, labels, strict=True) if trial.user_attrs.get("baseline", False)]
    weights = " / ".join(f"{w:g}" for w in selection["wsf_weights"])
    special = [("baseline model", selection["baseline_model"], "^", "black", 8, len(baseline) > 0 and baseline[0] in band)]
    if "reference_training" in procedure:
        special.append((f"reference model ({reference_label})", procedure["reference_training"]["values"], "*",
                        "tab:orange", 14, False))  # fmt: skip
    if "compromise_solution" in selection:
        special += [
            (f"compromise (stress function {weights})", selection["compromise_solution"]["values"], "D", "tab:green",
             8, selection["compromise_solution"]["trial"] in band),
            ("compromise (equal weights)", selection["equal_weights_compromise"]["values"], "s", "tab:purple", 7,
             selection["equal_weights_compromise"]["trial"] in band),
        ]  # fmt: skip
    special.append((f"chosen: {selection['final']['choice']}", selection["final"]["values"], "X", "red", 11,
                    trial_of(selection["final"]["choice"]) in band))  # fmt: skip
    return special


def pareto_set_figures(final_searches, procedure, objectives, reference_label, image_dir):
    """The Pareto set of the final run, per pair of objectives: all trials (seeds pooled), the Pareto front, the trials
    of the near-optimal band in blue, and the special solutions (the compromises, the chosen solution, the baseline
    and reference models), each with its own symbol and with a blue border if it is in the band; left all trials,
    right zoomed in on the front. No band if the plain compromise solution or the baseline model was chosen (select
    then stops before it)."""
    selection = procedure["final"]
    trials, labels = labelled_trials(final_searches, selection)
    values = np.array([trial.values for trial in trials], dtype=np.float64)
    front = np.asarray(opt.pareto_front(values), dtype=np.intp)
    has_band = "near_optimal_trials" in selection
    band_labels = {t["trial"] for t in selection.get("near_optimal_trials", [])}
    band = np.array([label in band_labels for label in labels])
    on_front = np.zeros(len(trials), dtype=bool)
    on_front[front] = True
    special = special_solutions(trials, labels, selection, procedure, objectives, reference_label)
    paths = []
    for a, b in combinations(range(len(objectives)), 2):
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax in axs:
            ax.plot(values[:, a], values[:, b], ".", color="lightgray", markersize=3)
            order = front[np.argsort(values[front, a])]
            ax.plot(values[order, a], values[order, b], "o-", color="black", markersize=3, linewidth=0.8)
            # the trials of the band in blue, those on the front as large as the front's dots
            off = band & ~on_front
            ax.plot(values[off, a], values[off, b], ".", color=NEAR_OPTIMAL_COLOR, markersize=3, zorder=3)
            on = band & on_front
            ax.plot(values[on, a], values[on, b], "o", color=NEAR_OPTIMAL_COLOR, markersize=3, zorder=3)
            for _, vals, marker, color, size, near_optimal in special:
                special_marker(ax, vals[a], vals[b], marker, color, size, near_optimal)
            ax.set_xlabel(title_of(objectives[a]))
            ax.set_ylabel(title_of(objectives[b]))
        # zoom: the front and the solutions of select (the baseline and reference models can lie far outside)
        zoomed = np.vstack([values[front], values[band]] + [
            np.array(vals, dtype=np.float64) for label, vals, *_ in special if not label.startswith(("baseline", "reference"))
        ])  # fmt: skip
        for ax_dim, k in ((axs[1].set_xlim, a), (axs[1].set_ylim, b)):
            low, high = zoomed[:, k].min(), zoomed[:, k].max()
            pad = max(0.1 * (high - low), 0.002)
            ax_dim(low - pad, high + pad)
        axs[0].set_title("all trials")
        axs[1].set_title("zoomed in on the Pareto front")
        handles = [
            legend_marker("o", "lightgray", 3),
            Line2D([], [], marker="o", color="black", markersize=3, linewidth=0.8),
            *([legend_marker("o", NEAR_OPTIMAL_COLOR, 3)] if has_band else []),
            *(legend_marker(marker, color, size) for _, _, marker, color, size, _ in special),
        ]
        names = ["all trials (seeds pooled)", "Pareto front", *([near_optimal_name(selection)] if has_band else []),
                 *(label for label, *_ in special)]  # fmt: skip
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
        fig.suptitle("Pareto set of the final run")
        fig.tight_layout()
        name = f"pareto_set_final_{file_part_of(objectives[a])}_{file_part_of(objectives[b])}.png"
        paths.append(savefig(os.path.join(image_dir, name)))
    return paths


def near_optimal_name(selection):
    n = len(selection["near_optimal_trials"])
    return f"near-optimal band ({n} trials)"


def band_figures(final_searches, procedure, objectives, reference_label, image_dir):
    """The near-optimal band of the final run, per pair of objectives: per trial and objective the mean of the
    per-ligand differences with the compromise solution in units of its tolerance sqrt(SE(d)^2 + 2 sigma^2), the test
    of select (step 3). In these units the band is the area where every objective is at least -1 (exactly for 2
    objectives; with more, a trial must also pass on the objectives not shown); trials that pass but don't dominate
    the baseline model (--near_optimal_rule dominate_baseline) are left out of it. Nothing if select was given sigma
    (it is then not in its output)."""
    selection = procedure["final"]
    if "sigma" not in selection:
        print("warning: no sigma in the selection of the final run: no slide of the near-optimal band", flush=True)
        return []
    trials, labels = labelled_trials(final_searches, selection)
    compromise = trials[labels.index(selection["compromise_solution"]["trial"])]
    mean, se, _ = opt.paired_differences(trials, compromise.user_attrs["ligand_scores"])
    sigma = np.asarray(selection["sigma"]["sigma"], dtype=np.float64)
    z = mean / np.sqrt(se**2 + 2 * sigma**2)
    band_labels = {t["trial"] for t in selection["near_optimal_trials"]}
    left_out_labels = set(selection["band_left_out"])
    band = np.array([label in band_labels for label in labels])
    left_out = np.array([label in left_out_labels for label in labels])
    # the test recomputed here gives select's band (a check of the labels and the units)
    passes = {label for label, zi in zip(labels, z, strict=True) if np.all(zi >= -1)}
    passes.add(selection["compromise_solution"]["trial"])
    if passes != band_labels | left_out_labels | {selection["compromise_solution"]["trial"]}:
        print("warning: the recomputed near-optimal band differs from select's", flush=True)
    special = [
        s for s in special_solutions(trials, labels, selection, procedure, objectives, reference_label)
        if s[0].startswith(("compromise (stress", "chosen"))
    ]  # fmt: skip
    # the trials of the compromise and the chosen solution (the same trial with --solution compromise)
    where = [selection["compromise_solution"]["trial"], trial_of(selection["final"]["choice"])]
    paths = []
    for a, b in combinations(range(len(objectives)), 2):
        fig, ax = plt.subplots(figsize=(7, 6))
        top = max(1.5, float(np.nanmax(z[band | left_out][:, [a, b]])) + 0.5)
        lim = (-4.0, top)
        ax.add_patch(Rectangle((-1, -1), top + 1, top + 1, color=NEAR_OPTIMAL_COLOR, alpha=0.12, linewidth=0))
        ax.axvline(-1, color=NEAR_OPTIMAL_COLOR, linewidth=1, linestyle="--")
        ax.axhline(-1, color=NEAR_OPTIMAL_COLOR, linewidth=1, linestyle="--")
        shown = np.all((z[:, [a, b]] >= lim[0]) & (z[:, [a, b]] <= lim[1]), axis=1)
        other = shown & ~band & ~left_out
        ax.plot(z[other, a], z[other, b], ".", color="lightgray", markersize=4)
        ax.plot(z[left_out, a], z[left_out, b], ".", color="dimgray", markersize=4)
        ax.plot(z[band, a], z[band, b], ".", color=NEAR_OPTIMAL_COLOR, markersize=4, zorder=3)
        for (_, _, marker, color, size, near_optimal), label in zip(special, where, strict=True):
            if label in labels:
                i = labels.index(label)
                special_marker(ax, z[i, a], z[i, b], marker, color, size, near_optimal)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel(f"{title_of(objectives[a])}: (trial - compromise) / tolerance")
        ax.set_ylabel(f"{title_of(objectives[b])}: (trial - compromise) / tolerance")
        ax.set_title("near-optimal band of the final run\ntolerance = sqrt(SE(d)^2 + 2 sigma^2) per trial and objective")
        handles = [
            Patch(color=NEAR_OPTIMAL_COLOR, alpha=0.12),
            legend_marker("o", "lightgray", 4),
            legend_marker("o", NEAR_OPTIMAL_COLOR, 4),
            *([legend_marker("o", "dimgray", 4)] if left_out.any() else []),
            *(legend_marker(marker, color, size) for _, _, marker, color, size, _ in special),
        ]
        names = [
            "near-optimal: at least -1 on every objective",
            f"other trials ({int((~shown).sum())} of {len(trials)} lie outside the view)",
            near_optimal_name(selection),
            *(["passes, but doesn't dominate the baseline model"] if left_out.any() else []),
            *(label for label, *_ in special),
        ]
        ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
        name = f"near_optimal_band_final_{file_part_of(objectives[a])}_{file_part_of(objectives[b])}.png"
        paths.append(savefig(os.path.join(image_dir, name)))
    return paths


def make_figures(
    run, chosen, procedure, timesteps, objectives, parameter_names, groups, reference_params, reference_label, image_dir
):
    """The figures of the notebook. Its single search is the final run here (its seeds pooled), and its validation
    data are the held-out folds: the solutions of the held-out folds on their folds, pooled over the folds."""
    images = {}
    final_searches = run["final"]
    final_chosen = chosen["final"]
    xticks = (range(1, len(timesteps) + 1), [t_label(t) for t in timesteps])
    obj_cm = cm["gist_rainbow"]

    # objectives over time (every seed of the final run)
    for i in range(len(objectives)):
        plt.title("objectives over time")
        ax = plt.gca()
        ax.set_xlabel("iteration")
        ax.set_ylabel("score")
        for s in final_searches:
            plt.plot(
                list(range(len(s.trials))),
                [trial.values[i] for trial in s.trials],
                ".",
                markersize=1,
                color=obj_cm(i / len(objectives)),
            )
    plt.legend(
        [Patch(color=obj_cm(i / len(objectives))) for i in range(len(objectives))],
        objectives,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.0,
    )
    images["iterations"] = savefig(os.path.join(image_dir, "objectives_iterations.png"))

    # Pareto set over time, with the chosen solution
    fronts = [pooled_front(final_searches, t) for t in timesteps]
    images["boxplots"] = []
    for j, objective in enumerate(objectives):
        plt.boxplot([values[front, j] for _, values, front in fronts], flierprops={"marker": ".", "markersize": 2})
        for i, c in enumerate(final_chosen):
            plt.plot(i + 1, c["select"]["final"]["values"][j], "rx")
        plt.title(title_of(objective))
        ax = plt.gca()
        ax.set_xlabel("timestep")
        ax.set_ylabel("score")
        plt.xticks(*xticks)
        images["boxplots"].append(savefig(os.path.join(image_dir, f"{file_part_of(objective)}_boxplot.png")))

    # objectives for the chosen solution in the same plot
    for j in range(len(objectives)):
        plt.plot(list(range(1, len(final_chosen) + 1)), [c["select"]["final"]["values"][j] for c in final_chosen])
    plt.title("objectives_chosen_solution")
    ax = plt.gca()
    ax.set_xlabel("timestep")
    ax.set_ylabel("score")
    plt.xticks(*xticks)
    plt.legend(objectives)
    images["chosen"] = savefig(os.path.join(image_dir, "objectives_chosen_solution.png"))

    # the Pareto set of the final run (all its trials, seeds pooled), with the solutions of select
    images["pareto_set"] = pareto_set_figures(final_searches, procedure, objectives, reference_label, image_dir)
    # the near-optimal band of the final run, in units of the tolerance of select's test
    images["band"] = band_figures(final_searches, procedure, objectives, reference_label, image_dir)

    # objective scores over time compared to the reference model, on the held-out folds
    def pooled_mean(results):
        ligand_scores = {}
        for res in results:
            if isinstance(res, str):
                with open(res) as file:
                    res = json.load(file)
            ligand_scores.update(res["ligand_scores"])
        return np.nanmean(np.array(list(ligand_scores.values()), dtype=np.float64), axis=0)

    folds = outer_folds(run)
    hist = [pooled_mean([chosen[sc][i]["scores"] for sc in folds]) for i in range(len(timesteps))]
    obj_reference = pooled_mean(procedure["reference_held_out"]) if procedure["reference_held_out"] else None
    images["compared"] = []
    for j, objective in enumerate(objectives):
        plt.plot(list(range(1, len(hist) + 1)), [e[j] for e in hist])
        if obj_reference is not None:
            plt.hlines(y=[obj_reference[j]], xmin=1, xmax=len(hist), colors=["r"], linestyles=["--"])
        plt.title(title_of(objective))
        plt.xticks(*xticks)
        images["compared"].append(
            savefig(os.path.join(image_dir, "obj_hist_compared_to_reference", f"{file_part_of(objective)}.png"))
        )

    # source weights over time compared to the reference model: the weights of the databases, normalized
    def normalized(trial):
        return opt.normalize_weights(trial.params, groups)

    sws_hist = {
        name: [[normalized(trials[f])[name] for f in front] for trials, _, front in fronts] for name in parameter_names
    }
    images["parameters_over_time"] = parameters_over_time_figure(
        sws_hist, [c["select"]["final"]["normalized_params"] for c in final_chosen], reference_params,
        reference_label, image_dir,
    )  # fmt: skip
    # the parameters of the solution of every held-out fold and of the final run (chosen settings)
    images["parameters_per_fold"] = parameters_per_fold_figure(
        procedure, parameter_names, reference_params, reference_label, image_dir
    )
    return images


# colours and symbols of the parameter figures: the chosen solution as in the Pareto set slide, the reference model in
# its colour there
REFERENCE_COLOR = "tab:orange"


def reference_kinds(reference_params):
    """The versions of the reference model as (kind in reference_params, line style, label): the average weights (as
    nichenetr's avg_weight), and the median weights if they differ anywhere (median_weight)."""
    if reference_params is None:
        return []
    average, median = reference_params["average"], reference_params["median"]
    if average.keys() == median.keys() and all(np.isclose(average[k], median[k]) for k in average):
        return [("average", "--", "reference model")]
    return [("average", "--", "reference model (average weights)"), ("median", ":", "reference model (median weights)")]


def parameters_over_time_figure(sws_hist, chosen_params, reference_params, reference_label, image_dir):
    """Per parameter and timestep of the final run: the distribution over the Pareto front (box, thick median), its
    average (white diamond), the chosen solution (red x), and the reference model (dashed line)."""
    kinds = reference_kinds(reference_params)
    axs = parameter_grid("parameters over time (final run)", len(sws_hist))
    for i, (name, hist) in enumerate(sws_hist.items()):
        ax = axs[i // 8, i % 8]
        # a thick median, and room below 0 and above 1: a box of only 0s or 1s shows as a bar inside the frame
        ax.boxplot(
            hist,
            flierprops={"marker": ".", "markersize": 2},
            medianprops={"linewidth": 3, "color": "black"},
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 5},
        )
        positions = range(1, len(hist) + 1)
        ax.plot(positions, [params[name] for params in chosen_params], "x", color="red", markersize=8,
                markeredgewidth=2, zorder=4)  # fmt: skip
        for kind, style, _ in kinds:
            if name in reference_params[kind]:
                ax.axhline(reference_params[kind][name], color=REFERENCE_COLOR, linestyle=style, linewidth=2, zorder=0)
        ax.set_title(name, fontdict={"fontsize": 9})
        ax.set_ylim([-0.05, 1.05])
    styles = {style: label for _, style, label in kinds}
    handles = [
        Patch(facecolor="white", edgecolor="black"),
        Line2D([], [], color="black", linewidth=3),
        Line2D([], [], marker="D", markerfacecolor="white", markeredgecolor="black", linestyle=""),
        Line2D([], [], marker="x", color="red", markeredgewidth=2, linestyle=""),
        *(Line2D([], [], color=REFERENCE_COLOR, linestyle=style, linewidth=2) for style in styles),
    ]
    labels = [
        "Pareto front: middle half and whiskers",
        "Pareto front: median",
        "Pareto front: average",
        "chosen solution",
        *(label.replace("reference model", f"reference model ({reference_label})") for label in styles.values()),
    ]
    fig = axs[0, 0].figure
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(3, 2.11), ncol=len(labels), fontsize=14, frameon=False)
    fig.text(3, -0.05, "x axis: the timesteps (trials per search) left to right, the last one the end of the search",
             ha="center", fontsize=14)  # fmt: skip
    return savefig(os.path.join(image_dir, "parameters_over_time.png"))


def parameters_per_fold_figure(procedure, parameter_names, reference_params, reference_label, image_dir):
    """A table of the parameters (rows) of the solution of each held-out fold, of the final run and of the reference
    model (columns), the cells coloured by value: how much the solution changes with the training data."""
    columns = [f"held-out\nfold {k}" for k in range(len(procedure["per_fold"]))]
    values = [[f["selection"]["final"]["normalized_params"][name] for name in parameter_names]
              for f in procedure["per_fold"]]  # fmt: skip
    columns.append("final run")
    values.append([procedure["final"]["final"]["normalized_params"][name] for name in parameter_names])
    n_solutions = len(columns)
    for kind, _, label in reference_kinds(reference_params):
        columns.append(label.replace("reference model", "reference").replace(" (", "\n("))
        values.append([reference_params[kind].get(name, np.nan) for name in parameter_names])
    table = np.array(values, dtype=np.float64).T
    fig, ax = plt.subplots(figsize=(1.2 * len(columns) + 3, 0.38 * len(parameter_names) + 1.6))
    image = ax.imshow(table, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(table):
        if not np.isnan(v):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if v > 0.6 else "black")
    # white lines between the held-out folds, the final run and the reference model
    for x in (n_solutions - 1.5, n_solutions - 0.5):
        if x < len(columns) - 0.5:
            ax.axvline(x, color="white", linewidth=4)
    ax.set_xticks(range(len(columns)), columns, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(parameter_names)), parameter_names, fontsize=9)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="value (database weights normalized per group)")
    reference = f"; reference: the reference model ({reference_label})" if reference_params is not None else ""
    ax.set_title(f"parameters of the solution per held-out fold and of the final run (chosen settings){reference}",
                 fontsize=11, pad=40)  # fmt: skip
    return savefig(os.path.join(image_dir, "parameters_per_fold.png"))


# ---------------------------------------------------------------------------------------------------------------------
# the presentation (as in check_log_optv2.ipynb)
# ---------------------------------------------------------------------------------------------------------------------


def add_title(pres, slide, text, font_size=14):
    textbox = slide.shapes.add_textbox(left=0, top=0, width=pres.slide_width, height=Cm(1))
    textbox.vertical_anchor = MSO_ANCHOR.TOP
    textbox.text_frame.auto_size = MSO_AUTO_SIZE.SHAPE_TO_FIT_TEXT
    title = textbox.text_frame.paragraphs[0]
    title.text = text
    title.font.size = Pt(font_size)
    title.font.bold = True
    title.alignment = PP_ALIGN.CENTER
    return textbox


def fit_imgs(pres, imgs, rows, title_textbox=None):
    """The images in a grid of `rows` rows (filled row by row), as large as fits on the slide, centred. In the
    notebook an image was as wide as the slide, so a 4:3 figure ran off the bottom of the 16:9 slide."""
    top = 0 if title_textbox is None else title_textbox.height
    height = pres.slide_height - top
    cols = int(np.ceil(len(imgs) / rows))
    ratio = imgs[0].width / imgs[0].height
    img_height = min(int(height / rows), int(pres.slide_width / cols / ratio))
    img_width = int(ratio * img_height)
    left = int((pres.slide_width - cols * img_width) / 2)
    top += int((height - rows * img_height) / 2)
    for i, img in enumerate(imgs):
        img.height = img_height
        img.width = img_width
        img.left = left + (i % cols) * img_width
        img.top = top + (i // cols) * img_height


def picture_slide(pres, paths, rows=1, title=None):
    slide = pres.slides.add_slide(pres.slide_layouts[6])
    textbox = None if title is None else add_title(pres, slide, title)
    fit_imgs(pres, [slide.shapes.add_picture(path, 0, 0) for path in paths], rows, textbox)


GREEN = RGBColor(0xC6, 0xEF, 0xCE)
RED = RGBColor(0xFF, 0xC7, 0xCE)
HEADING = RGBColor(0x1F, 0x4E, 0x79)


def text_width(text, font_size, bold=False):
    """The width of a line of text, roughly (the default font's character widths in units of the font size: narrow
    characters, digits, capitals, other characters), with some slack for where the line breaks between words."""
    em = sum(
        0.23 if c == " " else 0.25 if c in ".,:;'!|il" else 0.33 if c in "/()[]-" else 0.51 if c.isdigit()
        else 0.6 if c.isupper() else 0.47
        for c in text
    )  # fmt: skip
    return Pt(font_size * em * (1.05 if bold else 1.0) * 1.05)


def add_table(slide, left, top, width, header, rows, widths, font_size=7, fills=None):
    """A table at (left, top): the header and the rows (lists of strings), the columns as wide as the relative
    `widths`, `fills` a {(row, column): colour} of the body cells. Each row is as high as its cell with the most lines
    (estimated with text_width), so what follows the table can be placed below it. Returns its height."""
    column_widths = [int(width * w / sum(widths)) for w in widths]
    margin = Cm(0.08)
    heights = []
    for i, row in enumerate([header, *rows]):
        lines = max(
            max(1, int(np.ceil(text_width(text, font_size, bold=i == 0) / (w - 2 * margin))))
            for text, w in zip(row, column_widths, strict=True)
        )
        heights.append(Pt(font_size * 1.2) * lines + Cm(0.08))
    table = slide.shapes.add_table(len(rows) + 1, len(header), left, top, width, sum(heights)).table
    for j, w in enumerate(column_widths):
        table.columns[j].width = w
    for i, row in enumerate([header, *rows]):
        table.rows[i].height = heights[i]
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = text
            cell.margin_top = cell.margin_bottom = Cm(0.03)
            cell.margin_left = cell.margin_right = margin
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(font_size)
            if i > 0 and fills is not None and (i - 1, j) in fills:
                cell.fill.solid()
                cell.fill.fore_color.rgb = fills[(i - 1, j)]
    return sum(heights)


class Flow:
    """A slide filled from top to bottom: section headings, lines of text and tables, each below the previous."""

    def __init__(self, pres, title):
        self.pres = pres
        self.slide = pres.slides.add_slide(pres.slide_layouts[6])
        self.left = Cm(0.5)
        self.width = pres.slide_width - Cm(1)
        self.y = add_title(pres, self.slide, title, font_size=12).height + Cm(0.1)

    def heading(self, text, font_size=8):
        self.text(text, font_size=font_size, bold=True, color=HEADING, space=Cm(0.02))

    def text(self, text, font_size=7, bold=False, color=None, space=Cm(0.12)):
        # the height from the number of lines: a character is about 0.5 font size wide
        per_line = max(1, int(self.width / Pt(font_size * 0.5)))
        height = Pt(font_size * 1.25) * int(np.ceil(len(text) / per_line)) + Cm(0.1)
        box = self.slide.shapes.add_textbox(self.left, self.y, self.width, height)
        frame = box.text_frame
        frame.word_wrap = True
        frame.margin_top = frame.margin_bottom = 0
        paragraph = frame.paragraphs[0]
        paragraph.text = text
        paragraph.font.size = Pt(font_size)
        paragraph.font.bold = bold
        if color is not None:
            paragraph.font.color.rgb = color
        self.y += height + space

    def table(self, header, rows, widths, font_size=7, fills=None):
        self.y += add_table(self.slide, self.left, self.y, self.width, header, rows, widths, font_size, fills)
        self.y += Cm(0.1)

    def note(self, text, font_size=7):
        """A note at the bottom of the slide."""
        box = self.slide.shapes.add_textbox(self.left, self.pres.slide_height - Cm(1.4), self.width, Cm(1.2))
        box.vertical_anchor = MSO_ANCHOR.BOTTOM
        box.text_frame.word_wrap = True
        box.text_frame.paragraphs[0].text = text
        box.text_frame.paragraphs[0].font.size = Pt(font_size)


def table_slide(pres, title, header, rows, widths, font_size=7, note=None):
    """A slide with a table, and an optional note at the bottom of the slide."""
    flow = Flow(pres, title)
    flow.table(header, rows, widths, font_size)
    if note is not None:
        flow.note(note, font_size)


def pair(values):
    return " / ".join(f"{v:.3f}" for v in values)


def per_fold_slide(pres, procedure, objectives, reference_label):
    """The solution with the chosen settings per held-out fold: its scores on the training data of the fold and on the
    fold, their difference (the optimism of the selection), the baseline and reference models on the fold, and the
    sizes of the near-optimal band and the Pareto front; and the mean over the folds."""
    with_reference = procedure["per_fold"][0]["reference"] is not None
    header = ["held-out fold", "training", "held-out", "optimism", "baseline", *(["reference"] if with_reference else []),
              "solution trial", "band / front"]  # fmt: skip
    rows, numbers = [], []
    for fold in procedure["per_fold"]:
        sel = fold["selection"]
        training = np.array(sel["final"]["values"], dtype=np.float64)
        held_out = np.array(fold["held_out"]["values"], dtype=np.float64)
        baseline = np.array(fold["baseline"]["values"], dtype=np.float64)
        reference = np.array(fold["reference"]["values"], dtype=np.float64) if with_reference else None
        numbers.append([training, held_out, training - held_out, baseline, *([reference] if with_reference else [])])
        # the trial of the solution, e.g. "log 2 trial 84" of "medoid (log 2 trial 84)"; the baseline model if no
        # trial dominates it. No band if the plain compromise solution or the baseline model was chosen.
        trial = trial_of(sel["final"]["choice"]) or "baseline model"
        band = sel["band_size"] if "band_size" in sel else "–"
        rows.append([fold["scoring"].split(":")[1], *(pair(v) for v in numbers[-1]), trial,
                     f"{band} / {sel['front_size']}"])  # fmt: skip
    rows.append(["mean", *(pair(np.mean(column, axis=0)) for column in zip(*numbers, strict=True)), "", ""])
    widths = [1.4, 2, 2, 2.2, 2, *([2] if with_reference else []), 2, 1.4]
    note = (
        f"Scores: {' / '.join(title_of(o) for o in objectives)}. Training: the solution's scores on the training data "
        "of its search; held-out: on the held-out fold; optimism: training minus held-out (how much the training "
        "scores of the final run overestimate the scores on new data)"
        + (f"; reference: the reference model ({reference_label})" if with_reference else "")
        + ". The mean is over the folds (slide 'objective scores over time' pools the ligands of the folds instead). "
        "Band: – if select has no near-optimal band (the plain compromise solution was chosen, or the baseline model "
        "because no trial dominates it)."
    )
    table_slide(pres, "held-out folds: the solution with the chosen settings per fold", header, rows, widths, note=note)


def search_slide(pres, summary):
    """One row per pooled search, each cell with its seeds' values (seed 0 / 1 / ...)."""
    header = ["search", "trials", "stopped", "scored 0", "not completed", "first start to last end (h)",
              "median trial (s)"]  # fmt: skip
    rows = []
    for search, seeds in summary.items():
        rows.append([
            search,
            " / ".join(str(r["trials"]) for r in seeds),
            " / ".join("yes" if r["stopped"] else "no" for r in seeds),
            " / ".join(str(r["zero"]) for r in seeds),
            " / ".join(str(r["other"]) for r in seeds),
            " / ".join(f"{r['hours']:.1f}" for r in seeds),
            " / ".join(f"{r['trial_seconds']:.1f}" for r in seeds),
        ])  # fmt: skip
    seeds = " / ".join(str(r["seed"]) for r in next(iter(summary.values())))
    note = (
        f"Per cell the searches with seed {seeds}. Stopped: converged, or --max_trials reached. Scored 0: trials "
        "without a model (0 on all objectives). Not completed: failed, or running when the job ended. The time includes "
        "the waits between resubmitted jobs."
    )
    table_slide(pres, "the searches", header, rows, [1.8, 2.2, 2, 1.8, 1.6, 2.2, 2], note=note)


def fmt(x):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"


def short_title(objective):
    # e.g. "target AUPR (corrected)" of target_aupr_corrected
    return title_of(objective).replace(" prediction", "")


def yes_no(value):
    return "yes" if value else "no"


def interval(bounds):
    return f"[{fmt(bounds[0])}, {fmt(bounds[1])}]"


def compare_section(flow, heading, res, objectives, verdict):
    """A comparison of compare: per objective the mean of the per-ligand differences, the superiority test (lower
    bound of the 97.5% interval above 0) and the non-inferiority test (lower bound of the 95% interval above -margin),
    green if passed and red if not; then the verdict, in bold."""
    flow.heading(f"{heading} ({res['n_ligands']} ligands)")
    header = ["objective", "mean difference", "97.5% interval", "superior", "95% interval", "margin", "non-inferior"]
    rows, fills = [], {}
    for j, objective in enumerate(objectives):
        rows.append([short_title(objective), fmt(res["mean_difference"][j]), interval(res["bootstrap"]["ci97_5"][j]),
                     yes_no(res["superior"][j]), interval(res["bootstrap"]["ci95"][j]), f"-{fmt(res['margin'][j])}",
                     yes_no(res["non_inferior"][j])])  # fmt: skip
        fills[(j, 3)] = GREEN if res["superior"][j] else RED
        fills[(j, 6)] = GREEN if res["non_inferior"][j] else RED
    flow.table(header, rows, [3, 1.6, 2.6, 1.2, 2.6, 1.3, 1.5], fills=fills)
    flow.text(f"statistically dominates (superior on one objective, non-inferior on all): "
              f"{yes_no(res['statistically_dominates'])}  →  {verdict}", bold=True)  # fmt: skip


def settings_slide(pres, procedure, objectives, reference_label):
    """The choice of the settings on the held-out folds, one at a time, after the check of the margins."""
    flow = Flow(pres, "choice of the settings (held-out folds)")
    if "margin_check" in procedure:
        check = procedure["margin_check"]
        pc = check["power_check"]
        flow.heading(f"check of the margins: reference model ({reference_label}) vs baseline model, all training data")
        rows = [
            [short_title(o), f"-{fmt(check['margin'][j])}", f"{pc['margin_in_standard_errors'][j]:.2f}",
             f"{pc['needed_standard_errors']:.2f}", f"{pc['power_if_exactly_as_good'][j]:.0%}",
             yes_no(pc["margin_large_enough"][j])]
            for j, o in enumerate(objectives)
        ]  # fmt: skip
        fills = {(j, 5): GREEN if pc["margin_large_enough"][j] else RED for j in range(len(objectives))}
        flow.table(["objective", "margin", "margin (standard errors)",
                    f"needed for {pc['power_target']:.0%} power", "power if exactly as good", "large enough"],
                   rows, [3, 1.6, 3, 2.6, 3, 1.6], fills=fills)  # fmt: skip
    settings = procedure["settings"]
    weights = " / ".join(f"{w:g}" for w in settings["wsf_weights"])
    compare_section(
        flow,
        f"weights of the stress function: alternative {' / '.join(ALTERNATIVE_WSF)} vs default {' / '.join(DEFAULT_WSF)}",
        procedure["compare_wsf"],
        objectives,
        f"weights {weights}",
    )
    compare_section(flow, "solution: plain compromise vs medoid", procedure["compare_solution"], objectives,
                    f"solution {settings['solution']}")  # fmt: skip


def shipping_slide(pres, procedure, objectives, reference_label):
    """The shipping decision on the held-out folds, the solution of the final run, and the evaluation."""
    flow = Flow(pres, "shipping decision and evaluation")
    compare_section(flow, "the solutions with the chosen settings vs the baseline model (held-out folds)",
                    procedure["shipping"], objectives, f"DECISION: {procedure['decision']}")  # fmt: skip
    if "final" in procedure:
        final = procedure["final"]["final"]
        flow.heading("solution of the final run")
        flow.text(f"{final['choice']}; training scores {pair(final['values'])}")
    evaluation = procedure.get("evaluation", {})
    if len(evaluation) > 0:
        flow.heading("evaluation data")
        origins = list(next(iter(evaluation.values()))["origin_values"])
        order = [m for m in ("final model", "reference model", "baseline model") if m in evaluation]
        rows = [
            [f"{m} ({reference_label})" if m == "reference model" else m, pair(evaluation[m]["values"]),
             *(pair(evaluation[m]["origin_values"][o]) for o in origins)]
            for m in order
        ]  # fmt: skip
        flow.table(["model", "all", *origins], rows, [3.2] + [2.4] * (len(origins) + 1))
        flow.text(f"scores: {' / '.join(short_title(o) for o in objectives)}")


def make_presentation(path, images, procedure, objectives, summary, reference_label):
    pres = Presentation()
    pres.slide_width = Cm(16)
    pres.slide_height = Cm(9)
    # in the order of the procedure: the searches; the held-out folds (the choice of the settings, the folds, the
    # shipping decision); the final run (the shipped model). The slides of the notebook keep their order.
    rows = 2 if len(objectives) > 2 else 1
    search_slide(pres, summary)
    # the held-out folds: the choice of the settings
    settings_slide(pres, procedure, objectives, reference_label)
    # the held-out folds one by one, and pooled over time (notebook)
    per_fold_slide(pres, procedure, objectives, reference_label)
    picture_slide(pres, images["compared"], rows, f"objective scores over time compared to {reference_label}")
    # the shipping decision, and the evaluation
    shipping_slide(pres, procedure, objectives, reference_label)
    # the final run (notebook), with the Pareto set and its special solutions after the chosen solution, and the
    # parameters of the held-out folds' solutions after the source weights
    picture_slide(pres, [images["iterations"]])
    picture_slide(pres, images["boxplots"], rows, "scores for solutions in pareto set per time step")
    picture_slide(pres, [images["chosen"]])
    for image in [*images["pareto_set"], *images["band"]]:
        picture_slide(pres, [image])
    picture_slide(pres, [images["parameters_over_time"]])
    picture_slide(pres, [images["parameters_per_fold"]])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pres.save(path)


# ---------------------------------------------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="the report of an optv3 run: the steps after the searches and a presentation")
    parser.add_argument("run_dir", help="the directory of the run, with the logs of its searches in log/")
    parser.add_argument(
        "--reference_weights",
        help="the source weights of a reference model (nichenetr's optimized_source_weights.csv): the check of the "
        "margins, and a report on the held-out folds and the evaluation data (no choice depends on it)",
        default=None,
    )
    parser.add_argument(
        "--reference_label",
        help="the name of the reference model on the slides (it is built and scored by this pipeline from the weights "
        "of --reference_weights, with NicheNet v2's hyperparameters)",
        default="nichenetr's weights",
    )
    parser.add_argument("--step", help="the timesteps: every this many trials of each search", type=int, default=100)
    parser.add_argument("--n_process", help="worker processes of select (-1: all cores)", type=int, default=-1)
    parser.add_argument("--gain_fraction", type=float, default=0.1, help="the margins (fixed before the run)")
    parser.add_argument("--power_target", type=float, default=0.9, help="the power target (fixed before the run)")
    parser.add_argument(
        "--evaluate_final", action="store_true", help="also evaluate the final model when the baseline model is shipped"
    )
    parser.add_argument("--allow_unfinished", action="store_true", help="report on searches that haven't stopped")
    args = parser.parse_args()

    run_dir = os.path.abspath(args.run_dir)
    name = os.path.basename(run_dir.rstrip("/\\"))
    run = read_run(run_dir, args.allow_unfinished)
    print("pooled searches: " + ", ".join(f"{label_of(sc)} ({len(s)} seeds)" for sc, s in run.items()), flush=True)
    if len(outer_folds(run)) == 0 or "final" not in run:
        raise ValueError("the run needs the searches of the held-out folds and of the final run")
    first = next(iter(run.values()))[0]
    objectives = list(first.study.metric_names or opt.OBJECTIVES)
    databases = first.study.user_attrs["databases"]
    parameter_names = [*databases, *opt.HYPERPARAMETER_RANGES]
    steps = Steps(run, os.path.join(run_dir, "results"), args.n_process)
    procedure = run_procedure(
        steps, run, args.reference_weights, args.gain_fraction, args.power_target, args.evaluate_final
    )
    timesteps = timesteps_of(run, args.step)
    chosen = run_timesteps(steps, run, timesteps, procedure["settings"])
    unused = steps.unused()
    if len(unused) > 0:
        print(
            f"note: {len(unused)} files in results/ aren't part of this report (left from an earlier one, e.g. with "
            f"other settings): {', '.join(unused[:5])}{', ...' if len(unused) > 5 else ''}",
            flush=True,
        )
    database_of, groups = database_info(first)
    reference_params = (
        reference_parameters(args.reference_weights, database_of, groups) if args.reference_weights else None
    )
    report_dir = os.path.join(run_dir, "report")
    images = make_figures(
        run, chosen, procedure, timesteps, objectives, parameter_names, groups, reference_params, args.reference_label,
        os.path.join(report_dir, "images"),
    )  # fmt: skip
    path = os.path.join(report_dir, f"{name}_report.pptx")
    make_presentation(path, images, procedure, objectives, search_summary(run), args.reference_label)
    print(f"decision: {procedure['decision']}; presentation: {path}", flush=True)


if __name__ == "__main__":
    main()
