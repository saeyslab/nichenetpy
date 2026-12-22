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
   (notebook), the Pareto set with the solutions of select, the source weights (notebook), and the parameters of the
   chosen solution per held-out fold and of the final run.

The input is the directory of a run, $VSC_SCRATCH_VO_USER/nichenetpy/optv3/runs/<name>, with the logs of its searches
in log/ (run_optv3.pbs). Everything else is read from the logs: the scoring units, the seeds, the split, the networks,
the datasets and the scoring options. The output goes to the same directory:

results/   the output of select, score and compare (each step is skipped if its output exists, so the report can be
           run again after an interruption, and it only redoes what is missing):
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
from matplotlib.patches import Patch  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.util import Cm, Pt  # noqa: E402
from scipy.spatial import ConvexHull, QhullError  # noqa: E402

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
# the steps (run_optimization_optv3.py), each skipped if its output exists
# ---------------------------------------------------------------------------------------------------------------------


def read_json(path):
    with open(path) as file:
        return json.load(file)


class Steps:
    def __init__(self, run, results_dir, n_process):
        self.run = run
        self.results = results_dir
        self.n_process = n_process
        first = next(iter(run.values()))[0]
        self.networks, self.options = scoring_options(first)

    def path(self, *parts):
        return os.path.join(self.results, *parts)

    def call(self, out, *args):
        if not os.path.exists(out):
            subprocess.run([sys.executable, OPTV3, *args, "--out", out], check=True)
        return read_json(out)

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


def band_outline(points):
    """The outline of the trials of the near-optimal band in one pair of objectives: their convex hull as a closed
    line, a line segment if they lie on a line, None for a single point. The band is a set of trials (each passes a
    test against the compromise solution), not an area: other trials inside the outline need not be in it."""
    points = np.unique(points, axis=0)
    if len(points) < 2:
        return None
    if len(points) > 2:
        try:
            hull = ConvexHull(points)
            return points[[*hull.vertices, hull.vertices[0]]]
        except QhullError:  # all on one line
            pass
    # the two points furthest apart
    order = np.lexsort((points[:, 1], points[:, 0]))
    return points[[order[0], order[-1]]]


def pareto_set_figures(final_searches, procedure, objectives, reference_label, image_dir):
    """The Pareto set of the final run, per pair of objectives: all trials (seeds pooled), the Pareto front, and the
    solutions of select (the near-optimal band, the compromises, the chosen solution) and the baseline and reference
    models, each with its own symbol; left all trials, right zoomed in on the front."""
    selection = procedure["final"]
    _, values, front = pooled_front(final_searches, None)
    front = np.asarray(front, dtype=np.intp)
    weights = " / ".join(f"{w:g}" for w in selection["wsf_weights"])
    band = [t["values"] for t in selection["near_optimal_trials"]]
    # (label, values, style); drawn in this order, so the chosen solution is on top
    special = [
        ("baseline model", selection["baseline_model"], {"marker": "^", "color": "black", "markersize": 8}),
        (
            f"near-optimal band ({len(band)} trials)",
            band,
            {"marker": "o", "color": "tab:blue", "markersize": 11, "markerfacecolor": "none", "markeredgewidth": 1.5},
        ),
        (f"compromise (stress function {weights})", selection["compromise_solution"]["values"],
         {"marker": "D", "color": "tab:green", "markersize": 8}),
        ("compromise (equal weights)", selection["equal_weights_compromise"]["values"],
         {"marker": "s", "color": "tab:purple", "markersize": 7}),
        (f"chosen: {selection['final']['choice']}", selection["final"]["values"],
         {"marker": "x", "color": "red", "markersize": 11, "markeredgewidth": 2.5}),
    ]  # fmt: skip
    if "reference_training" in procedure:
        special.insert(1, (f"reference model ({reference_label})", procedure["reference_training"]["values"],
                           {"marker": "*", "color": "tab:orange", "markersize": 14}))  # fmt: skip
    paths = []
    for a, b in combinations(range(len(objectives)), 2):
        fig, axs = plt.subplots(1, 2, figsize=(12, 5.5))
        for ax in axs:
            ax.plot(values[:, a], values[:, b], ".", color="lightgray", markersize=3, label="all trials (seeds pooled)")
            order = front[np.argsort(values[front, a])]
            ax.plot(values[order, a], values[order, b], "o-", color="black", markersize=3, linewidth=0.8,
                    label="Pareto front")  # fmt: skip
            outline = band_outline(np.array(band, dtype=np.float64).reshape(-1, len(objectives))[:, [a, b]])
            if outline is not None:
                ax.plot(outline[:, 0], outline[:, 1], "--", color="tab:blue", linewidth=1.8, zorder=3,
                        label="outline of the near-optimal band")  # fmt: skip
            for label, vals, style in special:
                vals = np.array(vals, dtype=np.float64).reshape(-1, len(objectives))
                ax.plot(vals[:, a], vals[:, b], linestyle="none", label=label, **style)
            ax.set_xlabel(title_of(objectives[a]))
            ax.set_ylabel(title_of(objectives[b]))
        # zoom: the front and the solutions of select (the baseline and reference models can lie far outside)
        zoomed = np.vstack([values[front]] + [
            np.array(vals, dtype=np.float64).reshape(-1, len(objectives)) for label, vals, _ in special
            if not label.startswith(("baseline", "reference"))
        ])  # fmt: skip
        for ax_dim, k in ((axs[1].set_xlim, a), (axs[1].set_ylim, b)):
            low, high = zoomed[:, k].min(), zoomed[:, k].max()
            pad = max(0.1 * (high - low), 0.002)
            ax_dim(low - pad, high + pad)
        axs[0].set_title("all trials")
        axs[1].set_title("zoomed in on the Pareto front")
        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
        fig.suptitle("Pareto set of the final run")
        fig.tight_layout()
        name = f"pareto_set_final_{file_part_of(objectives[a])}_{file_part_of(objectives[b])}.png"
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
    for kind, file_name in (("average", "sw_avg_hist.png"), ("median", "sw_median_hist.png")):
        statistic = np.mean if kind == "average" else np.median
        axs = parameter_grid(f"{kind} source weights over time compared to {reference_label}", len(parameter_names))
        for i, (name, hist) in enumerate(sws_hist.items()):
            ax = axs[i // 8, i % 8]
            ax.plot([statistic(e) for e in hist])
            ax.set_title(name, fontdict={"fontsize": 9})
            ax.set_ylim([-0.02, 1.02])  # with bounds set to (0, 1), extreme values are not properly visible
            if reference_params is not None and name in reference_params[kind]:
                ax.hlines(
                    y=[reference_params[kind][name]], xmin=0, xmax=len(timesteps) - 1, colors=["r"], linestyles=["--"]
                )
        images[kind] = savefig(os.path.join(image_dir, file_name))

    axs = parameter_grid("source weights over time", len(parameter_names))
    for i, (name, hist) in enumerate(sws_hist.items()):
        ax = axs[i // 8, i % 8]
        # a thick median, and room below 0 and above 1: a box of only 0s or 1s shows as a bar inside the frame
        ax.boxplot(hist, flierprops={"marker": ".", "markersize": 2}, medianprops={"linewidth": 3})
        ax.set_title(name, fontdict={"fontsize": 9})
        ax.set_ylim([-0.05, 1.05])
    images["distribution"] = savefig(os.path.join(image_dir, "sw_dist_hist.png"))

    # stability: the parameters of the solution of every held-out fold and of the final run (chosen settings)
    per_fold = [f["selection"]["final"]["normalized_params"] for f in procedure["per_fold"]]
    final_params = procedure["final"]["final"]["normalized_params"]
    axs = parameter_grid(
        f"parameters of the chosen solution: blue dots the held-out folds 0-{len(per_fold) - 1} (left to right), red x the "
        "final run",
        len(parameter_names),
    )
    for i, name in enumerate(parameter_names):
        ax = axs[i // 8, i % 8]
        ax.plot(range(len(per_fold)), [params[name] for params in per_fold], "o", color="tab:blue", markersize=6)
        ax.plot([len(per_fold)], [final_params[name]], "x", color="red", markersize=9, markeredgewidth=2.5)
        ax.set_title(name, fontdict={"fontsize": 9})
        ax.set_xlim(-0.7, len(per_fold) + 0.7)
        ax.set_ylim([-0.05, 1.05])
    images["stability"] = savefig(os.path.join(image_dir, "parameters_per_fold.png"))
    return images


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


def text_slide(pres, title, lines, font_size=8):
    slide = pres.slides.add_slide(pres.slide_layouts[6])
    add_title(pres, slide, title)
    box = slide.shapes.add_textbox(Cm(0.5), Cm(1.2), pres.slide_width - Cm(1), pres.slide_height - Cm(1.5))
    frame = box.text_frame
    frame.word_wrap = True
    for i, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.text = line
        paragraph.font.size = Pt(font_size)


def table_slide(pres, title, header, rows, widths, font_size=7, note=None):
    """A slide with a table: the header and the rows (lists of strings), the columns as wide as the relative `widths`
    (so the cells don't wrap), and an optional note at the bottom of the slide."""
    slide = pres.slides.add_slide(pres.slide_layouts[6])
    textbox = add_title(pres, slide, title, font_size=12)
    width = pres.slide_width - Cm(1)
    row_height = Pt(font_size * 1.3) + Cm(0.1)
    shape = slide.shapes.add_table(
        len(rows) + 1, len(header), Cm(0.5), textbox.height + Cm(0.2), width, row_height * (len(rows) + 1)
    )
    table = shape.table
    for j, w in enumerate(widths):
        table.columns[j].width = int(width * w / sum(widths))
    for i, row in enumerate([header, *rows]):
        table.rows[i].height = row_height
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            cell.text = text
            cell.margin_top = cell.margin_bottom = Cm(0.03)
            cell.margin_left = cell.margin_right = Cm(0.08)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(font_size)
    if note is not None:
        box = slide.shapes.add_textbox(Cm(0.5), pres.slide_height - Cm(1.4), width, Cm(1.2))
        box.vertical_anchor = MSO_ANCHOR.BOTTOM
        box.text_frame.word_wrap = True
        box.text_frame.paragraphs[0].text = note
        box.text_frame.paragraphs[0].font.size = Pt(font_size)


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
        # the trial of the solution, e.g. "log 2 trial 84" of "medoid (log 2 trial 84)"
        trial = sel["final"]["choice"].split("(")[-1].rstrip(")")
        rows.append([fold["scoring"].split(":")[1], *(pair(v) for v in numbers[-1]), trial,
                     f"{sel['band_size']} / {sel['front_size']}"])  # fmt: skip
    rows.append(["mean", *(pair(np.mean(column, axis=0)) for column in zip(*numbers, strict=True)), "", ""])
    widths = [1.4, 2, 2, 2.2, 2, *([2] if with_reference else []), 2, 1.4]
    note = (
        f"Scores: {' / '.join(title_of(o) for o in objectives)}. Training: the solution's scores on the training data "
        "of its search; held-out: on the held-out fold; optimism: training minus held-out (how much the training "
        "scores of the final run overestimate the scores on new data)"
        + (f"; reference: the reference model ({reference_label})" if with_reference else "")
        + ". The mean is over the folds (slide 'objective scores over time' pools the ligands of the folds instead)."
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


def compare_lines(name, res, objectives):
    lines = [f"{name} ({res['n_ligands']} ligands):"]
    for j, objective in enumerate(objectives):
        lines.append(
            f"   {objective}: mean difference {fmt(res['mean_difference'][j])}, 97.5% interval "
            f"[{fmt(res['bootstrap']['ci97_5'][j][0])}, {fmt(res['bootstrap']['ci97_5'][j][1])}] (superior: "
            f"{res['superior'][j]}), 95% interval [{fmt(res['bootstrap']['ci95'][j][0])}, "
            f"{fmt(res['bootstrap']['ci95'][j][1])}] vs margin -{fmt(res['margin'][j])} (non-inferior: "
            f"{res['non_inferior'][j]})"
        )
    lines.append(f"   statistically dominates: {res['statistically_dominates']}")
    return lines


def make_presentation(path, images, procedure, objectives, summary, reference_label):
    pres = Presentation()
    pres.slide_width = Cm(16)
    pres.slide_height = Cm(9)
    # in the order of the procedure: the searches; the held-out folds (the choice of the settings, the folds, the
    # shipping decision); the final run (the shipped model). The slides of the notebook keep their order.
    rows = 2 if len(objectives) > 2 else 1
    search_slide(pres, summary)
    # the held-out folds: the choice of the settings
    lines = []
    if "margin_check" in procedure:
        pc = procedure["margin_check"]["power_check"]
        lines.append(
            f"Check of the margins (reference model, {reference_label}, vs baseline model, all training data): margin "
            f"in standard errors "
            f"{[round(x, 2) for x in pc['margin_in_standard_errors']]}, needed {round(pc['needed_standard_errors'], 2)} "
            f"for a power of {pc['power_target']:.0%}: large enough {pc['margin_large_enough']}"
        )
    lines += compare_lines(
        f"Weights of the stress function: alternative {' / '.join(ALTERNATIVE_WSF)} vs default {' / '.join(DEFAULT_WSF)}",
        procedure["compare_wsf"],
        objectives,
    )
    lines += compare_lines("Solution: plain compromise vs medoid", procedure["compare_solution"], objectives)
    settings = procedure["settings"]
    lines.append(f"Chosen settings: stress function {settings['wsf_weights']}, solution {settings['solution']}")
    text_slide(pres, "choice of the settings (held-out folds)", lines)
    # the held-out folds one by one, and pooled over time (notebook)
    per_fold_slide(pres, procedure, objectives, reference_label)
    picture_slide(pres, images["compared"], rows, f"objective scores over time compared to {reference_label}")
    # the shipping decision, and the evaluation
    lines = compare_lines("Solutions with the chosen settings vs the baseline model", procedure["shipping"], objectives)
    lines.append(f"DECISION: {procedure['decision']}")
    if "final" in procedure:
        final = procedure["final"]["final"]
        lines.append(f"Solution of the final run: {final['choice']}, training scores {[round(v, 4) for v in final['values']]}")
    for model, res in procedure.get("evaluation", {}).items():
        model = f"{model} ({reference_label})" if model == "reference model" else model
        lines.append(f"Evaluation data, {model}: {[round(v, 4) for v in res['values']]}; per origin " + ", ".join(
            f"{o} {[round(v, 4) for v in vs]}" for o, vs in res["origin_values"].items()
        ))
    text_slide(pres, "shipping decision and evaluation", lines)
    # the final run (notebook), with the Pareto set and its special solutions after the chosen solution, and the
    # parameters of the held-out folds' solutions after the source weights
    picture_slide(pres, [images["iterations"]])
    picture_slide(pres, images["boxplots"], rows, "scores for solutions in pareto set per time step")
    picture_slide(pres, [images["chosen"]])
    for image in images["pareto_set"]:
        picture_slide(pres, [image])
    picture_slide(pres, [images["average"]])
    picture_slide(pres, [images["median"]])
    picture_slide(pres, [images["distribution"]])
    picture_slide(pres, [images["stability"]])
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
