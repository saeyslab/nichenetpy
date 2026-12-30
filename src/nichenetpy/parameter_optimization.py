from collections.abc import Callable, Iterable, Sequence
from itertools import chain
from typing import Any, Literal

import numpy as np
import pandas as pd

from nichenetpy.evaluation import EvaluationData, evaluate_single_importances_ligand_prediction
from nichenetpy.model_construction import construct_model_from_source_weights
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.typing import (
    GeneSymbol,
    MetricScoreFunction,
    ObjectiveFunction,
    _as_metrics,
    _check_iterable,
    _combination_name,
    _reiterable,
    eval_metric_t,
    ligand_eval_metric_t,
    target_eval_metric_t,
)
from nichenetpy.utils import _ligand_sort_key

# Can only add docstrings to single line variable declarations (note: *.__doc__ is read-only)
objective_fs_dct: dict[
    str, dict[Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, ObjectiveFunction]]
]
"""
sets of objective functions for the source weight optimization

NNv2
    The objective functions used in NicheNetV2.
    Only rank ligands using `aupr_corrected` and `auroc`. Use `aupr_corrected` and `auroc` to evaluate the ligand ranking.

map&ndcg
    Only rank ligands using `aupr_corrected` and `auroc`. Use `map` and `ndcg` to evaluate the ligand ranking.
"""

metric_score_f_dct: dict[str, MetricScoreFunction]
"""
the function that computes the metric score (which decides the best metric to rank the ligands with)

NNv2
    The metric score function used in NicheNetV2.
    Computes the geometric mean of `aupr_corrected` and `auroc`.

all_geometric_mean
    The metric score function used in NicheNetV2.
    Computes the geometric mean of all available target evaluation metrics.
"""

objective_fs_dct = {
    "NNv2": {
        "target_prediction": {"aupr_corrected": np.mean, "auroc": np.mean},
        "ligand_prediction": {
            "aupr_corrected": lambda x: (np.mean(x) + np.median(x)) / 2,
            "auroc": lambda x: (np.mean(x) + np.median(x)) / 2,
        },
    },
    "map&ndcg": {
        "target_prediction": {"aupr_corrected": np.mean, "auroc": np.mean},
        "ligand_prediction": {
            "map": lambda x: (np.mean(x) + np.median(x)) / 2,
            "ndcg": lambda x: (np.mean(x) + np.median(x)) / 2,
        },
    },
}

metric_score_f_dct = {
    "NNv2": lambda aupr_corrected, auroc, **_: np.exp((np.log(aupr_corrected) + np.log(auroc)) / 2),  # type: ignore[dict-item] # is compatible with **kwargs
    "all_geometric_mean": lambda **mts: np.exp(np.mean([np.log(mt) for mt in mts.values()])),
}


def _average_performances(
    ligand_oi: GeneSymbol | Sequence[GeneSymbol],
    performances: pd.DataFrame,
    metrics: Iterable[eval_metric_t] = ("auroc", "aupr_corrected"),
) -> Iterable[float]:
    # the settings whose true ligand, or a member of the true combination, is (one of) the ligand(s) of interest (as
    # in NicheNetR, which also uses the settings of the combinations that contain the ligand)
    performances_oi = performances[
        [
            any(
                ligand in true_ligand
                if isinstance(true_ligand, Sequence) and not isinstance(true_ligand, str)
                else ligand == true_ligand
                for ligand in (
                    ligand_oi if isinstance(ligand_oi, Iterable) and not isinstance(ligand_oi, str) else (ligand_oi,)
                )
            )
            for true_ligand in performances["ligand"]
        ]
    ]
    return tuple(performances_oi[metric].median() for metric in metrics)


def evaluate_model(
    predictor: LigandActivityPredictor[GeneSymbol],
    evaluation_data: EvaluationData[GeneSymbol],
    ligand_evaluation_metrics: Iterable[ligand_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
) -> dict[str, pd.DataFrame | None]:
    """
    Evaluate the ligand-target matrix.

    Parameters
    ----------
    predictor : LigandActivityPredictor
        The predictor that holds the ligand-target matrix to evaluate
    evaluation_data : EvaluationData
        The evaluation data
    ligand_evaluation_metrics : Iterable of string
        the ligand prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg")
    target_evaluation_metrics : Iterable of string
        the target prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson")

    Returns
    -------
    dict
        A dictionary with keys 'performances_target_prediction' and 'performances_ligand_prediction'; without
        applicable evaluation data (see `EvaluationData.get_applicable_evaluation_datasets`)
        'performances_target_prediction' has no rows and 'performances_ligand_prediction' is None

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if ligand_evaluation_metrics or target_evaluation_metrics contains a name that isn't one of the metrics
        above
    nichenetpy.exception.NotInModelError
        if the ligand-target matrix has a column for a ligand combination of the evaluation data but not for each of
        its ligands

    Notes
    -----
    When the model can't be evaluated on a golden standard dataset, this particular dataset is ignored.
    For instance if the intersection between the genes in the ligand-target matrix and the genes in the
    GS set are genes that aren't expressed then the model can't be evaluated on this GS set.
    """
    # used for every setting
    ligand_evaluation_metrics = _as_metrics(ligand_evaluation_metrics, "ligand_evaluation_metrics")
    target_evaluation_metrics = _as_metrics(target_evaluation_metrics, "target_evaluation_metrics")
    if not isinstance(predictor, LigandActivityPredictor):
        raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
    if type(evaluation_data) is not EvaluationData:
        raise TypeError(f"evaluation_data should have type EvaluationData, was {type(evaluation_data)}")
    # collected per column, then converted to a dataframe
    performances_target_prediction: dict[str, list[Any]] | pd.DataFrame
    performances_target_prediction = {"setting": [], "ligand": []}
    for met in target_evaluation_metrics:
        performances_target_prediction[met] = []
    # the field names of the evaluation data
    ligand_name, de_genes_name = evaluation_data.ligand_name, evaluation_data.de_genes_name
    evaluation_data = EvaluationData(
        (e[1] for e in evaluation_data.get_applicable_evaluation_datasets(predictor)),
        key_name=evaluation_data.key_name,
        ligand_name=ligand_name,
        de_genes_name=de_genes_name,
    )
    # sorted, so the rows and the results don't depend on the iteration order of a set
    all_ligands: list[GeneSymbol] = sorted(evaluation_data.get_ligands(combination=False))
    ligand_importances: dict[str, list[Any]] | pd.DataFrame
    ligand_importances = {"setting": [], "test_ligand": [], "true_ligand": []}
    for met in target_evaluation_metrics:
        ligand_importances[met] = []
    for setting_id, setting in evaluation_data.items():
        # the true ligand (for the target prediction) and all ligands (the ligand importances) are evaluated on the
        # response of the setting together, so its genes are matched to the model once
        true_ligand = (
            setting[ligand_name]
            if not isinstance(setting[ligand_name], (list, tuple))
            else _combination_name(setting[ligand_name])
        )
        true_res, *ligand_res = predictor._evaluate_target_predictions(
            [true_ligand, *all_ligands],  # type: ignore[list-item] # correct, true_ligand and the ligands are of GeneSymbol (mypy checks each constraint of the TypeVar apart)
            setting[de_genes_name],
            target_evaluation_metrics,
        )
        performances_target_prediction["setting"].append(setting_id)
        performances_target_prediction["ligand"].append(setting[ligand_name])
        for k, v in true_res.items():
            performances_target_prediction[k].append(v)
        for ligand, res in zip(all_ligands, ligand_res, strict=True):
            ligand_importances["setting"].append(setting_id)
            ligand_importances["test_ligand"].append(ligand)
            ligand_importances["true_ligand"].append(setting[ligand_name])
            for k, v in res.items():
                ligand_importances[k].append(v)
    performances_target_prediction = pd.DataFrame(performances_target_prediction)
    ligand_importances = pd.DataFrame(ligand_importances)
    # the true ligand of every setting (or each member of a true combination) is one of the tested ligands, so every
    # setting has an active ligand and its ligand prediction can be evaluated
    performances_ligand_prediction_single = [
        evaluate_single_importances_ligand_prediction(
            ligand_importances,
            group=setting_id,
            allow_nan=True,
            ligand_evaluation_metrics=ligand_evaluation_metrics,
            target_evaluation_metrics=target_evaluation_metrics,
        )
        for setting_id in evaluation_data.keys()
    ]
    if len(performances_ligand_prediction_single) > 0:
        performances_ligand_prediction_single = pd.concat(performances_ligand_prediction_single)
    else:
        performances_ligand_prediction_single = None
    return {
        "performances_target_prediction": performances_target_prediction,
        "performances_ligand_prediction": performances_ligand_prediction_single,
    }


def compute_evaluation_scores(
    eval_res: dict[str, pd.DataFrame | None],
    ligands: Iterable[GeneSymbol | Sequence[GeneSymbol]],
    metric_score_f: MetricScoreFunction | None = None,
    objective_fs: dict[
        Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, ObjectiveFunction]
    ]
    | None = None,
) -> dict[Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, float]]:
    """
    Compute the optimization objectives from the evaluation of a ligand-target matrix.

    Parameters
    ----------
    eval_res : dict[str, pd.DataFrame]
        The output of a call to `nichenetpy.parameter_optimization.evaluate_model`
    ligands : Iterable of gene_t
        The ligands of interest
    metric_score_f : Callable or None
        Function that takes ligand prediction evaluation metrics as input and returns a score that can be used to rank target
        prediction evaluation metrics. Note that all possible metrics are passed as arguments to the function.
        (tip: use `**kwargs` to make sure you catch them)
        If None, `metric_score_f_dct["NNv2"]` is used.
    objective_fs : dict of dict[str, Callable] or None
        Dictionary which maps the keys "target_prediction" and "ligand_prediction" to dictionaries which map metrics to
        functions that aggregate values of said metric. These functions are used to compute the optimization objectives
        which are aggregated from metric values computed over multiple data sets.
        If None, `objective_fs_dct["NNv2"]` is used.

    Returns
    -------
    dict
        nested dictionary with keys "target_prediction" and "ligand_prediction", the nested dictionaries have metric names as keys
        (the keys of the dictionaries of objective_fs)

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if eval_res["performances_target_prediction"] is None
    KeyError
        if the keys of objective_fs aren't exactly "target_prediction" and "ligand_prediction"

    Notes
    -----
    For every ligand the median of each metric over its settings is computed. A ligand whose median of a metric is
    NaN (the metric is undefined in all its settings) is only left out of the objective of that metric, it still
    counts for the other metrics. This differs from NicheNetR, which leaves such a ligand out of every objective (it
    drops the ligands with any missing median, also of a metric that isn't an objective).

    If eval_res["performances_target_prediction"] has no rows (no setting could be evaluated), all scores are 0, as
    for a model that can't predict anything. If only eval_res["performances_ligand_prediction"] is None, the target
    prediction scores are computed and the ligand prediction scores are 0.
    """
    # the defaults are looked up here instead of in the signature, so the signature (and its documentation) doesn't
    # contain the dictionaries of functions themselves (note: the default is still the shared module-level object)
    if metric_score_f is None:
        metric_score_f = metric_score_f_dct["NNv2"]
    if objective_fs is None:
        objective_fs = objective_fs_dct["NNv2"]
    if not isinstance(eval_res, dict):
        raise TypeError(f"eval_res should have type dict, was {type(eval_res)}")
    if eval_res["performances_target_prediction"] is None:
        raise ValueError("eval_res['performances_target_prediction'] was None")
    _check_iterable(ligands, "ligands", "ligands")
    # iterated twice: for the target prediction and for the ligand prediction
    ligands = _reiterable(ligands)
    if not callable(metric_score_f):
        raise TypeError(f"metric_score_f should have type Callable, was {type(metric_score_f)}")
    if not isinstance(objective_fs, dict):
        raise TypeError(f"objective_fs should have type dict, was {type(objective_fs)}")
    if (
        len(objective_fs) != 2
        or "target_prediction" not in objective_fs.keys()
        or "ligand_prediction" not in objective_fs.keys()
    ):
        raise KeyError(
            f"objective_fs should have exactly 'target_prediction' and 'ligand_prediction' as keys, got {objective_fs.keys()}"
        )
    if len(eval_res["performances_target_prediction"]) == 0:
        # no setting could be evaluated: the scores of an empty model (there are no medians per ligand to aggregate)
        return _empty_solution(objective_fs)[1]
    target_evaluation_metrics: set[target_eval_metric_t] = set(eval_res["performances_target_prediction"].columns)  # type: ignore[arg-type] # error at runtime
    for e in ("setting", "ligand"):
        target_evaluation_metrics.remove(e)  # type: ignore[arg-type]
    performances_prediction_averaged: dict[str, dict[Any, Sequence[float]]] = {}
    # median metric value per ligand for each metric
    performances_target_prediction_averaged: dict[target_eval_metric_t, Sequence[float]] = dict(
        zip(
            target_evaluation_metrics,
            zip(
                *(
                    _average_performances(
                        ligand,
                        eval_res["performances_target_prediction"],
                        target_evaluation_metrics,
                    )
                    for ligand in ligands
                ),
                strict=True,
            ),
            strict=True,
        )
    )
    performances_prediction_averaged["target_prediction"] = performances_target_prediction_averaged
    # a ligand with a NaN median is left out of that metric only (NicheNetR leaves it out of every metric)
    for e in performances_target_prediction_averaged.keys():
        performances_target_prediction_averaged[e] = [
            e for e in performances_target_prediction_averaged[e] if not np.isnan(e)
        ]
    if eval_res["performances_ligand_prediction"] is None:
        # ligand prediction could not be evaluated on any data set: only score target prediction
        return {
            "target_prediction": {
                metric: f(performances_target_prediction_averaged[metric])  # type: ignore[index, misc] # target prediction keys should be fine
                for metric, f in objective_fs["target_prediction"].items()
            },
            "ligand_prediction": dict.fromkeys(objective_fs["ligand_prediction"].keys(), 0),
        }
    ligand_evaluation_metrics = set(eval_res["performances_ligand_prediction"].columns)
    for e in ("metric", "group", "ligand"):
        ligand_evaluation_metrics.remove(e)
    ligand_activity_performance_setting_summary = (
        eval_res["performances_ligand_prediction"][list(chain(("metric",), ligand_evaluation_metrics))]
        .groupby("metric")
        .mean()
    )
    # compute a score for ligand prediction evaluation metrics (so we can rank them)
    ligand_activity_performance_setting_summary["score"] = [
        metric_score_f(
            **dict(zip(ligand_evaluation_metrics, mts, strict=True))
        )  # dictionary init takes ~1/6 as much time as geom avg? needs check...
        for mts in zip(
            *(ligand_activity_performance_setting_summary[met] for met in ligand_evaluation_metrics), strict=True
        )
    ]
    ligand_activity_performance_setting_summary = ligand_activity_performance_setting_summary.reset_index()
    # find the best target prediction evaluation metric by comparing the geometric average of each metric;
    # a NaN score (e.g. the log of a negative aupr_corrected) is never the best, unless all scores are NaN
    scores = ligand_activity_performance_setting_summary["score"].to_numpy(dtype=np.float64)
    best_metric = ligand_activity_performance_setting_summary["metric"].iloc[
        0 if np.isnan(scores).all() else int(np.nanargmax(scores))
    ]
    # only keep the best target prediction evaluation metric
    performances_ligand_prediction_summary = eval_res["performances_ligand_prediction"][
        eval_res["performances_ligand_prediction"]["metric"] == best_metric
    ]
    # median metric value for each metric per ligand
    performances_ligand_prediction_averaged: dict[str, Sequence[float]] = dict(
        zip(
            ligand_evaluation_metrics,
            zip(
                *(
                    _average_performances(
                        ligand,
                        performances_ligand_prediction_summary,
                        ligand_evaluation_metrics,  # type: ignore[arg-type] # error at runtime
                    )
                    for ligand in ligands
                ),
                strict=True,
            ),
            strict=True,
        )
    )
    performances_prediction_averaged["ligand_prediction"] = performances_ligand_prediction_averaged
    # a ligand with a NaN median is left out of that metric only (NicheNetR leaves it out of every metric)
    for e in performances_ligand_prediction_averaged.keys():
        performances_ligand_prediction_averaged[e] = [
            e for e in performances_ligand_prediction_averaged[e] if not np.isnan(e)
        ]
    # aggregate metrics over ligands
    return {
        metric_type: {metric: f(performances_prediction_averaged[metric_type][metric]) for metric, f in fs.items()}  # type: ignore[misc]
        for metric_type, fs in objective_fs.items()
    }


def _empty_solution(
    objective_fs: dict[
        Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, ObjectiveFunction]
    ],
) -> tuple[
    dict[str, None], dict[Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, float]]
]:
    # the scores have the keys of the objective functions, as those of compute_evaluation_scores
    return (
        {"weighted networks": None, "grn matrix": None, "ltf matrix": None, "ligand-target matrix": None},
        {
            "target_prediction": dict.fromkeys(objective_fs["target_prediction"], 0),
            "ligand_prediction": dict.fromkeys(objective_fs["ligand_prediction"], 0),
        },
    )


def construct_and_evaluate(
    source_weights: dict[GeneSymbol, float] | pd.DataFrame,
    lr_sig_hub: float,
    gr_hub: float,
    ltf_cutoff: float,
    damping_factor: float,
    lr_network: pd.DataFrame,
    gr_network: pd.DataFrame,
    sig_network: pd.DataFrame,
    evaluation_data: EvaluationData[GeneSymbol],
    return_all_matrices: bool = True,
    return_weighted_networks: bool = True,
    split_direct: Literal["no"] | Literal["ltf"] | Literal["tft"] | Literal["ltf-tft"] = "no",
    direct_coef: float = 0,
    ppr_implementation: Literal["nichenetr"] | Literal["scikit-network"] = "nichenetr",
    ligand_evaluation_metrics: Iterable[ligand_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    metric_score_f: MetricScoreFunction | None = None,
    objective_fs: dict[
        Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, ObjectiveFunction]
    ]
    | None = None,
    random_state: int | np.random.Generator | None = None,
) -> tuple[
    dict[str, Any], dict[Literal["target_prediction"] | Literal["ligand_prediction"], dict[eval_metric_t, float]]
]:
    """
    Construct and evaluate the ligand-target matrix.
    Returns the matrices and the prediction scores

    Parameters
    ----------
    source_weights : pandas.DataFrame or dictionary
        Dataframe or dictionary which contains the weights associated to each individual data source.
        Sources with higher weights will contribute more to the final model performance.
        Note that only interactions described by sources included here, will be retained during model construction.
    lr_sig_hub : float
        a number between 0 (no correction for hubiness) and 1 (maximal correction for hubiness)
    gr_hub : float
        a number between 0 (no correction for hubiness) and 1 (maximal correction for hubiness)
    ltf_cutoff : float
        ligand-tf scores beneath the "ltf_cutoff" quantile will be set to 0.
        Default: 0.99 such that only the 1 percent closest tfs will be considered as possible tfs downstream of the ligand of choice.
    damping_factor : float
        Only relevant when algorithm is PPR.
        In the PPR algorithm, the damping factor is the probability that the random walker will continue its walk on the graph;
        1-damping factor is the probability that the walker will return to the seed node.
    lr_network : pandas.DataFrame
        dataframe which contains ligand-receptor interactions
    gr_network : pandas.DataFrame
        dataframe which contains gene regulatory interactions
    sig_network : pandas.DataFrame
        dataframe which contains signaling interactions
    evaluation_data : EvaluationData
        The evaluation data
    return_all_matrices : bool
        whether or not to return the ligand-tf and tf-target matrices
    return_weighted_networks : bool
        whether or not to return the weighted networks
    split_direct : str
        Whether or not to split the matrix into direct and indirect submatrices and take a weighted average.
        "no": don't split;
        "ltf": split the ltf matrix: the direct part is the ligand's own score;
        "tft": split the tft matrix: the direct part are the regulatory links that start at a ligand (any ligand of
        lr_network or a requested ligand);
        "ltf-tft": split both the ltf and tft matrices;
        Default: "no"
    direct_coef : float
        The strength of direct links during matrix construction, should be between 0 and 1, not used when split_direct == 'no'
        note: a weighted average is computed between the RP originating from direct links and the RP originating from indirect links
    ppr_implementation : str
        Only relevant when algorithm is PPR. How personalized pagerank is computed:
        "nichenetr": the model of NicheNetR (igraph's PRPACK), the score that reaches a gene without outgoing links
        returns to the ligand (computed by power iteration, the scores agree with NicheNetR up to about 1e-9);
        "scikit-network": with scikit-network, as in nichenetpy 1.x (the scores differ from NicheNetR, increasingly
        for a higher damping_factor, see the Notes of model_construction.construct_ligand_tf_matrix). Needs
        scikit-network, which is not installed by default
        (`pip install nichenetpy[sknetwork]`).
        Default: "nichenetr"
    ligand_evaluation_metrics : Iterable of string
        the ligand prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg")
    target_evaluation_metrics : Iterable of string
        the target prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson")
    metric_score_f : Callable or None
        Function that takes ligand prediction evaluation metrics as input and returns a score that can be used to rank target
        prediction evaluation metrics. Note that all possible metrics are passed as arguments to the function.
        (tip: use `**kwargs` to make sure you catch them)
        If None, `metric_score_f_dct["NNv2"]` is used.
    objective_fs : dict of dict[str, Callable] or None
        Dictionary which maps the keys "target_prediction" and "ligand_prediction" to dictionaries which map metrics to
        functions that aggregate values of said metric. These functions are used to compute the optimization objectives
        which are aggregated from metric values computed over multiple data sets.
        If None, `objective_fs_dct["NNv2"]` is used.
    random_state : int or numpy.random.Generator or None
        seed or generator for the noise that replaces the all-zero columns of the ligand-target matrix before the
        evaluation (see `LigandActivityPredictor.replace_zero_col_by_noisy_scores`); with the same seed the scores are
        reproducible. If None, numpy's global random state is used.

    Returns
    -------
    dict
        A dictionary with keys 'weighted networks', 'grn matrix', 'ltf matrix' and 'ligand-target matrix'
    dict
        output of `compute_evaluation_scores`

    Raises
    ------
    TypeError
        if the arguments have the wrong type

    Notes
    -----
    If all source weights are 0, or all ligand-receptor and signaling sources have weight 0 (no ligand-signaling
    network), no model is constructed; if the constructed ligand-target matrix is all 0 (e.g. all gene regulatory
    sources have weight 0), it isn't evaluated. In both cases all values of the returned model are None and all
    prediction scores are 0.
    """
    _check_iterable(ligand_evaluation_metrics, "ligand_evaluation_metrics", "metric names")
    _check_iterable(target_evaluation_metrics, "target_evaluation_metrics", "metric names")
    weights = (
        source_weights
        if isinstance(source_weights, dict)
        else dict(zip(source_weights["source"].tolist(), source_weights["weight"].tolist(), strict=True))
    )
    # A model without ligand-signaling links (all ligand-receptor and signaling sources weighted 0 or not given)
    # can't propagate signals from ligands to transcription factors, so it is scored as an empty model instead of
    # being evaluated. Besides saving the evaluation, this avoids the ValueError from construct_ligand_tf_matrix
    # when none of the evaluation ligands are present in the remaining (gene regulatory) network.
    if objective_fs is None:
        objective_fs = objective_fs_dct["NNv2"]
    lr_sig_sources = set(lr_network["source"].unique()).union(sig_network["source"].unique())
    if sum(weights.values()) == 0 or all(weights.get(source, 0) == 0 for source in lr_sig_sources):
        return _empty_solution(objective_fs)
    model = construct_model_from_source_weights(
        source_weights,
        lr_sig_hub,
        gr_hub,
        ltf_cutoff,
        damping_factor,
        lr_network,
        gr_network,
        sig_network,
        # sorted, so the column order of the model (and the noise of replace_zero_col_by_noisy_scores) doesn't depend
        # on the iteration order of a set
        ligands=sorted(evaluation_data.get_ligands(), key=_ligand_sort_key),  # type: ignore[arg-type] # correct, mypy >= 2.5 infers the element type of the constrained GeneSymbol per constraint
        return_all_matrices=return_all_matrices,
        return_weighted_networks=return_weighted_networks,
        split_direct=split_direct,
        direct_coef=direct_coef,
        ppr_implementation=ppr_implementation,
    )
    # a column-major copy of the ligand-target matrix: column-major speeds up the nichenet analysis, which heavily
    # relies on column indexing (the optimization as a whole is also faster despite the copy each trial), and the copy
    # keeps the noise that replace_zero_col_by_noisy_scores puts in the all-zero columns (in place) out of the
    # returned model, as in nichenetr, which only adds it to the matrix it evaluates
    ligand2target, row_names, col_names = model["ligand-target matrix"]
    ligand2target = np.array(ligand2target, order="F")
    # an all-zero ligand-target matrix (e.g. all gene regulatory sources weighted 0) predicts nothing, it is scored as
    # an empty model as well
    if np.sum(ligand2target) == 0:
        return _empty_solution(objective_fs)
    predictor = LigandActivityPredictor(ligand2target, row_names, col_names)
    predictor.replace_zero_col_by_noisy_scores(random_state=random_state)
    scores = compute_evaluation_scores(
        evaluate_model(
            predictor,
            evaluation_data,
            ligand_evaluation_metrics=ligand_evaluation_metrics,
            target_evaluation_metrics=target_evaluation_metrics,
        ),
        sorted(evaluation_data.get_ligands(combination=True), key=_ligand_sort_key),
        metric_score_f=metric_score_f,
        objective_fs=objective_fs,
    )
    return (model, scores)


def weighted_stress_function(w: float, d1: float = 0.002, d2: float = 0.008) -> Callable[[float], float]:
    """
    Construct a weighted stress function

    Parameters
    ----------
    w : float
        the weight
    d1 : float
        a small correction
    d2 : float
        a small correction

    Returns
    -------
    Callable
        the weighted stress function
    """
    a = 0.75 * (1 - w) ** 2 + 2 * (1 - w) + d1
    b = a + 4 * w - 2
    c = 1 - np.tan(np.pi * (w - 0.5) / (1 + d2)) / np.tan(-np.pi / (2 * (1 + d2)))
    return lambda x: (
        (w / 2) * np.tan(-np.pi * (x - w) / b) + c
        if x <= w
        else c * (1 - np.tan(-np.pi * (x - w) / a) / np.tan(np.pi * (w - 1) / a))
    )


def choose_pareto_optimal_solution(objective_values: Iterable[Sequence[float]], weights: Iterable[float]) -> int:
    """
    Choose one solution from a set of pareto optimal solutions using the weighted stress function method

    Parameters
    ----------
    objective_values : Iterable of Iterable of float
        the values of the objectives for each solution
    weights : Iterable of float
        the preference weights of the objectives

    Returns
    -------
    int
        the chosen solution

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    if not isinstance(objective_values, Iterable):
        raise TypeError(f"objective_values should be iterable, was {type(objective_values)}")
    if not isinstance(weights, Iterable):
        raise TypeError(f"weights should be iterable, was {type(weights)}")
    # a new array: the caller's weights are not changed (and may be ints or a generator)
    weights = np.asarray(list(weights), dtype=np.float64)
    weights = weights / weights.sum()
    fs = [weighted_stress_function(weight) for weight in weights]
    return int(
        np.argmin(
            [
                sum(np.abs(fs[i](xs[i]) - fs[j](xs[j])) for j in range(len(xs)) for i in range(j))
                for xs in objective_values
            ]
        )
    )


def choose_pareto_optimal_solution_normalized(
    objective_values: Iterable[Iterable[float]], weights: Iterable[float]
) -> int:
    """
    Choose one solution from a set of pareto optimal solutions using the weighted stress function method on normalized objectives
    Objectives without variance (the same value for every solution) are not taken into account.

    Parameters
    ----------
    objective_values : Iterable of Iterable of float
        the values of the objectives for each solution
    weights : Iterable of float
        the preference weights of the objectives

    Returns
    -------
    int
        the chosen solution

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    # one array per objective (the values of all solutions for that objective)
    objectives = [np.asarray(vals, dtype=float) for vals in zip(*objective_values, strict=True)]
    weights = list(weights)
    # objectives without variance (the same value for every solution) are not taken into account, neither is their
    # weight: they can't distinguish between solutions, and min-max normalization would divide by zero for them;
    # the remaining weights are renormalized in choose_pareto_optimal_solution
    keep = [i for i, vals in enumerate(objectives) if vals.max() > vals.min()]
    if len(keep) == 0:
        return 0  # no objective has any variance: all solutions are equivalent
    normalized = [(objectives[i] - objectives[i].min()) / (objectives[i].max() - objectives[i].min()) for i in keep]
    return choose_pareto_optimal_solution(zip(*normalized, strict=True), [weights[i] for i in keep])
