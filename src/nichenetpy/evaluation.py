from collections.abc import ItemsView, Iterable, Iterator, KeysView, Sequence, ValuesView
from itertools import chain
from typing import Any, Generic, Literal, overload

import numpy as np
import pandas as pd

from nichenetpy.metrics import calculate_evaluation_metrics
from nichenetpy.prediction import LigandActivityPredictor
from nichenetpy.typing import (
    GeneSymbol,
    _as_gene,
    _as_metrics,
    _check_iterable,
    _combination_name,
    _reiterable,
    ligand_eval_metric_t,
    target_eval_metric_t,
)
from nichenetpy.utils import is_ligand_active


class EvaluationData(Generic[GeneSymbol]):
    """
    Data which can be used for model evaluation. Each item needs to contain

        * a ligand

        * the genes that were regulated by the ligand

    Parameters
    ----------
    obj : dict or Iterable of dict or pandas.DataFrame
        Iterable of a ligand with it's corresponding genes and optionally a name/key for the data element.
        Needs to contain at least a mapping for `key_name`, `ligand_name` and `de_genes_name`
    key_name : string
        the name of the key field in the data elements
    ligand_name : string
        the name of the ligand in the data elements
    de_genes_name : string
        the name of the target genes in the data elements

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if the arguments are invalid

    Attributes
    ----------
    _data : dict
        the data elements
    _key_name : string
        the name of the key field in the data elements
    _ligand_name : string
        the name of the ligand in the data elements
    _de_genes_name : string
        the name of the target genes in the data elements
    """

    def __init__(
        self,
        obj: dict[str, dict[str, Any]] | Iterable[dict[str, dict[str, Any]]] | ItemsView | pd.DataFrame | None = None,
        key_name: str = "name",
        ligand_name: str = "from",
        de_genes_name: str = "response",
    ) -> None:
        self._data: dict[str, dict[str, Any]] = {}
        self._key_name = key_name
        self._ligand_name = ligand_name
        self._de_genes_name = de_genes_name
        if obj is not None:
            if isinstance(obj, dict):
                for key, val in obj.items():
                    self[key] = val  # pyright: ignore[reportArgumentType] # a dict of settings has str keys
            elif type(obj) is pd.DataFrame:
                for key, val in zip(
                    obj[key_name],
                    (
                        dict(zip(obj.columns, row, strict=True))
                        for row in zip(*(obj[col] for col in obj.columns), strict=True)
                    ),
                    strict=True,
                ):
                    self[key] = val
            elif isinstance(obj, ItemsView):
                for key, val in obj:
                    self[key] = val
            elif isinstance(obj, Iterable):
                for item in obj:
                    self.add(item)  # type: ignore[arg-type] # obj has type Iterable[dict[str, dict]] due to above conditions
            else:
                raise TypeError(f"obj should have type dict, pandas.DataFrame, ItemsView or Iterable, was {type(obj)}")

    @property
    def key_name(self) -> str:
        """The name of the key field in the data elements."""
        return self._key_name

    @property
    def ligand_name(self) -> str:
        """The name of the ligand field in the data elements."""
        return self._ligand_name

    @property
    def de_genes_name(self) -> str:
        """The name of the target genes field in the data elements."""
        return self._de_genes_name

    def __getitem__(self, key: str) -> dict[str, Any]:
        return self._data[key]

    def __setitem__(self, key: str, val: dict[str, Any]) -> None:
        """
        Set the data element with the specified key; the key replaces the key_name value of the element.

        Parameters
        ----------
        key : str
            the name of the data element
        val : dict
            the data element, with the ligand_name and de_genes_name keys

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the data element is invalid
        """
        if not isinstance(key, str):
            raise TypeError(f"the key of a data element should have type str, was {type(key)}")
        if not isinstance(val, dict):
            raise TypeError(f"a data element should have type dict, was {type(val)}")
        self._data[key] = self._validated(val, key)

    def _validated(self, item: dict[str, Any], key: str) -> dict[str, Any]:
        # a shallow copy of the data element with its key and the ligand(s) as Python str/int: a single gene or a
        # combination (a list or tuple of genes, stored as a list), numpy integers are converted
        if self._ligand_name not in item:
            raise ValueError(f"item should have a '{self._ligand_name}' key")
        ligand = item[self._ligand_name]
        name = f"'{self._ligand_name}'"
        ligand = [_as_gene(e, name) for e in ligand] if isinstance(ligand, (list, tuple)) else _as_gene(ligand, name)
        if self._de_genes_name not in item:
            raise ValueError(f"item should have a '{self._de_genes_name}' key")
        if not isinstance(item[self._de_genes_name], dict):
            raise ValueError(f"'{self._de_genes_name}' does not map to a dict")
        return {**item, self._key_name: key, self._ligand_name: ligand}

    def add(self, item: dict[str, Any]) -> None:
        """
        Add a dictionary which maps the following keys

            * `key_name` -> the name of the data element

            * `ligand_name` -> the ligand

            * `de_genes_name` -> the target genes

        Parameters
        ----------
        item : dict
            the data element to add

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        """
        if not isinstance(item, dict):
            raise TypeError(f"item should have type dict, was {type(item)}")
        if self._key_name not in item:
            raise ValueError(f"item should have a '{self._key_name}' key")
        if not isinstance(item[self._key_name], str):
            raise ValueError(f"'{self._key_name}' does not map to a string")
        self._data[item[self._key_name]] = self._validated(item, item[self._key_name])

    def add_all(self, items: Iterable[dict[str, Any]]) -> None:
        """
        Adds dictionaries which map the following keys

            * `key_name` -> the name of the data element

            * `ligand_name` -> the ligand

            * `de_genes_name` -> the target genes

        Parameters
        ----------
        items : Iterable of dict
            the data elements to add

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        ValueError
            if the arguments are invalid
        """
        for item in items:
            self.add(item)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._data.values())

    def __len__(self) -> int:
        return len(self._data)

    def keys(self) -> KeysView[str]:
        """
        Returns the keys of the data elements

        Returns
        -------
        Iterable
            the keys of the data elements
        """
        return self._data.keys()

    def values(self) -> ValuesView[dict[str, Any]]:
        """
        Returns the data elements

        Returns
        -------
        Iterable
            the data elements
        """
        return self._data.values()

    def items(self) -> ItemsView[str, dict[str, Any]]:
        """
        Returns the data elements along with the corresponding keys

        Returns
        -------
        Iterable of tuple
            (key, value) tuples where the values are the data elements
        """
        return self._data.items()

    @overload
    def get_ligands(self, combination: Literal[True] = True) -> set[GeneSymbol | Sequence[GeneSymbol]]: ...

    @overload
    def get_ligands(self, combination: Literal[False]) -> set[GeneSymbol]: ...

    @overload
    def get_ligands(self, combination: bool = True) -> set[GeneSymbol] | set[GeneSymbol | Sequence[GeneSymbol]]: ...

    def get_ligands(self, combination: bool = True) -> set[GeneSymbol] | set[GeneSymbol | Sequence[GeneSymbol]]:
        """
        Extract all ligands from the evaluation data.

        Parameters
        ----------
        combination : bool
            whether to include combinations of ligands in the output

        Returns
        -------
        set
            a set which contains all ligands present in the evaluation data

        Raises
        ------
        TypeError
            if the arguments have the wrong type
        """
        if type(combination) is not bool:
            raise TypeError(f"combination should have type bool, was {type(combination)}")
        output = set()
        for setting in self.values():
            # the ligand field set by ligand_name
            ligand = setting[self._ligand_name]
            # a single gene or a list of genes (see add)
            if not isinstance(ligand, (list, tuple)):
                output.add(ligand)
            else:
                if combination:
                    output.add(tuple(ligand))
                for single_ligand in ligand:
                    output.add(single_ligand)
        return output

    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert the evaluation data to a pandas.DataFrame

        Returns
        -------
        pandas.DataFrame
            the evaluation data as a dataframe: a row per data element, the key, ligand and DE genes columns first,
            then a column for every other field of the data elements (NaN for a data element without that field), in
            the order in which they first occur (without rows if there is no evaluation data)
        """
        # the key, ligand and DE genes fields first, then the other fields in the order in which they first occur (the
        # order of a set changes between Python processes)
        fields = dict.fromkeys(
            chain(
                (self._key_name, self._ligand_name, self._de_genes_name),
                (field for setting in self._data.values() for field in setting),
            )
        )
        return pd.DataFrame(
            {field: [setting.get(field, np.nan) for setting in self._data.values()] for field in fields},
            columns=list(fields),
        )

    def get_applicable_evaluation_datasets(
        self, predictor: LigandActivityPredictor[GeneSymbol], combination: bool = True
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """
        Get the subset of applicable evaluation data
        (evaluation data where the ligand is present in the ligand-target matrix and there is at least one true sample for a gene that is present in the ligand-target matrix)

        Parameters
        ----------
        predictor : LigandActivityPredictor
            the ligand activity predictor
        combination : bool
            whether or not to allow combinations of ligands

        Yields
        ------
        str
            the key of the dataset
        dict
            the applicable dataset

        Raises
        ------
        TypeError
            if predictor doesn't have type LigandActivityPredictor (when the iteration starts)
        """
        if not isinstance(predictor, LigandActivityPredictor):
            raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
        ligands = predictor.get_ligands()
        pred_genes = predictor.get_genes()
        for k, gs in self._data.items():
            ligand = gs[self._ligand_name]
            if isinstance(ligand, (list, tuple)):
                ligand = _combination_name(ligand) if combination else None
            if ligand is not None and ligand in ligands:
                res = iter(gs[self._de_genes_name].items())
                is_app = False
                try:
                    while not is_app:
                        gene, val = next(res)
                        # a true target is 1 (or True), not -1 of a -1/1 response
                        is_app = gene in pred_genes and val == 1
                except StopIteration:
                    pass
                if is_app:
                    yield (k, gs)


def get_single_ligand_importances(
    predictor: LigandActivityPredictor[GeneSymbol],
    evaluation_data: Iterable[dict[str, Any]],
    all_ligands: Iterable[GeneSymbol],
    target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
) -> pd.DataFrame:
    """
    Get ligand importance measures for ligands based on how well a single, individual, ligand can predict
    an observed response. Assess how well every ligand of interest is able to predict the observed transcriptional
    response in a particular dataset, according to the ligand-target model. It can be assumed that the ligand
    that best predicts the observed response, is more likely to be the true ligand.

    Parameters
    ----------
    predictor : LigandActivityPredictor
        the ligand activity predictor
    evaluation_data : EvaluationData or Iterable of dict
        An EvaluationData object (its key_name, ligand_name and de_genes_name are used) or an Iterable of
        dictionaries that have the following keys:

            name: the name of the setting

            from:  the ligand which is known to be active in the setting

            response:   the observed target response, indicates for a gene whether it was a target (1)
                        or not (0 or -1) in the setting of interest
    all_ligands : Iterable of gene_t
        the possible ligands that will be considered for the ligand activity state prediction (the rows of each setting
        are in this order, a set is sorted)
    target_evaluation_metrics : Iterable of string
        the target prediction evaluation metrics to compute

    Returns
    -------
    pandas.DataFrame
        A data frame with for each ligand - data set combination, classification evaluation metrics indicating
        how well the query ligand predicts the response in the particular dataset. Evaluation metrics are
        the same as in evaluate_target_prediction. In addition to the metrics, the name of the particular setting,
        the name of the query ligand (test_ligand), the name of the true active ligand (if known: ligand).

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    ValueError
        if target_evaluation_metrics contains a name that isn't a target prediction evaluation metric
    nichenetpy.exception.NotInModelError
        if a ligand of all_ligands is not in the ligand-target matrix
    nichenetpy.exception.NoTrueSamplesError
        if the response of a setting has no true target among the genes of the ligand-target matrix (a ValueError)
    """
    _check_iterable(target_evaluation_metrics, "target_evaluation_metrics", "metric names")
    _check_iterable(all_ligands, "all_ligands", "ligands")
    if not isinstance(predictor, LigandActivityPredictor):
        raise TypeError(f"predictor should have type LigandActivityPredictor, was {type(predictor)}")
    if not isinstance(evaluation_data, Iterable):
        raise TypeError(f"evaluation_data should have type Iterable[dict], was {type(evaluation_data)}")
    # sorted (a fixed column order), and used for every row
    target_evaluation_metrics = sorted(target_evaluation_metrics)
    # the field names of the settings: those of an EvaluationData, otherwise the documented keys
    if isinstance(evaluation_data, EvaluationData):
        key_name = evaluation_data.key_name
        ligand_name = evaluation_data.ligand_name
        de_genes_name = evaluation_data.de_genes_name
    else:
        key_name, ligand_name, de_genes_name = "name", "from", "response"
    # iterated once per setting; a set is sorted (its order changes between Python processes)
    all_ligands = sorted(all_ligands) if isinstance(all_ligands, (set, frozenset)) else _reiterable(all_ligands)
    """
    target prediction score:
        - the column of the ligand is taken from the ligand-target matrix
        - this vector can be used to create a simple target predictor by choosing a threshold to compare the vector components with
        if a component is larger than this threshold the associated gene is predicted to be differentially expressed
        - a few threshold are chosen and for each target gene predictor the precision and recall are computed
        - the area under the precision recall curve is computed
    """
    # one row per (setting, test ligand): the metrics, the setting, the test ligand and the true ligand
    rows = []
    for setting in evaluation_data:
        # the genes of the setting's response are matched to the model once for all ligands
        for ligand, metrics in zip(
            all_ligands,
            predictor._evaluate_target_predictions(all_ligands, setting[de_genes_name], target_evaluation_metrics),
            strict=True,
        ):
            rows.append(
                [metrics[m] for m in target_evaluation_metrics] + [setting[key_name], ligand, setting[ligand_name]]
            )
    return pd.DataFrame(rows, columns=[*target_evaluation_metrics, "setting", "test_ligand", "true_ligand"])


def evaluate_single_importances_ligand_prediction(
    importances: pd.DataFrame,
    group: str,
    allow_nan: bool = False,
    ligand_evaluation_metrics: Iterable[ligand_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
    target_evaluation_metrics: Iterable[target_eval_metric_t] = ("aupr", "aupr_corrected", "auroc", "pearson"),
) -> pd.DataFrame:
    """
    Evaluate how well a single ligand importance metric is able to predict the true activity state of a ligand.
    For this it is assumed, that ligand importance measures for truely active ligands will be higher than for
    non-active ligands. Several classification evaluation metrics for the prediction are calculated and variable
    importance scores can be extracted to rank the different importance measures in order of importance for ligand
    activity state prediction.

    Parameters
    ----------
    importances : pandas.DataFrame
        A data frame containing at least folowing variables: setting, test_ligand, ligand and one or more feature importance scores.
        test_ligand denotes the name of a possibly active ligand, true_ligand the name of the truely active ligand.
    group : str
        the setting of interest
    allow_nan : bool
        if True, return nan values in case a specific metric is undefined, if False the errors are not caught
    ligand_evaluation_metrics : Iterable of string
        the ligand prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson", "map", "ndcg")
    target_evaluation_metrics : Iterable of string
        the target prediction evaluation metrics to compute, must be a subset of ("aupr", "aupr_corrected", "auroc", "pearson")

    Returns
    -------
    pandas.DataFrame
        A data frame containing classification evaluation metrics for the ligand activity state prediction.

    Raises
    ------
    TypeError
        if the arguments have the wrong type
    """
    _check_iterable(ligand_evaluation_metrics, "ligand_evaluation_metrics", "metric names")
    # used twice: for the rows and as the metric column
    target_evaluation_metrics = _as_metrics(target_evaluation_metrics, "target_evaluation_metrics")
    if type(importances) is not pd.DataFrame:
        raise TypeError(f"importances should have type pandas.DataFrame, was {type(importances)}")
    if not isinstance(group, str):
        raise TypeError(f"group should have type str, was {type(group)}")
    importances = importances[importances["setting"] == group]
    added = is_ligand_active(importances)
    # sorted, as the results of calculate_evaluation_metrics below, and used for every target metric
    ligand_evaluation_metrics = sorted(ligand_evaluation_metrics)
    """
    target prediction score:
        - the column of the ligand is taken from the ligand-target matrix
        - this vector can be used to create a simple target predictor by choosing a threshold to compare the vector components with
        if a component is larger than this threshold the associated gene is predicted to be differentially expressed
        - a few threshold are chosen and for each target gene predictor the precision and recall are computed
        - the area under the precision recall curve is computed
    ligand prediction score:
        The same principle is applied here but in stead of a column from the ligand-target matrix you use the vector of AUPRs of the ligands
    """
    output = pd.DataFrame(
        dict(
            zip(
                ligand_evaluation_metrics,
                zip(
                    *(
                        list(
                            zip(
                                *sorted(
                                    calculate_evaluation_metrics(
                                        list(importances[metric]),
                                        added,
                                        metrics=ligand_evaluation_metrics,
                                        allow_nan=allow_nan,
                                    ).items(),
                                    key=lambda x: x[0],
                                ),
                                strict=True,
                            )
                        )[1]
                        for metric in target_evaluation_metrics
                    ),
                    strict=True,
                ),
                strict=True,
            )
        )
    )
    output["group"] = group
    output["ligand"] = [importances["true_ligand"].iloc[0]] * len(output)
    output["metric"] = target_evaluation_metrics  # type: ignore[call-overload] # behaves as expected
    return output.reindex(list(chain(["metric", "group", "ligand"], ligand_evaluation_metrics)), axis=1)
