# type: ignore

"""
Here we test the EvaluationData class.
"""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest

from nichenetpy.evaluation import EvaluationData
from nichenetpy.prediction import LigandActivityPredictor


def test_empty_evaluation_data_to_dataframe():
    # no rows, the key, ligand and DE genes columns
    df = EvaluationData().to_dataframe()
    assert len(df) == 0
    assert df.columns.tolist() == ["name", "from", "response"]
    df = EvaluationData(key_name="key", ligand_name="ligand", de_genes_name="de").to_dataframe()
    assert df.columns.tolist() == ["key", "ligand", "de"]


@pytest.mark.parametrize("reverse", [False, True])
def test_evaluation_data_to_dataframe_fields(reverse):
    # the key, ligand and DE genes columns first, then every other field in the order in which it first occurs, NaN
    # for a setting without it; the same columns whichever setting comes first
    settings = [
        {"response": {"g0": 1}, "from": "L1", "name": "s1"},
        {"name": "s2", "from": "L2", "response": {"g0": 0}, "source": "GEO", "type": "primary"},
        {"name": "s3", "type": "secondary", "from": "L3", "response": {"g0": 1}},
    ]
    if reverse:
        settings = settings[::-1]
    df = EvaluationData(settings).to_dataframe()
    expected_extra = ["type", "source"] if reverse else ["source", "type"]
    assert df.columns.tolist() == ["name", "from", "response", *expected_extra]
    rows = df.set_index("name")
    assert rows.loc["s1"].isna().tolist() == [False, False, True, True]
    assert rows.loc["s2", "source"] == "GEO"
    assert rows.loc["s3", "type"] == "secondary"
    assert pd.isna(rows.loc["s3", "source"])


def test_evaluation_data_dict_subclass():
    # a dict subclass (e.g. an OrderedDict) is accepted as a dict everywhere
    setting = OrderedDict({"name": "s1", "from": "L1", "response": OrderedDict({"g0": 1, "g1": 0})})
    expected = EvaluationData([{"name": "s1", "from": "L1", "response": {"g0": 1, "g1": 0}}]).to_dataframe()
    for data in (
        EvaluationData(OrderedDict({"s1": setting})),
        EvaluationData([setting]),
    ):
        assert data.to_dataframe().to_dict() == expected.to_dict()
    data = EvaluationData()
    data["s1"] = setting
    assert data.to_dataframe().to_dict() == expected.to_dict()
    data = EvaluationData()
    data.add(setting)
    assert data.to_dataframe().to_dict() == expected.to_dict()


def test_get_applicable_evaluation_datasets():
    # applicable = the ligand is in the model and at least one true response gene is in the model
    predictor = LigandActivityPredictor(
        np.asfortranarray([[0.5, 0.1], [0.2, 0.3], [0.0, 0.4]]), ["g1", "g2", "g3"], ["L1", "L2"]
    )
    data = EvaluationData(
        [
            {"name": "applicable", "from": "L1", "response": {"g1": False, "g2": True}},
            {"name": "all_false", "from": "L1", "response": {"g1": False, "g2": False}},
            {"name": "true_gene_not_in_model", "from": "L2", "response": {"gX": True, "g1": False}},
            {"name": "empty_response", "from": "L2", "response": {}},
            {"name": "ligand_not_in_model", "from": "LX", "response": {"g1": True}},
        ]
    )
    assert [key for key, _ in data.get_applicable_evaluation_datasets(predictor)] == ["applicable"]


def test_minus_one_one_response():
    # in a -1/1 response -1 is false: a dataset whose only true gene isn't in the model isn't applicable, and the
    # metrics are those of the same response as 0/1
    predictor = LigandActivityPredictor(
        np.asfortranarray([[0.5, 0.1], [0.2, 0.3], [0.0, 0.4]]), ["g1", "g2", "g3"], ["L1", "L2"]
    )
    data = EvaluationData(
        [
            {"name": "applicable", "from": "L1", "response": {"g1": -1, "g2": 1}},
            {"name": "all_false", "from": "L1", "response": {"g1": -1, "g2": -1}},
            {"name": "true_gene_not_in_model", "from": "L2", "response": {"gX": 1, "g1": -1}},
        ]
    )
    assert [key for key, _ in data.get_applicable_evaluation_datasets(predictor)] == ["applicable"]
    zero_one = {"g1": 1, "g2": 0, "g3": 0}
    minus_one_one = {"g1": 1, "g2": -1, "g3": -1}
    assert predictor.evaluate_target_prediction("L2", minus_one_one) == pytest.approx(
        predictor.evaluate_target_prediction("L2", zero_one)
    )
