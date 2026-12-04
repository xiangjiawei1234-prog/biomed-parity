import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.chained_imputation import mice_impute


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "chained_imputation_labels"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _inputs(reference):
    data = np.column_stack(tuple(np.asarray(column, dtype=object) for column in reference["data"].values()))
    levels = dict(enumerate(reference["labels"], start=1))
    predictor_matrix = np.zeros((4, 4), dtype=int)
    predictor_matrix[2:, :2] = 1
    return data, levels, predictor_matrix


def _check_distribution(reference):
    data, levels, predictor_matrix = _inputs(reference)
    result = mice_impute(
        data, methods=[None, None, "logreg", "polr"], category_levels=levels, predictor_matrix=predictor_matrix,
        m=600, iterations=1, seed=15582,
    )
    assert result.completed.dtype == object
    for column, name in [(2, "binary"), (3, "severity")]:
        missing = result.where[:, column]
        labels = levels[column]
        values = result.completed[:, missing, column]
        scores = np.column_stack([(values == label).mean(axis=0) for label in labels])
        actual = np.asarray(reference[name])
        se = np.sqrt(scores * (1 - scores) / len(values) + actual * (1 - actual) / reference["draws"])
        assert np.all(np.abs(scores - actual) <= 5 * se + .025)
        assert result.factor_labels[column] == tuple(labels)
        indices = np.stack([values == label for label in labels], axis=-1)
        means = np.sum(indices * np.arange(1, len(labels) + 1), axis=-1).mean(axis=-1)
        np.testing.assert_allclose(result.chain_mean[:, 0, column], means, atol=1e-15)


def test_string_factor_imputation_matches_r_snapshot():
    _check_distribution(EXPECTED)


def test_string_labels_and_codes_produce_the_same_seeded_imputations():
    data, labels, predictors = _inputs(EXPECTED)
    codes = data.copy()
    for col, categories in labels.items():
        index = {label: i for i, label in enumerate(categories)}
        codes[:, col] = [np.nan if value is None else index[value] for value in codes[:, col]]
    options = dict(methods=[None, None, "logreg", "polr"], predictor_matrix=predictors, m=6, iterations=2, seed=822)
    labelled = mice_impute(data.tolist(), category_levels=labels, **options)
    numeric = mice_impute(codes.astype(float), category_levels={col: list(range(len(ids))) for col, ids in labels.items()},
                         **options)
    assert labelled.factor_labels == {col: tuple(ids) for col, ids in labels.items()}
    for col, ids in labels.items():
        expected = np.asarray(ids, dtype=object)[numeric.completed[..., col].astype(int)]
        np.testing.assert_array_equal(labelled.completed[..., col], expected)


def test_labelled_initialization_and_passive_callback():
    data = [[1., "small"], [2., None], [5., "large"], [8., None]]
    initial = [[1., "small"], [2., "large"], [5., "large"], [8., "small"]]
    levels = {1: ["small", "large"]}

    def classify(current):
        assert current[0, 1] == "small"
        return np.where(current[:, 0] <= 3, "small", "large")

    result = mice_impute(data, methods=[None, classify], initial=initial, category_levels=levels, m=1, iterations=1)
    np.testing.assert_array_equal(result.completed[0, :, 1], ["small", "small", "large", "large"])
    assert result.chain_mean[0, 0, 1] == 1.5
    with pytest.raises(ValueError, match="declared string labels"):
        mice_impute(data, methods=[None, classify], category_levels={1: ["small", "medium"]})


def test_string_binary_chooses_logistic_imputation_by_default():
    data, levels, predictors = _inputs(EXPECTED)
    data = data[:, :3]
    settings = dict(category_levels={key: levels[key] for key in (1, 2)}, predictor_matrix=predictors[:3, :3],
                    m=3, iterations=2, seed=920)
    implicit = mice_impute(data, **settings)
    explicit = mice_impute(data, methods=[None, None, "logreg"], **settings)
    np.testing.assert_array_equal(implicit.completed, explicit.completed)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_string_factor_imputation_matches_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    _check_distribution(json.loads(output))
