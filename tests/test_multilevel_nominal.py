import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.chained_imputation import mice_impute
from biomed_parity.multilevel_nominal import (
    TwoLevelNominalOptions,
    _update_utilities,
    impute_two_level_nominal,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_nominal_reference"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _inputs(case):
    category = {label: i for i, label in enumerate(case["categories"])}
    y = np.array([np.nan if label is None else category[label] for label in case["outcome"]])
    predictors = np.column_stack([case["cluster"], case["predictor"]])
    return y, predictors


def _assert_moments(draws, expected, ref_mcse):
    batches = draws.reshape((10, -1, *draws.shape[1:])).mean(axis=1)
    error = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(10), ref_mcse)
    assert np.all(abs(draws.mean(axis=0) - expected) <= 4 * error + .015)


def _check_reference(case):
    y, predictors = _inputs(case)
    levels = np.arange(len(case["categories"]))
    missing = np.flatnonzero(np.isnan(y))
    draws = impute_two_level_nominal(
        y, predictors, [-2, 2 if case["slope"] else 1], levels=levels, m=300, seed=2391,
        options=TwoLevelNominalOptions(burn_in=2000, thin=30, random_prior_scale=case["prior"]),
    )
    for mask in (case["sporadic"], case["systematic"]):
        positions = np.searchsorted(missing, mask["rows"])
        fractions = (draws[:, positions, None] == levels).mean(axis=1)
        _assert_moments(fractions, mask["probabilities"], mask["mcse"])
    rows = np.asarray(case["systematic"]["rows"])
    left, right = np.triu_indices(len(rows), k=1)
    same_cluster = predictors[rows[left], 0] == predictors[rows[right], 0]
    positions = np.searchsorted(missing, rows)
    agreement = (draws[:, positions[left[same_cluster]]] == draws[:, positions[right[same_cluster]]]).mean(axis=1)
    _assert_moments(agreement, case["cluster_agreement"], case["agreement_mcse"])


@pytest.mark.parametrize("model", ["random-intercept", "random-slope"])
def test_two_level_nominal_matches_jomo_predictive_moments(model):
    _check_reference(EXPECTED if model == "random-intercept" else EXPECTED["random_slope"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_two_level_nominal_live_jomo():
    result = subprocess.run(["Rscript", str(REFERENCE / "oracle.R")], check=True, capture_output=True, text=True)
    reference = json.loads(result.stdout)
    _check_reference(reference)
    _check_reference(reference["random_slope"])


def test_two_level_nominal_runs_in_string_labelled_mice_chain():
    y, predictors = _inputs(EXPECTED)
    labels = EXPECTED["categories"]
    outcome = np.array([np.nan if np.isnan(label) else labels[int(label)] for label in y], dtype=object)
    data = np.column_stack([predictors.astype(object), outcome])
    result = mice_impute(
        data, methods=[None, None, "2l.nominal"], predictor_matrix=[[0, 0, 0], [0, 0, 0], [-2, 1, 0]],
        category_levels={2: labels}, two_level_options={2: TwoLevelNominalOptions(burn_in=24, thin=1)},
        m=2, iterations=2, seed=53,
    )
    np.testing.assert_array_equal(result.completed[:, np.isfinite(y), 2], np.tile(outcome[np.isfinite(y)], (2, 1)))
    assert np.isin(result.completed[:, np.isnan(y), 2], labels).all()


@pytest.mark.parametrize("dimension", [1, 3])
def test_latent_updates_preserve_observed_categories_in_extreme_tails(dimension):
    categories = np.arange(dimension + 1)
    latent = np.full((len(categories), dimension), -.2)
    latent[np.arange(dimension), np.arange(dimension)] = .2
    location = np.linspace(-60, 60, latent.size).reshape(latent.shape)
    precision = np.linalg.inv((np.eye(dimension) + 1) / 2)
    rng = np.random.default_rng(951)
    for _ in range(5):
        _update_utilities(latent, location, categories, precision, -3., 4., rng)
        assigned = np.where(latent.max(axis=1) > 0, latent.argmax(axis=1), dimension)
        np.testing.assert_array_equal(assigned, categories)
        assert ((latent >= -3.) & (latent <= 4.)).all()
