import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._censoring import _CensoringCox
from biomed_parity._censoring_exact import _ExactCensoringCox


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "censoring_exact"
RECORDS = json.loads((REFERENCE_DIR / "expected.json").read_text())["cases"]


def _fit_inputs(record):
    time, status, groups = (np.asarray(record[name]) for name in ("time", "status", "groups"))
    design = np.asarray(record["covariates"]) if record["covariates"] is not None else np.empty((len(time), 0))
    return time, status, design, groups


def _evaluate(fitted, record):
    time, status = (np.asarray(record[name]) for name in ("time", "status"))
    sensitivity = np.asarray(record["sensitivity"])
    weights, influences = [], []
    for index, horizon in enumerate(record["horizon"]):
        weight, included = fitted.weights_at((time <= horizon) & (status > 0), time > horizon, horizon)
        weights.append(weight)
        influences.append(fitted.sampling_influence(sensitivity[:, index], included))
    return np.column_stack(weights), np.column_stack(influences)


def _check(record):
    time, status, design, groups = _fit_inputs(record)
    exact = _ExactCensoringCox.fit(time, status == 0, design, groups)
    weights, influence = _evaluate(exact, record)
    np.testing.assert_allclose(weights, record["weights"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(influence, record["influence"], atol=2e-10, rtol=0)
    # The Cox fit standardizes design columns. The R oracle differentiates
    # their original-unit coefficients under the same positive case weights.
    expected_beta = np.asarray(record["coefficient_derivative"]) * design.std(axis=0)
    np.testing.assert_allclose(exact.coefficient_influence, expected_beta, atol=2e-9, rtol=0)
    np.testing.assert_allclose(influence.sum(axis=0), 0, atol=2e-10, rtol=0)
    old = _CensoringCox.fit(time, status == 0, design, groups)
    weights_before, approximate = _evaluate(old, record)
    np.testing.assert_array_equal(weights_before, weights)
    if record["id"].startswith("tied"):
        assert np.max(np.abs(approximate - influence)) > .05
    else:
        np.testing.assert_allclose(approximate, influence, atol=2e-12, rtol=0)
    if record["id"] == "tied_covariates_and_empty_stratum":
        only_a = np.asarray(record["sensitivity"])[:, 2]
        np.testing.assert_array_equal(only_a[groups != "A"], 0.)
        assert np.max(np.abs(influence[groups == "B", 2])) > .1
        np.testing.assert_array_equal(influence[groups == "C"], 0.)
    if record["id"] == "no_censoring":
        np.testing.assert_array_equal(weights, 1.)
        np.testing.assert_array_equal(influence, 0.)


@pytest.mark.parametrize("record", RECORDS, ids=lambda record: record["id"])
def test_efron_censoring_derivatives_against_recorded_r(record):
    _check(record)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_efron_censoring_derivatives():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        text=True, capture_output=True, check=True, timeout=90,
    )
    for record in json.loads(output.stdout)["cases"]:
        _check(record)
