from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_cox import svycoxph


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_cox_prediction"
SOURCES = REFERENCE.with_name("survey_cox_multistage") / "expected.json"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
INPUTS = json.loads(SOURCES.read_text())["results"]


def _assert_curves(actual, expected, *, finite_difference=False):
    for field, value in asdict(actual).items():
        if expected[field] is None:
            assert value is None
            continue
        tolerance = 3e-8 if finite_difference and field in ("variance_log_survival", "standard_errors") else 1e-12
        np.testing.assert_allclose(value, expected[field], rtol=tolerance, atol=tolerance, err_msg=field)


def _check_case(case, expected):
    model = svycoxph(**INPUTS[case["source"]]["input"], keep_model=True)
    profiles = case["profiles"]
    predicted = model.predict_survival(profiles, times=case["times"], model_strata=case.get("model_strata"))
    _assert_curves(predicted, expected["native"], finite_difference=True)
    if expected["survey"] is not None:
        point = model.predict_survival(profiles, convention="survey_4.5", se=False)
        variance = model.predict_survival(profiles, convention="survey_4.5")
        _assert_curves(point, expected["survey"]["point"])
        _assert_curves(variance, expected["survey"]["variance"])
        assert np.unique(point.time).size < len(point.time)
        assert np.max(np.abs(point.survival - variance.survival)) > .01


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_survey_cox_prediction_matches_recorded_r(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_survey_cox_prediction_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json"),
                             str(SOURCES)], capture_output=True, text=True, timeout=120, check=True)
    assert result.stderr == ""
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        _check_case(case, live[case["id"]])


def test_stratified_predictions_require_known_baselines_and_support_custom_times():
    model = svycoxph(**INPUTS["three_stages_stratified"]["input"], keep_model=True)
    profiles = [[.3, 1], [.3, 1]]
    strata = ["upper", "lower"]
    result = model.predict_survival(profiles, model_strata=strata)
    assert np.all(np.diff(result.time) > 0)
    assert np.all(np.diff(result.survival, axis=1) <= 0)
    assert np.min(result.variance_log_survival) >= 0
    assert np.max(np.abs(result.survival[0] - result.survival[1])) > .1
    alternative = model.predict_survival(profiles, model_strata=strata, times=[100, 0, 100], se=False)
    np.testing.assert_array_equal(alternative.survival[:, 0], alternative.survival[:, -1])
    np.testing.assert_array_equal(alternative.survival[:, 1], 1.)
    np.testing.assert_array_equal(alternative.survival[:, 0], result.survival[:, -1])
    assert alternative.variance_log_survival is None
    with pytest.raises(ValueError, match="identify the baseline stratum"):
        model.predict_survival(profiles)
    with pytest.raises(ValueError, match="unknown fitted baseline stratum"):
        model.predict_survival(profiles, model_strata=["unknown", "upper"])
    with pytest.raises(ValueError, match="requires an unstratified Cox model"):
        model.predict_survival(profiles, model_strata=strata, convention="survey_4.5")


def test_censored_baseline_stratum_has_no_jump():
    model = svycoxph(
        [2, 1, 4, 3, 6, 5, 7, 8, 10, 9], [0, 1, 0, 1, 1, 1, 0, 0, 0, 0],
        [1, 0, 0, 1, 1, 0, 1, 0, 1, 0], np.ones(10),
        model_strata=["Y"] * 6 + ["N"] * 4, keep_model=True,
    )
    curve = model.predict_survival([0, 1], model_strata=["N", "N"], times=[0, 8, 100])
    np.testing.assert_array_equal(curve.survival, np.ones((2, 3)))
    np.testing.assert_array_equal(curve.variance_log_survival, np.zeros((2, 3)))


def test_large_relative_risk_decays_at_first_event_without_overflow_warning():
    model = svycoxph(**INPUTS["two_stages"]["input"], keep_model=True)
    profile = model.coefficients * 1e5
    result = model.predict_survival(profile, times=[0, 5])
    np.testing.assert_array_equal(result.survival, [[1., 0.]])
    np.testing.assert_array_equal(result.standard_errors, [[0., 0.]])
