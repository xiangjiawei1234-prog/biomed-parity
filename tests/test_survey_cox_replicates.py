import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_cox_replicates import svycoxph_replicates
from biomed_parity.survey_replicates import svrepdesign


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "survey_cox_replicates"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _model(case, *, design=None, convention="positive_weights", keep_model=False):
    template = case["design"] if design is None else design
    options = {key: case[key] for key in ("start", "model_strata", "subset", "ties")}
    return svycoxph_replicates(case["time"], case["status"], case["moderators"], svrepdesign(**template),
                               convention=convention, keep_model=keep_model, **options)


def _check(case, convention):
    fit = _model(case, convention=convention, keep_model=True)
    for field, expected in case[convention].items():
        np.testing.assert_allclose(getattr(fit, field), expected, atol=5e-9, rtol=0)
    selected = np.ones(len(case["time"]), bool) if case["subset"] is None else case["subset"]
    np.testing.assert_array_equal(fit.included, selected)
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    prediction = case["prediction"]
    options = dict(times=prediction["time"], model_strata=prediction["model_strata"])
    curve = fit.predict_survival(prediction["profiles"], **options, full_covariance=True, return_replicates=True)
    np.testing.assert_array_equal(curve.time, prediction["time"])
    np.testing.assert_array_equal(curve.valid_replicates, np.ones(len(fit.replicate_estimates), dtype=bool))
    for field, expected in prediction[convention].items():
        np.testing.assert_allclose(getattr(curve, field), expected, atol=1.2e-8, rtol=0)
    np.testing.assert_allclose(np.diag(curve.covariance_log_survival), curve.variance_log_survival.ravel(),
                               atol=2e-15, rtol=0)
    diagonal = fit.predict_survival(prediction["profiles"], **options)
    np.testing.assert_array_equal(diagonal.variance_log_survival, curve.variance_log_survival)
    assert diagonal.covariance_log_survival is None
    assert diagonal.replicate_cumulative_hazard is None
    point = fit.predict_survival(prediction["profiles"], **options, se=False)
    np.testing.assert_array_equal(point.survival, curve.survival)
    assert point.standard_errors is None
    assert point.valid_replicates is None


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
@pytest.mark.parametrize("convention", ["positive_weights", "survey_4.5"])
def test_replicate_cox_matches_r_snapshot(case, convention):
    _check(case, convention)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for a live R oracle")
def test_replicate_cox_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    run = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _check(case, "positive_weights")
        _check(case, "survey_4.5")


def test_zero_weight_tied_events_change_efron_partial_likelihood():
    case = EXPECTED["cases"][0]
    positive = _model(case)
    compatible = _model(case, convention="survey_4.5")
    np.testing.assert_array_equal(positive.coefficients, compatible.coefficients)
    assert np.max(np.abs(positive.replicate_estimates - compatible.replicate_estimates)) > .009


def test_invalid_replicates_are_excluded_from_the_variance():
    case = EXPECTED["cases"][1]
    weights = np.asarray(case["design"]["repweights"]).copy()
    weights[:, 0] = 0.0
    weights[np.asarray(case["status"], dtype=bool), 1] = 0.0
    weights[np.asarray(case["moderators"])[:, 1] != 0, 2] = 0.0
    specification = dict(case["design"], repweights=weights)
    with pytest.warns(RuntimeWarning, match="3 invalid Cox replicate fits"):
        fit = _model(case, design=specification, keep_model=True)
    assert np.isnan(fit.replicate_estimates[:3]).all()
    replicates = fit.replicate_estimates[3:]
    rscales = np.asarray(specification["rscales"])[3:]
    center = replicates[rscales > 0].mean(axis=0)
    deviation = replicates - center
    np.testing.assert_allclose(fit.variance_center, center, atol=1e-15, rtol=0)
    np.testing.assert_allclose(fit.covariance, specification["scale"] * (deviation.T * rscales) @ deviation,
                               atol=1e-15, rtol=0)
    curve = fit.predict_survival([[0.2, 0.]], times=[1., 6., 10.], return_replicates=True)
    np.testing.assert_array_equal(curve.valid_replicates, [False] * 3 + [True] * len(replicates))
    assert np.isnan(curve.replicate_cumulative_hazard[:3]).all()
    with pytest.raises(ValueError, match="positive finite replicate weight normalization"):
        _model(case, design=specification, convention="survey_4.5")
    with pytest.raises(ValueError, match="no replicate produced"):
        _model(case, design=dict(specification, repweights=np.zeros_like(weights)))


def test_curve_replicate_requires_all_requested_baseline_strata():
    case = EXPECTED["cases"][2]
    weights = np.asarray(case["design"]["repweights"]).copy()
    absent = np.asarray(case["model_strata"]) == "B"
    weights[absent, 0] = 0.
    fit = _model(case, design=dict(case["design"], repweights=weights), keep_model=True)
    assert np.isfinite(fit.replicate_estimates).all()
    profiles = [[.2, 0.], [.4, 1.]]
    grid = [0., 6., 10., 10.]
    only_a = fit.predict_survival(profiles, model_strata=["A", "A"], times=grid)
    both = fit.predict_survival(profiles, model_strata=["A", "B"], times=grid, return_replicates=True)
    assert only_a.valid_replicates.all()
    assert not both.valid_replicates[0]
    assert both.valid_replicates[1:].all()
    assert np.isnan(both.replicate_cumulative_hazard[0]).all()
    np.testing.assert_array_equal(both.survival[:, -1], both.survival[:, -2])
    weights[absent] = 0.
    fit = _model(case, design=dict(case["design"], repweights=weights), keep_model=True)
    with pytest.raises(ValueError, match="finite full-sample and replicate hazards"):
        fit.predict_survival(profiles, model_strata=["A", "B"])
