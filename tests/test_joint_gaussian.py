import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_gaussian import (
    GaussianJointParameters,
    fit_gaussian_joint,
    gaussian_joint_log_likelihood,
)
from biomed_parity.joint_prediction import JointPredictionDraw, dynamic_survival_prediction


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "joint_gaussian"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text())


def _data_options(case, data):
    observed = [data[key] for key in ("times", "measurements", "exit_time", "event")]
    options = dict(
        baseline_breakpoints=case["breakpoints"],
        entry=data.get("entry"),
        longitudinal_design=data.get("longitudinal_design"),
        survival_design=data.get("survival_design"),
    )
    return observed, options


def _check_likelihood(case, expected):
    observed, options = _data_options(case, case)
    params = GaussianJointParameters(**case["parameters"])
    result = gaussian_joint_log_likelihood(*observed, params, **options, quadrature_order=33)
    for name, value in expected.items():
        np.testing.assert_allclose(getattr(result, name), value, rtol=0, atol=1e-10, err_msg=name)


def _check_fit(case, data):
    observed, options = _data_options(case, data)
    result = fit_gaussian_joint(*observed, **options, random_slope=case["random_slope"])
    assert result.converged and data["expected"]["converged"], result.message
    np.testing.assert_array_equal(result.baseline_breakpoints, case["breakpoints"])
    for name, value in data["expected"].items():
        if name not in ("converged", "log_likelihood", "covariance"):
            np.testing.assert_allclose(getattr(result.parameters, name), value, rtol=0, atol=2e-5, err_msg=name)
    assert result.log_likelihood == pytest.approx(data["expected"]["log_likelihood"], abs=2e-7)
    calculated = gaussian_joint_log_likelihood(*observed, result.parameters, **options)
    assert calculated.log_likelihood == pytest.approx(result.log_likelihood, abs=1e-10)
    np.testing.assert_allclose(result.covariance, data["expected"]["covariance"], rtol=3e-3, atol=3e-5)
    assert result.parameter_names[:6] == (
        "longitudinal_intercept", "longitudinal_slope", "longitudinal_coefficients[0]",
        "survival_coefficients[0]", "association", "residual_sd",
    )
    assert len(result.parameter_names) == len(result.covariance)
    assert np.linalg.eigvalsh(result.covariance)[0] > 0


@pytest.mark.parametrize("case", CASES["likelihood"], ids=lambda case: case["id"])
def test_joint_likelihood_against_independent_adaptive_r_integration(case):
    _check_likelihood(case, EXPECTED["likelihood"][case["id"]])


@pytest.mark.parametrize("case", CASES["fit"], ids=lambda case: case["id"])
def test_joint_estimation_against_r_reference(case):
    _check_fit(case, EXPECTED["fit"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_gaussian_joint_model():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, timeout=150, check=True,
    )
    fresh = json.loads(output.stdout)
    for case in CASES["likelihood"]:
        _check_likelihood(case, fresh["likelihood"][case["id"]])
    for case in CASES["fit"]:
        _check_fit(case, fresh["fit"][case["id"]])


def test_no_marker_and_zero_latent_variance_is_piecewise_exponential():
    parameters = GaussianJointParameters(1.0, 0, 0.5, [[0]], [0.2, 0.4, 0], 0.5)
    times = [0.2, 1.0, 1.7, 3.0]
    events = [1, 1, 0, 0]
    entry = [0, 0.5, 0.7, 0.9]
    result = gaussian_joint_log_likelihood(
        [[], [], [], []], [[], [], [], []], times, events, parameters,
        baseline_breakpoints=[1.0, 2.5], entry=entry,
    )
    def hazard(time):
        return np.exp(0.5) * (0.2 * np.minimum(time, 1.) + 0.4 * np.clip(np.asarray(time) - 1., 0., 1.5))
    expected = hazard(entry) - hazard(times) + np.r_[np.log([0.2, 0.4]) + 0.5, 0., 0.]
    np.testing.assert_allclose(result.individual, expected, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(result.longitudinal, np.zeros(4))
    impossible = gaussian_joint_log_likelihood(
        [[]], [[]], [3], [1], parameters, baseline_breakpoints=[1, 2.5],
    )
    assert impossible.log_likelihood == -np.inf


def test_periods_without_events_are_on_the_boundary():
    case = CASES["fit"][0]
    data = EXPECTED["fit"][case["id"]]
    observed, options = _data_options(case, data)
    options["baseline_breakpoints"] = [*case["breakpoints"], max(data["exit_time"]) + 1]
    result = fit_gaussian_joint(*observed, **options)
    assert result.converged
    assert result.parameters.baseline_rates[-1] == 0.0
    assert result.parameter_names[-1] == "baseline_rates[2]"
    np.testing.assert_array_equal(result.covariance[-1], 0.0)
    short_fit = fit_gaussian_joint(*observed, **options, max_iterations=1)
    assert not short_fit.converged
    assert short_fit.covariance is None


def test_fit_predicts_new_subject_using_both_design_rows():
    case = CASES["fit"][0]
    data = EXPECTED["fit"][case["id"]]
    observed, options = _data_options(case, data)
    result = fit_gaussian_joint(*observed, **options, compute_covariance=False)
    p = result.parameters
    x, z = 1., -0.7
    history = ([0.1, 0.7], [1.4, 1.7], 1.0, [1., 1.3, 4.2])
    prediction = result.predict_survival(*history, longitudinal_covariates=[x], survival_covariates=[z])
    draw = JointPredictionDraw(
        p.longitudinal_intercept + x * p.longitudinal_coefficients[0], p.longitudinal_slope,
        p.residual_sd, p.random_effect_covariance, p.baseline_rates, p.association,
        z * p.survival_coefficients[0],
    )
    reference = dynamic_survival_prediction(*history, [draw], baseline_breakpoints=case["breakpoints"])
    np.testing.assert_array_equal(prediction.risk, reference.risk)
    assert prediction.risk_credible_intervals is None
    with pytest.raises(ValueError, match="survival_covariates must match"):
        result.predict_survival(*history, longitudinal_covariates=[x])


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"residual_sd": 0}, "residual_sd"),
        ({"random_effect_covariance": [[1, 2], [2, 1]]}, "positive semidefinite"),
        ({"baseline_rates": []}, "baseline_rates"),
        ({"longitudinal_coefficients": [1]}, "coefficient vectors"),
    ],
)
def test_joint_model_diagnoses_inconsistent_parameters(change, error):
    parameters = GaussianJointParameters(0, 0, 1, [[1]], [0.5], 0)
    with pytest.raises(ValueError, match=error):
        gaussian_joint_log_likelihood([[0]], [[1]], [2], [1], replace(parameters, **change))


def test_joint_fit_diagnoses_missing_event_and_inestimable_marker_design():
    with pytest.raises(ValueError, match="at least one observed event"):
        fit_gaussian_joint([[]], [[]], [1], [0])
    with pytest.raises(ValueError, match="full-rank design"):
        fit_gaussian_joint([[0, 0]], [[0, 1]], [1], [1])
