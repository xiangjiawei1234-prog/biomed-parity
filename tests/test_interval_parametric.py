import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_parametric import fit_interval_parametric


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_parametric"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, reference):
    results = {result["id"]: result for result in reference["cases"]}
    expected = results[case["id"]]
    observations = reference["data"]
    prediction = reference["prediction"]
    count = case["covariates"]
    design = np.asarray(observations["moderators"])[:, :count] if count else None
    profiles = np.asarray(prediction["moderators"])[:, :count] if count else None
    fit = fit_interval_parametric(
        observations["left"], np.asarray(observations["right"], dtype=float), design,
        distribution=case["distribution"], model=case["model"],
        weights=observations["weights"] if case.get("weighted") else None,
    )
    np.testing.assert_array_equal(fit.baseline_parameter_names, expected["names"][:len(fit.baseline_parameters)])
    np.testing.assert_allclose(np.r_[fit.baseline_parameters, fit.coefficients], expected["parameters"],
                               rtol=0, atol=4e-7)
    np.testing.assert_allclose(fit.center, expected["center"], rtol=0, atol=1e-14)
    for key in ("log_likelihood", "independent_likelihood"):
        assert fit.log_likelihood == pytest.approx(expected[key], abs=5e-10, rel=0)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], rtol=0, atol=4e-5)
    np.testing.assert_allclose(fit.covariance, expected["independent_covariance"], rtol=0, atol=8e-8)
    assert np.all(np.linalg.eigvalsh(fit.covariance) > 0)
    times = prediction["times"]
    probabilities = prediction["probabilities"]
    for moderators, probability_key, quantile_key in (
        (profiles, "event_probability", "quantiles"),
        (None, "baseline_probability", "baseline_quantiles"),
    ):
        np.testing.assert_allclose(fit.event_probability(times, moderators), expected[probability_key],
                                   rtol=0, atol=2e-7)
        quantiles = fit.quantile(probabilities, moderators)
        np.testing.assert_allclose(quantiles, expected[quantile_key], rtol=0, atol=2e-6)
        np.testing.assert_allclose(fit.event_probability(quantiles, moderators), probabilities,
                                   rtol=0, atol=3e-14)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_parametric_interval_models_match_r_snapshot(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_parametric_interval_models_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    reference = json.loads(run.stdout)
    for case in CASES:
        _check(case, reference)


def test_exponential_exact_and_right_censored_weighted_fit():
    time = np.array([0.9, 1.4, 2.1, 4.8, 5.5])
    event = np.array([True, True, False, True, False])
    weights = np.array([0.7, 1.2, 4.2, 1.6, 1.5])
    right = np.where(event, time, np.nan)
    events = weights[event].sum()
    scale = (weights @ time) / events
    fit = fit_interval_parametric(time, right, distribution="exponential", weights=weights)
    np.testing.assert_allclose(fit.baseline_parameters, [np.log(scale)], atol=2e-8, rtol=0)
    np.testing.assert_allclose(fit.covariance, [[1 / events]], atol=2e-8, rtol=0)
    assert fit.log_likelihood == pytest.approx(-events * (1 + np.log(scale)), abs=1e-12, rel=0)
    np.testing.assert_array_equal(fit.event_probability([0, np.inf]), [0, 1])
    np.testing.assert_array_equal(fit.survival([0, np.inf]), [1, 0])
    np.testing.assert_array_equal(fit.quantile([0, 1]), [0, np.inf])


def test_case_weights_scale_likelihood_and_information_not_point_estimates():
    observations = EXPECTED["data"]
    design = np.asarray(observations["moderators"])
    right = np.asarray(observations["right"], dtype=float)
    weights = np.asarray(observations["weights"])
    fit = fit_interval_parametric(observations["left"], right, design, weights=weights)
    scaled = fit_interval_parametric(observations["left"], right, design, weights=weights * 3)
    np.testing.assert_allclose(scaled.baseline_parameters, fit.baseline_parameters, rtol=0, atol=2e-8)
    np.testing.assert_allclose(scaled.coefficients, fit.coefficients, rtol=0, atol=2e-8)
    np.testing.assert_allclose(3 * scaled.covariance, fit.covariance, rtol=0, atol=2e-8)
    assert scaled.log_likelihood == pytest.approx(3 * fit.log_likelihood, abs=1e-10, rel=0)


def test_parametric_fit_rejects_nonidentifiable_design_and_times():
    with pytest.raises(ValueError, match="full rank"):
        fit_interval_parametric([1, 2, 3, 4], [1, 2, 3, 4], np.ones((4, 1)))
    with pytest.raises(ValueError, match="constant censoring direction"):
        fit_interval_parametric([1, 2, 3], [np.inf] * 3)
    with pytest.raises(ValueError, match="event times must be positive"):
        fit_interval_parametric([0, 2, 3], [0, 2, 3])
