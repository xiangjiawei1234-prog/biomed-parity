import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_parametric import IntervalParametricFit, _gamma_logs, _general_gamma_logs, fit_interval_parametric


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_parametric"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, reference):
    results = {result["id"]: result for result in reference["cases"]}
    expected = results[case["id"]]
    observations = reference["datasets"][case["dataset"]] if "dataset" in case else reference["data"]
    prediction = reference["prediction"]
    count = case["covariates"]
    design = np.asarray(observations["moderators"])[:, :count] if count else None
    profiles = np.asarray(prediction["moderators"])[:, :count] if count else None
    fit = fit_interval_parametric(
        observations["left"], np.asarray(observations["right"], dtype=float), design,
        distribution=case["distribution"], model=case["model"],
        weights=observations["weights"] if case.get("weighted") else None,
        positive_shape=case.get("positive_shape", False),
    )
    np.testing.assert_array_equal(fit.baseline_parameter_names, expected["names"][:len(fit.baseline_parameters)])
    np.testing.assert_allclose(np.r_[fit.baseline_parameters, fit.coefficients], expected["parameters"],
                               rtol=0, atol=4e-7)
    np.testing.assert_allclose(fit.center, expected["center"], rtol=0, atol=1e-14)
    for key in ("log_likelihood", "independent_likelihood"):
        assert fit.log_likelihood == pytest.approx(expected[key], abs=5e-10, rel=0)
    if expected["covariance"] is not None:
        np.testing.assert_allclose(fit.covariance, expected["covariance"], rtol=0, atol=5e-5)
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
    if case["distribution"] == "generalgamma":
        np.testing.assert_allclose(expected["public_raw_shape_quantiles"], expected["public_raw_shape_reference_quantiles"],
                                   rtol=0, atol=3e-13)
        assert np.max(np.abs(np.asarray(expected["public_event_probability"]) - expected["event_probability"])) > 0.1
        if case.get("positive_shape"):
            assert fit.baseline_parameters[2] == pytest.approx(np.exp(expected["public_log_shape"]), abs=4e-7, rel=0)
            assert np.max(np.abs(np.asarray(expected["public_raw_shape_quantiles"]) - expected["quantiles"])) > 4
        else:
            assert fit.baseline_parameters[2] < 0


def _check_extreme_probabilities(reference):
    for case in reference["gamma_tails"]:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            actual = _gamma_logs(np.log(case["points"]), case["shape"])
        expected = (case["log_cdf"], case["log_survival"], case["log_kernel"])
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-11)

    for case in reference["gamma_tail_predictions"]:
        fit = IntervalParametricFit(
            "gamma", "ph", ("log_shape", "log_scale"), np.log([case["shape"], case["scale"]]),
            np.array([case["eta"]]), np.eye(3), np.zeros(1), np.nan,
        )
        predicted = fit.quantile(case["probability"], [1])
        np.testing.assert_allclose(predicted, case["quantile"], rtol=3e-12, atol=0)
        np.testing.assert_allclose(fit.event_probability(predicted, [1]), case["probability"], rtol=3e-12, atol=0)

    for case in reference["general_gamma_limit"]:
        parameters = np.array([case["location"], np.log(case["scale"]), case["shape"]])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            actual = _general_gamma_logs(np.log(case["points"]), parameters)
        expected = (case["log_cdf"], case["log_survival"], case["log_density"])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-10)
        fit = IntervalParametricFit("generalgamma", "ph", ("mu", "log_s", "Q"), parameters, np.empty(0),
                                    np.eye(3), np.empty(0), np.nan)
        p = [0, .001, .02, .3, .9, .99, 1]
        np.testing.assert_allclose(fit.event_probability(fit.quantile(p)), p, rtol=0, atol=3e-12)


def test_gamma_log_tails_and_generalized_gamma_normal_limit():
    _check_extreme_probabilities(EXPECTED)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_cdf, log_survival, _ = _gamma_logs(np.array([-900., -850.]), 0.001)
    np.testing.assert_allclose(np.exp(log_cdf) + np.exp(log_survival), 1, rtol=0, atol=3e-16)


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
    _check_extreme_probabilities(reference)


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
    with pytest.raises(ValueError, match="positive_shape"):
        fit_interval_parametric([1, 2, 3], [1, 2, 3], distribution="gamma", positive_shape=True)
