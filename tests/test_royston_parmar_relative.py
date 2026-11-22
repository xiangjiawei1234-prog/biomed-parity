import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import (
    fit_royston_parmar,
    royston_parmar_log_likelihood,
)


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_relative"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["results"]


def _times(values):
    return np.asarray([
        np.inf if value is None else -np.inf if value == "neg-inf" else value
        for value in values
    ], dtype=float)


def _controls(case):
    return {name: case[name] for name in ("knots", "scale", "timescale")}


def _parameter_rows(case, parameters):
    n_knots = len(case["knots"])
    gamma = np.tile(np.asarray(parameters[:n_knots], dtype=float), (len(case["left"]), 1))
    gamma[:, 0] += np.asarray(case["design"]) * parameters[n_knots]
    if "ancillary" in case:
        gamma[:, 1] += np.asarray(case["ancillary"]) * parameters[n_knots + 1]
    return gamma


def _check_log_likelihood(case, expected):
    left = _times(case["left"])
    right = _times(case["right"])
    background = np.asarray(case["background"])
    entry = case.get("entry", np.zeros(len(left)))
    gamma = case["gamma"] if case["kind"] == "loglik" else _parameter_rows(case, case["initial"])
    observed = royston_parmar_log_likelihood(
        left, right, gamma, entry=entry, weights=case["weights"],
        background_hazard=background, **_controls(case),
    )
    np.testing.assert_allclose(observed, expected["log_likelihood"], rtol=0, atol=2e-12)
    contributions = [
        royston_parmar_log_likelihood(
            [low], [high], coefficients, entry=start,
            background_hazard=rate, **_controls(case),
        )
        for low, high, coefficients, start, rate in zip(left, right, gamma, entry, background)
    ]
    np.testing.assert_allclose(contributions, expected["individual"], rtol=0, atol=1e-12)


def _check_fit(case, expected):
    left = _times(case["left"])
    right = _times(case["right"])
    background = np.asarray(case["background"])
    ancillary = {1: case["ancillary"]} if "ancillary" in case else None
    options = dict(entry=case.get("entry"), weights=case["weights"], **_controls(case))
    fitted = fit_royston_parmar(
        left, right, case["design"], ancillary=ancillary, initial=case["initial"],
        background_hazard=background, **options,
    )
    assert fitted.relative_survival
    assert fitted.n_observations == len(left)
    parameters = np.concatenate((fitted.gamma, fitted.coefficients, *fitted.ancillary_coefficients.values()))
    np.testing.assert_allclose(parameters, expected["estimate"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(fitted.log_likelihood, expected["log_likelihood"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(fitted.covariance, expected["vcov_independent"], rtol=5e-5, atol=2e-6)
    # R relies on a finite-difference Hessian for mixed censoring.
    vcov_tolerance = 2e-6 if case["response"] == "counting" else 3e-5
    np.testing.assert_allclose(fitted.covariance, expected["vcov"], rtol=2e-4, atol=vcov_tolerance)
    evaluated_at_reference = royston_parmar_log_likelihood(
        left, right, _parameter_rows(case, expected["estimate"]),
        background_hazard=background, **options,
    )
    np.testing.assert_allclose(
        evaluated_at_reference, expected["log_likelihood_independent"], rtol=0, atol=2e-12,
    )
    for profile, prediction in zip(case["predict"], expected["predictions"], strict=True):
        ancillary = {1: [profile["ancillary"]]} if "ancillary" in profile else None
        actual = fitted.predict(profile["time"], [profile["design"]],
                                entry=profile["entry"], ancillary=ancillary)
        for measure, value in prediction.items():
            np.testing.assert_allclose(getattr(actual, measure), value, rtol=3e-6, atol=1e-8)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_relative_model_against_flexsurv_snapshot(case):
    check = _check_fit if case["kind"] == "fit" else _check_log_likelihood
    check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_relative_model_against_live_flexsurv():
    env = os.environ.copy()
    reference = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, env=env, timeout=120,
    )
    outputs = json.loads(result.stdout)["results"]
    for case in CASES:
        expected = outputs[case["id"]]
        check = _check_fit if "estimate" in expected else _check_log_likelihood
        check(case, expected)


@pytest.mark.parametrize("background", [np.nan, np.inf, -7.0])
def test_censored_population_rates_do_not_change_the_partial_likelihood(background):
    left, right = [0.4, 1.0, 1.2], [0.4, 1.5, np.inf]
    gamma = [np.log(0.25), 1.0]
    likelihood = royston_parmar_log_likelihood(
        left, right, gamma, background_hazard=[1.25, 1.0, background],
    )
    expected = np.log(0.25 + 1.25) - 0.25 * np.sum(left)
    np.testing.assert_allclose(likelihood, expected, rtol=0, atol=2e-15)


def test_observation_with_zero_weight_does_not_require_background_inputs():
    gamma = [np.log(0.25), 1.0]
    likelihood = royston_parmar_log_likelihood(
        [0.4, 1.0], [0.4, 1.0], gamma, weights=[1.0, 0.0], background_hazard=[0.1, np.nan],
    )
    np.testing.assert_allclose(likelihood, np.log(0.25 + 0.1) - 0.25 * 0.4, rtol=0, atol=2e-15)


def test_zero_population_rates_preserve_the_ordinary_fit():
    case = next(case for case in CASES if case["id"] == "mixed-censoring-odds")
    inputs = _times(case["left"]), _times(case["right"]), case["design"]
    options = dict(weights=case["weights"], initial=case["initial"], **_controls(case))
    plain = fit_royston_parmar(*inputs, **options)
    relative = fit_royston_parmar(*inputs, background_hazard=0.0, **options)
    assert relative.relative_survival and not plain.relative_survival
    assert relative.log_likelihood == plain.log_likelihood
    np.testing.assert_array_equal(relative.gamma, plain.gamma)
    np.testing.assert_array_equal(relative.coefficients, plain.coefficients)
    np.testing.assert_array_equal(relative.covariance, plain.covariance)


@pytest.mark.parametrize("background", [[-0.1, 0.0], [np.nan, 0.0], [0.1, 1.01], [0.1, np.inf]])
def test_invalid_background_rates_or_probabilities_are_rejected(background):
    with pytest.raises(ValueError, match="background_hazard must give nonnegative event rates"):
        royston_parmar_log_likelihood([0.5, 1.0], [0.5, 1.4], [-0.3, 1.0], background_hazard=background)
