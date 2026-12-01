import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_odds_spline import (
    fit_interval_odds_spline,
    interval_odds_spline_basis,
    interval_odds_spline_log_likelihood,
)


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_odds_spline"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _data(case):
    i = np.arange(1, case["n"] + 1)
    x = np.column_stack((np.sin(i * 1.8) + (i % 7 - 3) / 6, (i * 17) % 13 < 6))
    entry = 0.08 + (i * 37 % 29) / 55 if case["delayed"] else np.zeros(len(i))
    rate = 1.1 * np.exp(x @ np.array([0.5, -0.25]))
    u = (i * 331 % 997 + 1) / 999
    event = ((1 + rate * entry) / u - 1) / rate
    last = 1.6 + (i * 67 % 19) / 11
    censored = event > last
    exact = ~censored & (i % 4 == 0)
    left = np.where(censored, last, np.where(exact, event, np.floor(event * 3) / 3))
    right = np.where(censored, np.inf, np.where(exact, event, np.minimum(left + 1 / 3, last)))
    weights = np.where(i % 37 == 0, 0, 0.5 + (i * 9 % 7) / 8) if case["weighted"] else np.ones(len(i))
    return left, right, x, entry, weights


def _basis(case):
    integral, derivative = interval_odds_spline_basis(case["time"], case["knots"], order=case["order"])
    np.testing.assert_allclose(integral, case["i"], atol=5e-14)
    np.testing.assert_allclose(derivative, case["m"], atol=5e-14)


def _fit_against_reference(left, right, x, entry, weights, case, expected):
    options = {"order": case["order"], "entry": entry, "weights": weights}
    fitted = fit_interval_odds_spline(
        left, right, x, **options, knots=case.get("knots"), n_knots=case.get("n_knots"),
    )
    np.testing.assert_allclose(fitted.knots, expected["knots"], atol=1e-13)
    np.testing.assert_allclose(fitted.coefficients, expected["coefficients"], atol=3e-6, rtol=0)
    np.testing.assert_allclose(fitted.spline_coefficients, expected["spline_coefficients"], rtol=3e-4, atol=3e-5)
    assert fitted.log_likelihood == pytest.approx(expected["log_likelihood"], abs=8e-8)
    np.testing.assert_allclose(
        fitted.covariance, np.asarray(expected["covariance"], dtype=float), atol=5e-6, rtol=2e-3,
    )
    np.testing.assert_allclose(fitted.standard_error, expected["se"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fitted.confidence_interval(), expected["ci"], atol=6e-6, rtol=0)
    npar = len(fitted.covariance)
    nobs = np.count_nonzero(weights)
    assert fitted.nobs == nobs
    assert fitted.aic == pytest.approx(2 * (npar - expected["log_likelihood"]), abs=1.6e-7)
    assert fitted.bic == pytest.approx(npar * np.log(nobs) - 2 * expected["log_likelihood"], abs=1.6e-7)
    fixed = interval_odds_spline_log_likelihood(
        left, right, x, knots=expected["knots"], coefficients=expected["coefficients"],
        spline_coefficients=expected["spline_coefficients"], **options,
    )
    assert fixed == pytest.approx(expected["log_likelihood"], abs=1e-10)
    p = fitted.predict([0.1, 0.75, 1.6, 2.5, 3], [0.35, 1], entry=0.62)
    np.testing.assert_allclose(
        np.column_stack((p.odds, p.survival, p.hazard, p.density)), expected["prediction"], atol=1e-5, rtol=5e-6,
    )
    return fitted


@pytest.mark.parametrize("case", EXPECTED["basis"], ids=lambda p: str(p["order"]))
def test_interval_odds_spline_bases_match_r_snapshot(case):
    _basis(case)


@pytest.mark.parametrize("case", CASES, ids=lambda p: p["id"])
def test_interval_odds_spline_fits_match_r_snapshot(case):
    _fit_against_reference(*_data(case), case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_interval_odds_spline_matches_live_r():
    env = os.environ.copy()
    if reference := env.get("BIOMED_REGPO_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json"), "--data"],
        check=True, capture_output=True, text=True, env=env, timeout=120,
    )
    expected = json.loads(run.stdout)
    for case in expected["basis"]:
        _basis(case)
    for case in CASES:
        _fit_against_reference(*_data(case), case, expected["results"][case["id"]])
    official = expected["upstream"]
    data = np.array(official["data"], dtype=float)
    fitted = _fit_against_reference(
        data[:, 0], data[:, 1], data[:, 3:], data[:, 2], np.ones(len(data)), {"order": 3, "n_knots": 9}, official,
    )
    np.testing.assert_allclose(fitted.coefficients, official["public"]["coefficients"], atol=8e-6, rtol=0)
    np.testing.assert_allclose(fitted.standard_error, official["public"]["se"], atol=3e-6, rtol=0)
    assert fitted.aic == pytest.approx(official["public"]["aic"], abs=8e-8)
    assert fitted.bic == pytest.approx(official["public"]["bic"], abs=8e-8)


def test_narrow_interval_remains_distinct_from_exact_event():
    left = 1.1
    right = np.nextafter(left, np.inf)
    options = dict(order=1, knots=[0, 2], spline_coefficients=[4], entry=0.5)
    fitted = interval_odds_spline_log_likelihood([left], [right], **options)
    expected = np.log(2 * (right - left)) + np.log(2) - np.log1p(2 * left) - np.log1p(2 * right)
    assert fitted == pytest.approx(expected, abs=2e-14)
    exact = interval_odds_spline_log_likelihood([left], [left], **options)
    assert exact == pytest.approx(2 * (np.log(2) - np.log1p(2 * left)), abs=2e-14)


def test_conditional_prediction_and_boundary_covariance():
    case = CASES[0]
    left, right, design, entry, weights = _data(case)
    fitted = fit_interval_odds_spline(left, right, design, entry=entry, weights=weights,
                                      knots=case["knots"], order=case["order"])
    assert fitted.spline_coefficients[-1] == 0.0
    assert np.isnan(fitted.covariance[-1]).all()
    assert np.isfinite(fitted.standard_error).all()
    times = np.array([0.1, 0.5, 1.4, 2.9, 3.4, np.inf])
    profiles = np.array([[0.0, 0.0], [1.0, 0.0]])[:, None, :]
    baseline = fitted.predict(times, profiles)
    conditional = fitted.predict(times, profiles, entry=0.5)
    np.testing.assert_allclose(conditional.survival, np.minimum(1, baseline.survival / baseline.survival[:, [1]]))
    np.testing.assert_array_equal(conditional.hazard[:, :2], 0)
    np.testing.assert_allclose(conditional.density, conditional.hazard * conditional.survival)
    np.testing.assert_array_equal(conditional.survival[:, -2], conditional.survival[:, -1])
    assert (conditional.survival[:, -1] > 0).all()
    np.testing.assert_array_equal(fitted.predict(0.9).survival, fitted.predict(0.9, [0, 0]).survival)


def test_validation_for_observation_and_knot_support():
    with pytest.raises(ValueError, match="strictly after entry"):
        fit_interval_odds_spline([0, 2], [1, 2], entry=[1, 0.5])
    with pytest.raises(ValueError, match="zero probability"):
        fit_interval_odds_spline([1, 2, 3], [1, 3, np.inf], knots=[1.1, 4])
    with pytest.raises(ValueError, match="at least one event"):
        fit_interval_odds_spline([1, 3], [np.inf, np.nan])
    with pytest.raises(ValueError, match="strictly increasing"):
        interval_odds_spline_basis([0, 1], [0, 0.5, 0.5, 1])
    with pytest.raises(ValueError, match="positive integer"):
        interval_odds_spline_basis(1, [0, 1], order=True)


def test_initialization_and_weight_replication():
    case = CASES[1]
    left, right, x, entry, _ = _data(case)
    selected = np.arange(len(left)) % 4 == 0
    weights = 1 + selected.astype(int)
    fitted = fit_interval_odds_spline(
        left, right, x, entry=entry, weights=weights, n_knots=4,
        initial_coefficients=[0.4, -0.3], initial_spline_coefficients=[1, 1, 1, 1, 1],
    )
    duplicate = np.repeat(np.arange(len(left)), weights)
    expanded = fit_interval_odds_spline(left[duplicate], right[duplicate], x[duplicate], n_knots=4)
    np.testing.assert_allclose(fitted.coefficients, expanded.coefficients, atol=5e-9)
    np.testing.assert_allclose(fitted.covariance, expanded.covariance, atol=4e-8)
    assert fitted.log_likelihood == pytest.approx(expanded.log_likelihood, abs=2e-11)
    with pytest.raises(ValueError, match="initial coefficients must give a finite"):
        fit_interval_odds_spline(left, right, x, n_knots=4, initial_spline_coefficients=np.zeros(5))
