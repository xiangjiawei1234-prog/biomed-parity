import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_parametric import fit_interval_parametric


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_parametric_truncation"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _upper_bound(data):
    return [np.inf if value is None else value for value in data]


def _check(case):
    data = case["data"]
    fit = fit_interval_parametric(
        data["left"], _upper_bound(data["right"]), np.asarray(data["x"])[:, None],
        distribution=case["distribution"], model=case["model"], weights=data["weights"],
        entry=data["entry"], right_truncation=_upper_bound(data["right_truncation"]),
    )
    parameters = np.r_[fit.baseline_parameters, fit.coefficients]
    np.testing.assert_allclose(parameters, case["parameters"], atol=5e-7, rtol=0)
    np.testing.assert_allclose(fit.covariance, case["covariance"], atol=4e-7, rtol=0)
    np.testing.assert_allclose(fit.center, [case["center"]], atol=1e-14, rtol=0)
    assert fit.log_likelihood == pytest.approx(case["log_likelihood"], abs=1e-10, rel=0)
    if case["public"] is not None:
        np.testing.assert_allclose(parameters, case["public"]["parameters"], atol=4e-6, rtol=0)
        assert fit.log_likelihood == pytest.approx(case["public"]["log_likelihood"], abs=2e-10, rel=0)
    p = case["prediction"]
    window = dict(entry=p["entry"], right_truncation=_upper_bound(p["right_truncation"]))
    profiles = np.asarray(p["x"])[:, None]
    conditional = fit.event_probability(p["time"], profiles, **window)
    np.testing.assert_allclose(conditional, p["event_probability"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(fit.survival(p["time"], profiles, **window), 1 - conditional, atol=2e-14, rtol=0)
    quantile = fit.quantile(p["p"], profiles, **window)
    np.testing.assert_allclose(quantile, p["quantile"], atol=9e-6, rtol=0)
    np.testing.assert_allclose(fit.event_probability(quantile, profiles, **window), p["p"], atol=2e-14, rtol=0)


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_conditional_interval_parametric_matches_r_snapshot(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for a live R oracle")
def test_conditional_interval_parametric_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    result = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    for case in json.loads(result.stdout)["cases"]:
        _check(case)


def test_delayed_exponential_closed_form_and_uninformative_rows():
    times = np.array([1., 2., 3., 4., 5.])
    entry = np.array([0., 1.6, .7, 3., 2.])
    exact = np.array([True, False, True, True, False])
    weights = np.array([.75, 1., 2.5, .9, 1.5])
    right = np.where(exact, times, np.inf)
    events = weights[exact].sum()
    scale = weights @ (times - entry) / events
    fit = fit_interval_parametric(times, right, distribution="exponential", entry=entry, weights=weights)
    extended = fit_interval_parametric(
        np.r_[times, 0., 1.], np.r_[right, 10., 1.], distribution="exponential",
        entry=np.r_[entry, 2., 3.], right_truncation=np.r_[np.full(times.size, np.inf), 6., 4.],
        weights=np.r_[weights, 100., 0.],
    )
    for result in (fit, extended):
        assert result.baseline_parameters[0] == pytest.approx(np.log(scale), abs=3e-8, rel=0)
        assert result.log_likelihood == pytest.approx(-events * (np.log(scale) + 1), rel=1e-14)
        assert result.covariance[0, 0] == pytest.approx(1 / events, abs=1e-8, rel=0)
    start = 1000 * scale  # Both endpoint CDFs round to one unconditionally.
    time = start + scale * np.array([0., .1, 1., 3., 7.])
    s = fit.survival(time, entry=start, right_truncation=start + 3 * scale)
    p = fit.event_probability(time, entry=start, right_truncation=start + 3 * scale)
    expected = -np.expm1(-np.array([0., .1, 1., 3., 3.])) / -np.expm1(-3.)
    np.testing.assert_allclose(p, expected, atol=3e-8, rtol=0)
    np.testing.assert_allclose(p + s, 1., atol=2e-13, rtol=0)
    np.testing.assert_allclose(fit.quantile(p, entry=start, right_truncation=start + 3 * scale),
                               np.minimum(time, start + 3 * scale), atol=2e-10, rtol=0)


def test_conditional_prediction_broadcasts_times_profiles_and_windows():
    fit = fit_interval_parametric([1., 1.5, 2., 3., 3.5, 4.], [1., 1.5, 2., 3., 3.5, 4.],
                                  [[0.], [1.], [0.], [1.], [0.], [1.]], distribution="exponential")
    p = np.array([0., .01, .5, .99, 1.])[:, None]
    profiles = np.array([[0.], [1.]])
    window = dict(entry=[1., 2.], right_truncation=[3., np.inf])
    time = fit.quantile(p, profiles, **window)
    np.testing.assert_array_equal(time[0], [1., 2.])
    np.testing.assert_array_equal(time[-1], [3., np.inf])
    np.testing.assert_allclose(fit.event_probability(time, profiles, **window), np.broadcast_to(p, time.shape),
                               atol=2e-14, rtol=0)
    np.testing.assert_allclose(fit.survival(time, profiles, **window), np.broadcast_to(1 - p, time.shape),
                               atol=2e-14, rtol=0)
    time = np.array([0., 1., 2., 3., np.inf])
    np.testing.assert_array_equal(fit.survival(time), fit.survival(time, entry=0, right_truncation=np.inf))
    np.testing.assert_allclose(fit.quantile(p), fit.quantile(p, entry=0, right_truncation=np.inf), atol=1e-14, rtol=0)


@pytest.mark.parametrize(("left", "right", "window", "match"), [
    ([1, 2, 3], [1, 2, 3], dict(entry=[0, 0]), "one value per observation"),
    ([1, 2, 3], [1, 2, 3], dict(entry=np.inf), "finite nonnegative"),
    ([1, 2, 3], [1, 2, 3], dict(right_truncation=np.nan), "nonnegative"),
    ([1, 2, 3], [1, 2, 3], dict(entry=4, right_truncation=4), "strictly greater"),
    ([1, 2, 3], [1, 2, 3], dict(entry=1), "exact events"),
    ([1, 2, 3], [1, 2, 3], dict(right_truncation=2), "exact events"),
    ([1, 2, 3], [2, 3, 4], dict(entry=2), "overlap"),
    ([0, 0, 0], [np.inf, np.inf, np.inf], dict(entry=1, right_truncation=4), "finite location"),
])
def test_reject_invalid_truncation_windows(left, right, window, match):
    with pytest.raises(ValueError, match=match):
        fit_interval_parametric(left, right, distribution="exponential", **window)
