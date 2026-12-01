import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_bootstrap import _continuous_deviation, bootstrap_interval_regression
from biomed_parity.interval_censoring import IntervalDistribution
from biomed_parity.interval_regression import fit_interval_regression


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_regression_stratified"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]
PROFILES = [[0, 0], [0.3, 1]]
TIMES = [0.75, 1.75, 2.65, 3.5, 5.8]
SEEDS = [81, 137, 711, 1097, 2113]


def _inputs(case):
    i = np.arange(1, 36 * case["groups"] + 1)
    strata = (i - 1) // 36 + 1
    x = (i * 7 % 17 - 8) / 6
    z = (i * 3 % 13 > 6).astype(float)
    age = np.exp(0.7 + 0.31 * strata - 0.31 * x + 0.22 * z + 0.41 * np.sin(i * 1.7) + 0.36 * np.cos(i * 0.93))
    left = np.floor(age * 2) / 2
    right = left + 0.5 + 0.5 * (i % 5 == 0)
    late = left >= 3.5 + 0.5 * strata
    left[late] = 3.5 + 0.5 * strata[late]
    right[late] = np.inf
    left[right <= 1 + 0.5 * strata] = 0
    exact = (i % 7 == 0) & (left > 0) & ~late
    left[exact] = right[exact] = age[exact]
    weights = 0.5 + ((i * 11) % 9) / 8 if case["weighted"] else np.ones(len(i))
    weights[case["weighted"] & (i % 29 == 0)] = 0
    return left, right, np.column_stack((x, z)), strata, weights, (i - 1) // 3


def _plan(size, eligible):
    indices = np.empty((len(SEEDS), size), dtype=int)
    for row, seed in enumerate(SEEDS):
        for column in range(size):
            seed = (seed * 25173 + 13849) % 65521
            indices[row, column] = eligible[seed % len(eligible)]
    return indices


def _check_fit(case, expected, fit):
    np.testing.assert_allclose(fit.coefficients, expected["coefficients"], atol=4e-6, rtol=0)
    assert fit.log_likelihood == pytest.approx(expected["log_likelihood"], abs=3e-7)
    assert tuple(fit.baselines) == tuple(range(1, case["groups"] + 1))
    for group in expected["strata"]:
        level = group["level"]
        baseline = fit.baselines[level]
        intervals = [[np.inf if endpoint is None else endpoint for endpoint in row] for row in group["intervals"]]
        np.testing.assert_allclose(baseline.intervals, intervals, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(baseline.closed, group["closed"])
        curves = [np.r_[1, 1 - fit.distribution(profile, stratum=level).mass.cumsum()] for profile in PROFILES]
        np.testing.assert_allclose(np.transpose(curves), group["survival"], atol=4e-6, rtol=0)
    if "public" in expected:
        public = expected["public"]
        public_intervals = [[np.inf if endpoint is None else endpoint for endpoint in row] for row in public["intervals"]]
        np.testing.assert_allclose(fit.coefficients, public["coefficients"], atol=4e-6, rtol=0)
        assert fit.log_likelihood == pytest.approx(public["log_likelihood"], abs=3e-7)
        # ic_sp represents open ends by displacing them by 1e-10.
        np.testing.assert_allclose(fit.baselines[1].intervals, public_intervals, atol=2e-10, rtol=0)
        np.testing.assert_allclose(np.transpose(curves), public["survival"], atol=4e-6, rtol=0)


def _check(case, expected):
    left, right, x, strata, weights, clusters = _inputs(case)
    options = dict(strata=strata, weights=weights, model=case["model"], bounds=case["bounds"])
    if "resampling" not in case:
        fit = fit_interval_regression(left, right, x, **options)
        _check_fit(case, expected, fit)
        plain = fit_interval_regression(left, right, x, model=case["model"], bounds=case["bounds"])
        np.testing.assert_allclose(fit.coefficients, plain.coefficients, atol=5e-8, rtol=0)
        return

    if case["resampling"] == "cluster":
        levels = np.unique(clusters)
        plan = _plan(len(levels), levels)
        options["clusters"] = clusters
    else:
        plan = _plan(int(np.ceil(weights.sum())), np.flatnonzero(weights))
    levels = np.unique(strata)
    bootstrap = bootstrap_interval_regression(
        left, right, x, bootstrap_indices=plan, prediction_times=TIMES,
        prediction_moderators=[PROFILES[1]] * len(levels), prediction_strata=levels, **options,
    )
    _check_fit(case, expected, bootstrap.fit)
    inference = bootstrap.survival
    assert inference.strata == tuple(levels)
    assert bootstrap.failed_replicates == inference.failed_replicates == ()
    coefficients = np.array([draw["coefficients"] for draw in expected["draws"]])
    predictions = np.array([draw["prediction"] for draw in expected["draws"]])
    np.testing.assert_allclose(bootstrap.replicates, coefficients, atol=4e-6, rtol=0)
    np.testing.assert_allclose(bootstrap.covariance, np.cov(coefficients.T), atol=4e-6, rtol=0)
    np.testing.assert_allclose(inference.estimate, expected["prediction"], atol=4e-6, rtol=0)
    np.testing.assert_allclose(inference.replicates, predictions, atol=4e-6, rtol=0)
    critical = np.quantile(np.max(np.abs(predictions - expected["prediction"]), axis=(1, 2, 3)), 0.95)
    assert inference.simultaneous_critical_value == pytest.approx(critical, abs=6e-6)

    time_range = tuple(np.inf if end is None else end for end in case["prediction_range"])
    continuous = bootstrap_interval_regression(
        left, right, x, bootstrap_indices=plan, prediction_range=time_range,
        prediction_transform=case["prediction_transform"], prediction_moderators=[PROFILES[1]] * len(levels),
        prediction_strata=levels, **options,
    ).survival
    expected_band = expected["continuous"]
    assert continuous.band.time_range == time_range
    assert continuous.simultaneous_critical_value == pytest.approx(expected_band["critical"], abs=6e-6)
    for value, key in zip(continuous.band.evaluate(expected_band["query"]), ("estimate", "lower", "upper")):
        np.testing.assert_allclose(value, expected_band[key], atol=6e-6, rtol=0)
    np.testing.assert_array_equal(continuous.band.evaluate(continuous.times)[1], continuous.simultaneous_lower)
    with pytest.raises(ValueError, match="within the fitted prediction_range"):
        continuous.band.evaluate([-1])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_stratified_interval_fit_matches_r_snapshot(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_stratified_interval_fit_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    results = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])


def test_stratified_fit_uses_within_group_contrasts_and_positive_weight_support():
    left, right, x, strata, _, _ = _inputs(CASES[0])
    levels = np.where(strata == 1, "east", "west")
    shift = np.where(strata == 1, 4.0, -7.0)[:, None] * np.array([1.0, 2.0])
    original = fit_interval_regression(left, right, x, strata=levels, model="po")
    shifted = fit_interval_regression(
        np.r_[left, 0.1], np.r_[right, 0.1], np.vstack((x + shift, [0, 0])),
        strata=np.append(levels, "zero"), weights=np.r_[np.ones(len(x)), 0], model="po",
    )
    assert tuple(shifted.baselines) == ("east", "west")
    np.testing.assert_allclose(original.coefficients, shifted.coefficients, atol=1e-7, rtol=0)
    for group in shifted.baselines:
        query = PROFILES[1] + shift[levels == group][0]
        np.testing.assert_allclose(
            original.distribution(PROFILES[1], stratum=group).mass,
            shifted.distribution(query, stratum=group).mass, atol=1e-7, rtol=0,
        )
    with pytest.raises(ValueError, match="within the fitted strata"):
        fit_interval_regression(left, right, np.column_stack((x, strata)), strata=levels)
    with pytest.raises(ValueError, match="unknown fitted stratum"):
        shifted.distribution(PROFILES[0], stratum="zero")


def test_stratum_with_one_support_interval_does_not_inform_slopes():
    left, right, x, _, _, _ = _inputs(CASES[2])
    single = fit_interval_regression(left, right, x)
    fitted = fit_interval_regression(
        np.r_[left, 2, 2], np.r_[right, 4, 3], np.vstack((x, [1, 3], [0, 0])),
        strata=np.r_[np.ones(len(x)), 2, 2],
    )
    # Weight normalization changes the optimizer's stopping point even when
    # the added stratum contributes zero log likelihood.
    np.testing.assert_allclose(fitted.coefficients, single.coefficients, atol=2e-7, rtol=0)
    assert fitted.log_likelihood == pytest.approx(single.log_likelihood, abs=1e-9)
    np.testing.assert_array_equal(fitted.baselines[2].intervals, [[2, 3]])
    np.testing.assert_array_equal(fitted.distribution([4, 1], stratum=2).mass, [1])


def test_stratified_bootstrap_preserves_coefficient_draw_when_stratum_is_absent():
    left, right, x, strata, _, _ = _inputs(CASES[0])
    rows = np.arange(len(x))
    plan = np.vstack((rows, np.tile(rows[strata == 1], 2)))
    result = bootstrap_interval_regression(
        left, right, x, strata=strata, bootstrap_indices=plan, prediction_times=TIMES, prediction_range=(0, 6),
        prediction_strata=2,
    )
    assert result.failed_replicates == ()
    assert result.survival.failed_replicates == (1,)
    assert result.survival.replicates.shape == (1, 1, len(TIMES), 2)
    assert np.isnan(result.survival.pointwise_lower).all()
    assert np.isnan(result.survival.band.evaluate([2.5])[1]).all()
    with pytest.raises(ValueError, match="prediction_strata is required"):
        bootstrap_interval_regression(left, right, x, strata=strata, prediction_times=TIMES)


def test_continuous_deviation_includes_exact_knots_and_unrepresentable_open_gaps():
    def distribution(left, right, closed):
        return IntervalDistribution(np.array([[left, right]]), np.array([closed]), np.ones(1))

    low = 1.0
    high = np.nextafter(low, np.inf)
    exact = distribution(high, high, (True, True))
    gap = distribution(low, high, (False, False))
    np.testing.assert_array_equal(exact.survival_bounds([low, high]), gap.survival_bounds([low, high]))
    assert _continuous_deviation((exact,), (gap,), (low, high), "identity") == 1

    open_start = distribution(1, 2, (False, True))
    closed_start = distribution(1, 2, (True, True))
    assert _continuous_deviation((open_start,), (closed_start,), (0, 2), "identity") == 1
    assert _continuous_deviation((open_start,), (closed_start,), (1.5, 2), "identity") == 0


def test_continuous_band_validates_domain():
    left, right, x, _, _, _ = _inputs(CASES[2])
    for window in ((-1, 6), (0, -np.inf), (0, np.nan), (2, 2), (np.inf, np.inf), (2**53, 2**53 + 1)):
        with pytest.raises(ValueError, match="prediction_range must give"):
            bootstrap_interval_regression(left, right, x, prediction_range=window)
    with pytest.raises(ValueError, match="prediction_times must be within prediction_range"):
        bootstrap_interval_regression(left, right, x, prediction_range=(1, 8), prediction_times=[0.5])
