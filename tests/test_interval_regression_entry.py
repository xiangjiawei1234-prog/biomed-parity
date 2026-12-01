import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_bootstrap import _continuous_deviation, bootstrap_interval_regression
from biomed_parity.interval_censoring import IntervalDistribution
from biomed_parity.interval_regression import fit_interval_regression


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_regression_entry"
CASES = json.loads((FIXTURES / "cases.json").read_text())
REFERENCE = json.loads((FIXTURES / "expected.json").read_text())
EXPECTED = REFERENCE["results"]
TIMES = [0.37, 0.9, 1.75, 2.45, 3.67, 4.6]


def _data(case):
    i = np.arange(1, 81 if case["stratified"] else 65)
    group = (i - 1) // 40 + 1 if case["stratified"] else np.ones(len(i), dtype=int)
    x = (i * 11 % 19 - 9) / 7
    z = i * 5 % 11 > 5
    time = np.exp(0.45 + 0.3 * group - 0.32 * x + 0.21 * z + 0.42 * np.sin(i * 1.7) + 0.39 * np.cos(i * 0.93))
    entry = np.minimum((i * 3 % 11) / 10, time * 0.6)
    entry[i % 5 == 0] = 0
    left = np.floor(2 * time) / 2
    right = left + 0.5 + 0.5 * (i % 9 == 0)
    late = left >= 4
    left[late], right[late] = 4.0, np.inf
    left[right <= 1.5] = 0
    exact = (i % 7 == 0) & ~late
    left[exact] = right[exact] = time[exact]
    weight = np.where(i % 29 == 0, 0, 0.5 + (i * 7 % 9) / 8) if case["weighted"] else np.ones(len(i))
    return left, right, np.column_stack((x, z)), group, entry, weight


def _check(case, expected):
    left, right, design, groups, entry, weight = _data(case)
    options = dict(model=case["model"], bounds=case["bounds"], weights=weight, entry=entry,
                   strata=groups if case["stratified"] else None)
    fitted = fit_interval_regression(left, right, design, **options)
    np.testing.assert_allclose(fitted.coefficients, expected["coefficients"], atol=4e-6, rtol=0)
    assert fitted.log_likelihood == pytest.approx(expected["log_likelihood"], abs=2e-9)
    for group, values in expected["strata"].items():
        distribution = (fitted.distribution([0.2, 1], stratum=int(group))
                        if case["stratified"] else fitted.distribution([0.2, 1]))
        intervals = np.asarray(values["intervals"], dtype=float)
        intervals[np.isnan(intervals)] = np.inf
        retained = len(distribution.intervals)
        # The R reference approaches an infinite increment numerically. PH
        # can make that cell terminal if there are no entrants beyond it.
        assert sum(values["mass"][retained:]) < 1e-12
        np.testing.assert_allclose(distribution.intervals, intervals[:retained], atol=3e-13, rtol=0)
        np.testing.assert_array_equal(distribution.closed, values["closed"][:retained])
        np.testing.assert_allclose(distribution.survival_bounds(TIMES), values["prediction"], atol=2e-6, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_entry_interval_regression_matches_r_snapshot(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_entry_interval_regression_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, timeout=75,
    )
    reference = json.loads(run.stdout)
    expected = reference["results"]
    for case in CASES:
        _check(case, expected[case["id"]])
    _check_bootstrap(expected["ph"]["bootstrap"])
    _check_kaplan_meier(reference["kaplan_meier"])


@pytest.mark.parametrize("model", ["ph", "po"])
def test_entry_at_time_origin_preserves_interval_likelihood(model):
    left, right, x, _, _, _ = _data(CASES[0])
    direct = fit_interval_regression(left, right, x, model=model)
    conditional = fit_interval_regression(left, right, x, model=model, entry=0)
    assert conditional.log_likelihood == pytest.approx(direct.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(conditional.coefficients, direct.coefficients, atol=1e-6, rtol=0)


def test_entry_interval_validation_and_disconnected_ph_risk_sets():
    with pytest.raises(ValueError, match="strictly after entry"):
        fit_interval_regression([0, 2, 3], [1, 2, np.inf], [1, 0, 1], entry=[0, 2, 1])
    with pytest.raises(ValueError, match="entire inclusion window"):
        fit_interval_regression([0, 1], [np.inf, np.inf], [1, 0], entry=[0, 1])
    with pytest.raises(ValueError, match="finite event interval"):
        fit_interval_regression([1, 2], [np.inf, np.inf], [1, 0], entry=[0, 1])
    with pytest.raises(ValueError, match="disconnected entry risk sets"):
        fit_interval_regression([2, 5, 7], [4, 6, 8], [0, 1, 0], entry=[1, 3, 3])


def _check_kaplan_meier(expected):
    data = expected["data"]
    left = np.array([r["exit"] for r in data])
    right = np.where([r["event"] for r in data], left, np.inf)
    entry = np.array([r["entry"] for r in data])
    # Match each record with an otherwise identical record in the other
    # covariate group, so the fitted PH slope is zero.
    fit = fit_interval_regression(np.tile(left, 2), np.tile(right, 2),
                                  np.repeat([0, 1], len(left)), entry=np.tile(entry, 2))
    np.testing.assert_allclose(fit.coefficients, [0], atol=1e-8)
    survival = np.repeat(np.array(expected["survival"])[:, None], 2, axis=1)
    np.testing.assert_allclose(fit.baseline.survival_bounds(expected["times"]), survival, atol=5e-8)


def test_exact_and_right_censored_delayed_entry_matches_kaplan_meier():
    _check_kaplan_meier(REFERENCE["kaplan_meier"])


def test_bootstrap_carries_entry_times_into_each_refit():
    _check_bootstrap(EXPECTED["ph"]["bootstrap"])


def _check_bootstrap(expected):
    left, right, x, _, entry, _ = _data(CASES[0])
    n = len(left)
    plan = np.stack((np.arange(n), np.r_[np.arange(n - 2), [4, 6]], np.r_[np.arange(2, n), [8, 13]]))
    boot = bootstrap_interval_regression(
        left, right, x, entry=entry, bootstrap_indices=plan, prediction_times=TIMES,
        prediction_range=(TIMES[0], TIMES[-1]), prediction_entry=expected["entry"], prediction_moderators=[0.2, 1],
    )
    assert boot.failed_replicates == boot.survival.failed_replicates == ()
    np.testing.assert_allclose(boot.survival.entry, [expected["entry"]])
    np.testing.assert_allclose(boot.replicates, [fit["coefficients"] for fit in expected["draws"]], atol=2e-6, rtol=0)
    np.testing.assert_allclose(boot.survival.estimate[0], expected["estimate"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        boot.survival.replicates[:, 0], [fit["prediction"] for fit in expected["draws"]], atol=2e-6, rtol=0,
    )
    assert boot.survival.band.critical_value == pytest.approx(expected["critical"], abs=2e-6)
    np.testing.assert_array_equal(boot.survival.band.evaluate(TIMES)[0], boot.survival.estimate)


def test_conditional_time_range_checks_the_right_limit_at_entry():
    gap = IntervalDistribution(np.array([[1.0, 2.0]]), np.array([[False, True]]), np.ones(1))
    exact = IntervalDistribution(np.array([[2.0, 2.0]]), np.array([[True, True]]), np.ones(1))
    same_after = np.nextafter(1.0, np.inf)
    np.testing.assert_array_equal(gap.survival_bounds(1.0, entry=1.0), exact.survival_bounds(1.0, entry=1.0))
    assert _continuous_deviation((gap,), (exact,), (1.0, same_after), "identity", [1.0]) == 1.0


def test_conditional_bootstrap_supports_separate_profile_entries():
    left, right, x, _, entry, _ = _data(CASES[0])
    profiles = [[0, 0], [0.2, 1]]
    entries = [0.68, 1.8]
    boot = bootstrap_interval_regression(
        left, right, x, entry=entry, bootstrap_indices=[np.arange(len(left))],
        prediction_times=TIMES, prediction_moderators=profiles, prediction_entry=entries,
    )
    np.testing.assert_array_equal(boot.survival.entry, entries)
    expected = [boot.fit.distribution(row).survival_bounds(TIMES, entry=e) for row, e in zip(profiles, entries)]
    np.testing.assert_array_equal(boot.survival.estimate, expected)
    with pytest.raises(ValueError, match="prediction_entry must supply"):
        bootstrap_interval_regression(
            left, right, x, prediction_times=TIMES, prediction_moderators=profiles, prediction_entry=[0.68],
        )
