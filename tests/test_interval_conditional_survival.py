import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_censoring import IntervalDistribution, turnbull


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "interval_conditional_survival"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _check(case, expected):
    intervals = np.array(case["intervals"], dtype=float)
    intervals[np.isnan(intervals)] = np.inf
    distribution = IntervalDistribution(intervals, np.array(case["closed"]), np.array(case["mass"]))
    times = [np.inf if value is None else value for value in case["times"]]
    result = distribution.survival_bounds(times, entry=case["entry"])
    np.testing.assert_allclose(result, np.array(expected, dtype=float), atol=2e-15, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_conditional_interval_survival_matches_r_snapshot(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_conditional_interval_survival_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    results = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])


def test_conditional_bounds_broadcast_and_keep_tiny_required_mass():
    distribution = IntervalDistribution(
        np.array([[0, 1], [1, 2], [3, 4]], dtype=float),
        np.array([[False, True]] * 3),
        np.array([1, 3e-25, 1e-25]),
    )
    actual = distribution.survival_bounds([[0.0], [2.5], [4.5]], entry=[1, 4.5])
    np.testing.assert_allclose(actual[:, 0], [[1, 1], [0.25, 0.25], [0, 0]], atol=2e-16, rtol=0)
    assert np.isnan(actual[:, 1]).all()
    np.testing.assert_allclose(distribution.survival_bounds(2.5, entry=1), [0.25, 0.25])
    with pytest.raises(ValueError, match="finite nonnegative"):
        distribution.survival_bounds(1, entry=np.inf)


def test_turnbull_bounds_when_entry_and_query_cross_the_same_interval():
    fit = turnbull([0, 3, 6], [1, 5, 8])
    np.testing.assert_allclose(fit.survival_bounds(4, entry=3.5), [0.5, 1])
    np.testing.assert_allclose(fit.survival_bounds(5, entry=3.5), [0.5, 1])
    np.testing.assert_allclose(fit.survival_bounds(5, entry=2), [0.5, 0.5])
