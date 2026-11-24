import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import norm

from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight
from biomed_parity.maxcombo_test import maxcombo_test
from biomed_parity.survival import survdiff


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "maxcombo_test"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = {item["id"]: item for item in json.loads((FIXTURES / "expected.json").read_text())["cases"]}


def _custom(survival):
    return .35 + (1 - survival)**2


def _duplicate(survival):
    return 2 * _custom(survival)


def _inputs(case, **overrides):
    rules = {"custom": _custom, "duplicate_custom": _duplicate}
    weights = [rules[w] if isinstance(w, str) else FlemingHarringtonWeight(*w) for w in case["weights"]]
    keyword_arguments = {
        key: case[key] for key in ("alternative", "alpha", "strata", "strata_order", "entry", "group_order")
        if key in case
    }
    keyword_arguments.update(overrides)
    return maxcombo_test(case["time"], case["event"], case["group"], weights=weights, **keyword_arguments)


def _check_independent(test, expected):
    assert test.active.all()
    for name in ("observed", "expected", "score", "covariance", "correlation", "z", "component_pvalues"):
        np.testing.assert_allclose(getattr(test, name), expected[name], rtol=0, atol=2e-13)
    assert test.statistic == pytest.approx(expected["statistic"], abs=2e-13)
    assert test.pvalue == pytest.approx(expected["pvalue"], abs=7e-6)
    assert test.critical_value == pytest.approx(expected["critical_value"], abs=2e-5)


def _check_case(case, expected):
    result = _inputs(case)
    _check_independent(result, expected["independent"])
    if "group_order" in case:
        assert result.groups == tuple(case["group_order"])
    if "strata_order" in case:
        assert result.strata == tuple(case["strata_order"])

    exact_times = result
    if case.get("near_ties"):
        exact_times = _inputs(case, timefix=False)
        _check_independent(exact_times, expected["unrounded"])
        assert abs(exact_times.statistic - result.statistic) > 1e-3

    if "maxcombo" in expected:
        package = expected["maxcombo"]
        if case.get("near_ties"):
            # maxcombo queries survfit's merged time vector against the
            # unmerged raw failures, omitting one near-tied event.
            assert abs(result.statistic - package["statistic"]) > .1
            assert abs(result.pvalue - package["pvalue"]) > .01
        else:
            direction = -result.z if case["alternative"] == "less" else result.z
            np.testing.assert_allclose(direction, package["z"], rtol=0, atol=3e-13)
            assert result.statistic == pytest.approx(package["statistic"], abs=2e-13)
            assert result.pvalue == pytest.approx(package["pvalue"], abs=7e-5)
            # The package's stochastic bisection reports limited cutoff accuracy.
            assert result.critical_value == pytest.approx(package["critical_value"], abs=.006)
    if "simtrial" in expected:
        package = expected["simtrial"]
        np.testing.assert_allclose(exact_times.z, package["z"], rtol=0, atol=3e-13)
        np.testing.assert_allclose(exact_times.covariance, package["covariance"], rtol=0, atol=3e-13)
        assert exact_times.pvalue == pytest.approx(package["pvalue"], abs=2e-5)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_observed_maxcombo_r_snapshot(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_r_maxcombo_references():
    env = os.environ.copy()
    reference = env.get("BIOMED_MAXCOMBO_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    read = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        env=env, check=True, capture_output=True, text=True, timeout=90,
    )
    actual = json.loads(read.stdout)
    if reference:
        assert actual["maxcombo"] is not None and actual["simtrial"] is not None
    for case, output in zip(CASES, actual["cases"], strict=True):
        _check_case(case, output)


def test_logrank_matches_stratified_survdiff_and_group_reversal():
    case = CASES[2]
    data = (case["time"], case["event"], case["group"])
    logrank = survdiff(*data, strata=case["strata"])
    weight = [FlemingHarringtonWeight()]
    result = maxcombo_test(*data, strata=case["strata"], weights=weight)
    reversed_group = maxcombo_test(
        *data, group_order=[1, 0], strata=case["strata"], weights=weight, alternative="less",
    )
    assert result.z[0]**2 == pytest.approx(logrank.statistic, abs=2e-15)
    assert result.covariance[0, 0] == pytest.approx(logrank.variance[1, 1], abs=2e-15)
    np.testing.assert_allclose(result.observed[0], logrank.observed[1].sum())
    np.testing.assert_allclose(result.expected[0], logrank.expected[1].sum())
    np.testing.assert_allclose(result.z, -reversed_group.z, rtol=0, atol=2e-15)
    assert result.pvalue == pytest.approx(reversed_group.pvalue, abs=2e-15)


def test_zero_information_weights_are_excluded_without_dropping_output_columns():
    result = maxcombo_test([0, 1, 1, 3], [1, 0, 0, 0], [0, 0, 1, 1], alpha=.025)
    np.testing.assert_array_equal(result.active, [True, False, True, False])
    assert np.isnan(result.z[1::2]).all()
    assert np.isnan(result.correlation[1::2]).all()
    assert result.pvalue == pytest.approx(norm.sf(result.z[0]), abs=1e-15)
    assert result.critical_value == pytest.approx(norm.isf(.025), abs=1e-15)


def test_antipodal_weights_have_one_two_sided_direction():
    rows = CASES[0]
    result = maxcombo_test(
        rows["time"], rows["event"], rows["group"], weights=[_custom, lambda s: -_custom(s)],
        alternative="two-sided", alpha=.05,
    )
    assert result.correlation[0, 1] == pytest.approx(-1., abs=2e-15)
    assert result.pvalue == pytest.approx(2 * norm.sf(abs(result.z[0])), abs=2e-15)
    assert result.critical_value == pytest.approx(norm.isf(.025), abs=2e-15)


def test_joint_tail_retains_small_positive_probability():
    n = 160
    time = np.r_[np.arange(1, n + 1), np.full(n, n + 10)]
    result = maxcombo_test(
        time, np.r_[np.ones(n), np.zeros(n)], np.repeat([0, 1], n),
        weights=[FlemingHarringtonWeight(), FlemingHarringtonWeight(0, 1)],
    )
    assert 0 < result.pvalue < 1e-20
    assert result.pvalue >= norm.sf(result.statistic)
    assert result.pvalue <= len(result.weights) * norm.sf(result.statistic) * (1 + 1e-6)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"entry": [0, 1, 0, 0]}, "satisfy 0 <= entry"),
        ({"entry": [0, 1 - 1e-9, 0, 0]}, "timefix makes"),
        ({"weights": []}, "weights must contain"),
        ({"weights": [lambda s: np.inf]}, "finite real value"),
        ({"weights": [lambda s: 0]}, "positive score variance"),
        ({"weights": [lambda s: 1e200]}, "moments must be finite"),
    ],
)
def test_maxcombo_rejects_invalid_risk_sets_and_weights(options, message):
    with pytest.raises(ValueError, match=message):
        maxcombo_test([1, 1, 2, 4], [1, 1, 1, 0], [0, 1, 0, 1], **options)
