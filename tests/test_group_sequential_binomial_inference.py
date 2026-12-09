import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import binom, binomtest

from biomed_parity.group_sequential_binomial_inference import (
    binomial_efficacy_confidence_interval,
    binomial_efficacy_confidence_intervals,
    binomial_repeated_pvalues,
    binomial_stagewise_confidence_interval,
    binomial_stagewise_median_estimate,
    binomial_terminal_pvalue,
)


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_binomial_inference"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text(encoding="utf-8"))
TERMINAL = json.loads((REFERENCE_DIR / "expected-terminal.json").read_text(encoding="utf-8"))


def _check_case(case, reference):
    if "total_events" in case:
        inputs = {key: value for key, value in case.items() if key != "id"}
        result = binomial_efficacy_confidence_interval(**inputs)
        for name in ("estimate", "lower", "upper"):
            np.testing.assert_allclose(getattr(result, name), float(reference[name]), rtol=2e-12, atol=1e-13)
        return

    options = {"planned_final_events": case["planned_final_events"]}
    if case["spending"] == "power":
        options["spending"] = lambda alpha, times: alpha * times**case["parameter"]
    else:
        options.update(spending=case["spending"], parameter=case["parameter"])
    odds = case["allocation_ratio"] * case["null_hazard_ratio"]
    observed = case["sizes"], case["events"]
    search = {"search_interval": case["search_interval"]} if "search_interval" in case else {}
    pvalues = binomial_repeated_pvalues(*observed, odds / (1 + odds), **search, **options)
    np.testing.assert_allclose(pvalues.repeated, reference["repeated"], rtol=1e-8, atol=0)
    np.testing.assert_allclose(pvalues.sequential, reference["sequential"], rtol=1e-8, atol=0)
    np.testing.assert_array_equal(pvalues.efficacy_boundaries, reference["boundaries"])

    if "estimate" in reference:
        limits = binomial_efficacy_confidence_intervals(
            *observed, allocation_ratio=case["allocation_ratio"],
            confidence_level=case.get("confidence_level", .95), **options,
        )
        values = {
            "estimate": limits.estimate,
            "repeated_lower": limits.repeated.lower,
            "repeated_upper": limits.repeated.upper,
            "sequential_lower": limits.sequential.lower,
            "sequential_upper": limits.sequential.upper,
        }
        for name, actual in values.items():
            np.testing.assert_allclose(actual, np.asarray(reference[name], dtype=float), rtol=1e-8, atol=2e-7)


@pytest.mark.parametrize("kind", ["sequential", "fixed"])
def test_reference_snapshot(kind):
    for case, reference in zip(CASES[kind], EXPECTED[kind], strict=True):
        assert case["id"] == reference["id"]
        _check_case(case, reference)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for live R")
def test_live_reference():
    env = os.environ.copy()
    newer = env.get("BIOMED_GSDESIGN_REFERENCE_LIB")
    if newer:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (newer, env.get("R_LIBS_USER"))))
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, check=True, env=env, text=True, timeout=90,
    )
    expected = json.loads(result.stdout)
    if newer:
        assert expected["has_direct_ci"], "reference library must contain gsDesign with exact CI exports"
    for kind in ("sequential", "fixed"):
        for case, reference in zip(CASES[kind], expected[kind], strict=True):
            assert case["id"] == reference["id"]
            _check_case(case, reference)


def test_fixed_look_pvalues_exact_tails_and_reflection():
    for direction, expected in (("lower", binom.cdf(3, 10, .4)), ("upper", binom.sf(2, 10, .4))):
        result = binomial_repeated_pvalues([10], [3], .4, direction=direction)
        assert result.sequential == pytest.approx(expected, rel=1e-8)
        assert result.efficacy_boundaries[0] == 3


def test_fixed_and_sequential_intervals_agree_at_a_single_complete_look():
    for events in (0, 4, 18):
        fixed = binomial_efficacy_confidence_interval(events, 18, allocation_ratio=3)
        sequential = binomial_efficacy_confidence_intervals([18], [events], allocation_ratio=3)
        np.testing.assert_allclose(sequential.estimate, fixed.estimate, rtol=0, atol=1e-14)
        np.testing.assert_allclose(sequential.sequential.lower, fixed.lower, rtol=0, atol=4e-7)
        np.testing.assert_allclose(sequential.sequential.upper, fixed.upper, rtol=0, atol=4e-7)


def test_explicit_spending_schedule_reproduces_planned_relative_timing():
    plan = [15, 35, 55]
    counts = [4, 10, 20]
    default = binomial_repeated_pvalues(plan, counts, .5, planned_final_events=85)
    explicit = binomial_repeated_pvalues(plan, counts, .5, spending_times=np.array(plan) / 85)
    np.testing.assert_array_equal(default.repeated, explicit.repeated)


def test_nonmonotone_discrete_thresholds_are_diagnosed():
    with pytest.warns(RuntimeWarning, match="not monotone in alpha at looks"):
        binomial_repeated_pvalues([4, 10], [1, 2], .2, parameter=9, check=True)


def test_cumulative_counts_must_allow_valid_binomial_increments():
    with pytest.raises(ValueError, match="cumulative event counts"):
        binomial_efficacy_confidence_intervals([6, 8], [2, 5])
    with pytest.raises(ValueError, match="cumulative event counts"):
        binomial_repeated_pvalues([6, 8], [2, 1], .5)


def _check_terminal(case):
    for ordering, expected in case["results"].items():
        result = binomial_terminal_pvalue(case["sizes"], case["lower"], case["upper"], stage=case["stage"],
                                           count=case["count"], probability=case["probability"],
                                           direction=case["direction"], ordering=ordering)
        assert result.ordering == ordering
        np.testing.assert_allclose(result.stop_by_stage, case["stop_by_stage"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(result.stop_by_stage.sum(), 1., atol=2e-14, rtol=0)
        np.testing.assert_allclose(result.observed_probability, case["observed_probability"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(result.tail_by_stage, expected["tail_by_stage"], atol=2e-14, rtol=0)
        np.testing.assert_allclose(result.p_value, expected["p_value"], atol=2e-14, rtol=0)
    interval = binomial_stagewise_confidence_interval(case["sizes"], case["lower"], case["upper"],
                                                       stage=case["stage"], count=case["count"])
    np.testing.assert_allclose([interval.lower, interval.upper], case["confidence"], atol=2e-13, rtol=0)
    median = binomial_stagewise_median_estimate(case["sizes"], case["lower"], case["upper"], stage=case["stage"],
                                               count=case["count"])
    np.testing.assert_allclose([median.lower, median.upper, median.median_unbiased], case["median"], atol=2e-13, rtol=0)


@pytest.mark.parametrize("case", TERMINAL["cases"], ids=lambda case: case["id"])
def test_terminal_binomial_ordering_matches_saved_r(case):
    _check_terminal(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_terminal_binomial_ordering_matches_live_enumeration():
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE_DIR / "terminal.R")], check=True, capture_output=True,
                         text=True)
    for case in json.loads(run.stdout)["cases"]:
        _check_terminal(case)


def test_terminal_binomial_ordering_rejects_nonterminal_and_unreachable_observations():
    with pytest.raises(ValueError, match="does not stop"):
        binomial_terminal_pvalue([4, 8], [0, 1], [4, 7], stage=1, count=2, probability=.4)
    with pytest.raises(ValueError, match="count cannot be reached"):
        binomial_terminal_pvalue([4, 8], [0, 1], [4, 7], stage=2, count=0, probability=.4)
    with pytest.raises(ValueError, match="stage cannot be reached"):
        binomial_terminal_pvalue([4, 8], [1, 1], [2, 7], stage=2, count=3, probability=.4)


@pytest.mark.parametrize(("alternative", "reference_tail"), [("lower", "greater"), ("upper", "less"), ("two-sided", "two-sided")])
def test_stagewise_interval_reduces_to_fixed_look_clopper_pearson(alternative, reference_tail):
    interval = binomial_stagewise_confidence_interval([19], [-1], [20], stage=1, count=6, alternative=alternative)
    expected = binomtest(6, 19, alternative=reference_tail).proportion_ci()
    np.testing.assert_allclose([interval.lower, interval.upper], [expected.low, expected.high], atol=2e-12, rtol=0)
