import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.population_mortality import PopulationMortality


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "population_mortality"
CASES = json.loads((FIXTURES / "cases.json").read_text())["cases"]
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _build_table(case):
    return PopulationMortality.from_table(
        case["age_breakpoints"], case["calendar_breakpoints"], case["hazards"],
        case["age"], case["calendar"], strata=case.get("strata", 0),
    )


def _check_r(case, reference):
    table = _build_table(case)
    value = table.evaluate(case["times"])
    for name in ("cumulative_hazard", "hazard", "survival"):
        np.testing.assert_allclose(getattr(value, name), reference[name], rtol=2e-13, atol=1e-14)
    np.testing.assert_allclose(value.survival.mean(axis=-1), reference["ederer"], atol=2e-14, rtol=0)
    ederer = table.cohort(case["times"])
    np.testing.assert_allclose(ederer.survival[:, 0], reference["ederer"], atol=2e-14, rtol=0)
    for expected in reference["estimates"]:
        group = reference["group"] if expected["grouped"] else None
        cohort = table.cohort(case["times"], followup=reference["followup"], group=group, method=expected["method"])
        assert cohort.groups == (("east", "west") if group else (0,))
        np.testing.assert_array_equal(cohort.at_risk, expected["at_risk"])
        np.testing.assert_allclose(cohort.survival, expected["survival"], atol=2e-14, rtol=0)
    weights = np.asarray(case["weights"])
    keep = weights > 0
    subset = table.subset(keep).evaluate(case["times"])
    weighted = np.average(subset.survival, axis=-1, weights=weights[keep])
    np.testing.assert_allclose(weighted, reference["weighted"], atol=2e-14, rtol=0)
    left = [-np.inf if x is None else x for x in case["left"]]
    right = [np.inf if x is None else x for x in case["right"]]
    background = table.background_hazard(left, right, entry=case["entry"])
    expected = np.asarray(reference["background_hazard"], dtype=float)
    np.testing.assert_allclose(background, expected, rtol=2e-13, atol=1e-14)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_population_mortality_matches_r_snapshot(case):
    _check_r(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_population_mortality_matches_live_r_survexp():
    completed = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, timeout=30,
    )
    output = json.loads(completed.stdout)["results"]
    for case in CASES:
        _check_r(case, output[case["id"]])


def test_ragged_paths_with_scalar_and_array_times():
    table = PopulationMortality([[1, 3], [], [2]], [[0.1, 0.2, 0], [0], [0.05, 0.1]])
    assert len(table) == 3
    np.testing.assert_array_equal(table.breakpoints, [1, 2, 3])
    scalar = table.evaluate(1)
    np.testing.assert_array_equal(scalar.hazard, [0.2, 0.0, 0.05])
    np.testing.assert_array_equal(scalar.cumulative_hazard, [0.1, 0, 0.05])
    array = table.evaluate([[3, 0], [1, np.inf]])
    assert array.survival.shape == (2, 2, 3)
    np.testing.assert_array_equal(array.survival[0, 1], [1., 1., 1.])
    np.testing.assert_allclose(array.cumulative_hazard[1, 1], [0.5, 0, np.inf])
    np.testing.assert_allclose(array.survival[1, 1], [np.exp(-0.5), 1, 0])
    duplicate = table.subset([2, 1, 2])
    np.testing.assert_array_equal(duplicate.breakpoints, [2])
    np.testing.assert_array_equal(duplicate.evaluate(2).hazard, [0.1, 0, 0.1])


def test_table_broadcasts_profile_and_drops_identical_step_rates():
    table = PopulationMortality.from_table(
        [20, 30, 50], [2000, 2020, 2040],
        [[0.01, 0.01, 0.04], [0.01, 0.01, 0.04], [0.02, 0.02, 0.08]],
        [25, 45], 2015,
    )
    np.testing.assert_array_equal(table.breakpoints, [5, 25])
    np.testing.assert_array_equal(table.evaluate(5).hazard, [0.01, 0.02])
    np.testing.assert_allclose(table.evaluate(7).cumulative_hazard, [0.07, 0.09])
    np.testing.assert_allclose(table.evaluate(25).cumulative_hazard, [0.25, 0.45])


def test_conditional_background_does_not_subtract_large_cumulative_hazards():
    table = PopulationMortality([2.], [[1e40, 0.2], [0., 0.1], [0.03, 0.03]])
    result = table.background_hazard([2, 2, 0], [2.5, 2.5, np.inf], entry=[0, 2.2, 0])
    np.testing.assert_allclose(result, [-np.expm1(-0.1), -np.expm1(-0.03), np.nan], atol=1e-15)


@pytest.mark.parametrize(
    ("cuts", "rates"),
    [([1], [0.4]), ([0], [0.2, 0.4]), ([2, 1], [1, 2, 3]), ([], [-1]), ([], [np.inf])],
)
def test_invalid_mortality_paths_are_rejected(cuts, rates):
    with pytest.raises(ValueError, match="breakpoints|hazard"):
        PopulationMortality(cuts, rates)


@pytest.mark.parametrize(
    "option",
    [dict(age_breakpoints=[25, 20]), dict(hazards=[[0.2, -0.3]]), dict(age=[15., np.nan]),
     dict(strata=1), dict(calendar_time=[20, 21, 22])],
)
def test_invalid_mortality_tables_are_rejected(option):
    inputs = dict(age_breakpoints=[20], calendar_breakpoints=[2010, 2030], hazards=[[0.02, 0.03]],
                  age=[50, 66], calendar_time=2020)
    with pytest.raises(ValueError):
        PopulationMortality.from_table(**(inputs | option))


def test_invalid_evaluation_is_rejected():
    table = PopulationMortality([], [0.2])
    with pytest.raises(ValueError, match="nonnegative"):
        table.evaluate([0, -1])
    with pytest.raises(ValueError, match="at least one"):
        table.subset([False])
    with pytest.raises(ValueError, match="chronological"):
        table.background_hazard([1.2], [1.3], entry=1.3)


@pytest.mark.parametrize("method", ["conditional", "hakulinen"])
def test_exits_ties_and_extra_times(method):
    table = PopulationMortality([], [[.1], [.3], [.5], [.9]])
    limits = [0, 2, 2, 4]
    result = table.cohort(followup=limits, method=method)
    first = np.exp(-np.array([.3, .5, .9]) * 2).mean()
    if method == "conditional":
        first = np.exp(-np.mean([.3, .5, .9]) * 2)
    np.testing.assert_array_equal(result.times, [0, 2, 4])
    np.testing.assert_array_equal(result.at_risk[:, 0], [3, 3, 1])
    np.testing.assert_allclose(result.survival[:, 0], [1., first, first * np.exp(-1.8)])
    extra = table.cohort([0, 1, 2, 2, 3, 4, 5], followup=limits, method=method)
    np.testing.assert_allclose(extra.survival[[0, 2, 5]], result.survival)
    np.testing.assert_array_equal(extra.survival[2], extra.survival[3])
    assert extra.at_risk[-1, 0] == 0
    assert extra.survival[-1, 0] == (0 if method == "hakulinen" else extra.survival[-2, 0])


def test_conditional_integral_matches_direct_interval_means():
    rng = np.random.default_rng(143)
    knots = np.arange(.5, 7., .5)
    table = PopulationMortality(knots, rng.uniform(0, .5, (91, len(knots) + 1)))
    stop = rng.uniform(0., 9., 91)
    result = table.cohort(followup=stop, method="conditional")
    integrated = table.evaluate(np.r_[0., result.times]).cumulative_hazard
    increments = np.diff(integrated, axis=0)
    means = [a[stop >= t].mean() for a, t in zip(increments, result.times, strict=True)]
    np.testing.assert_allclose(result.survival[:, 0], np.exp(-np.cumsum(means)), atol=1e-14, rtol=0)


@pytest.mark.parametrize("options", [
    {}, dict(times=[2, 1]), dict(times=[1], method="conditional"), dict(followup=[1, 2], method="ederer"),
    dict(followup=[1]), dict(followup=[0, np.nan]), dict(followup=[-1, 1]),
    dict(times=[1], group=["a"]), dict(times=[1], method="unknown"),
])
def test_invalid_cohort_inputs(options):
    with pytest.raises(ValueError):
        PopulationMortality([], [[.1], [.3]]).cohort(**options)


def _check_us_years(data):
    for case in data["cases"]:
        table = PopulationMortality.from_table(
            data["age_axis"], data["calendar_axis"], data["hazards"], data["age"], data["year"],
            us_year_intervals=case["intervals"], strata=data.get("strata", 0),
        )
        result = table.evaluate(data["times"])
        np.testing.assert_allclose(result.cumulative_hazard, case["cumulative"], atol=2e-14, rtol=0)


def test_us_birth_year_and_interpolation():
    _check_us_years(json.loads((FIXTURES / "us-calendar.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
@pytest.mark.parametrize("script", ["us-calendar.R", "us-public.R"])
def test_us_birth_year_and_interpolation_live_r(script):
    result = subprocess.run(["Rscript", "--vanilla", str(FIXTURES / script)],
                            check=True, text=True, capture_output=True, timeout=30)
    _check_us_years(json.loads(result.stdout))


@pytest.mark.parametrize("intervals", [0, True, 2.3, 4])
def test_invalid_us_year_intervals(intervals):
    with pytest.raises(ValueError, match="us_year_intervals"):
        PopulationMortality.from_table([0], [0, 365, 730], [[.01, .02, .03]], 2, 100,
                                       us_year_intervals=intervals)
