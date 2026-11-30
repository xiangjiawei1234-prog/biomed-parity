import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_binomial import binomial_efficacy_boundaries
from biomed_parity.group_sequential_binomial_spending import (
    binomial_spending_design, binomial_spending_from_survival, binomial_spending_sample_size,
)
from biomed_parity.group_sequential_survival import SurvivalTrial, group_sequential_survival_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_binomial_spending"
SNAPSHOT = json.loads((REFERENCE / "expected.json").read_text())
EXPECTED = SNAPSHOT["results"]


def _assert_reference(reference, result=None):
    if result is None:
        result = binomial_spending_design(**reference["input"])
    for name in ("efficacy_boundaries", "futility_boundaries", "harm_boundaries"):
        np.testing.assert_array_equal(getattr(result, name), reference[name], err_msg=name)
    for name in ("achieved_alpha", "achieved_lower_spending", "achieved_harm_spending"):
        actual, expected = getattr(result, name), reference[name]
        if expected is None:
            assert actual is None
        else:
            np.testing.assert_allclose(actual, expected, atol=8e-14, rtol=0, err_msg=name)
    for name, expected in reference["operating"].items():
        np.testing.assert_allclose(getattr(result.operating_characteristics, name), expected,
                                   atol=2e-12, rtol=0, err_msg=name)
    assert np.all(result.achieved_alpha <= result.cumulative_alpha + 2e-14)
    if result.test_type == 8:
        assert np.all(result.achieved_harm_spending <= result.cumulative_harm_spending + 1e-10)
    p = result.operating_characteristics
    np.testing.assert_allclose(p.futility + p.harm, p.upper, atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.cumsum(p.lower + p.upper, axis=0) + p.continuing, 1, atol=1e-13, rtol=0)


def _assert_size_search(expected):
    fractions = np.asarray(expected["fractions"])
    observed = []
    for events in expected["events"]:
        sizes = np.floor(fractions * events + .5).astype(int)
        observed.append(binomial_spending_design(sizes, .5, .3, beta=.15).power)
    np.testing.assert_allclose(observed, expected["power"], atol=5e-14, rtol=0)
    design = binomial_spending_sample_size(
        fractions, .5, .3, minimum_events=expected["events"][0], maximum_events=expected["events"][-1], beta=.15,
    )
    assert design.sample_sizes[-1] == expected["minimum"]
    assert design.power >= expected["target"]
    index = expected["events"].index(expected["minimum"])
    assert observed[index + 1] < expected["target"]


@pytest.mark.parametrize("case", EXPECTED)
def test_binomial_spending_matches_gsdesign(case):
    _assert_reference(EXPECTED[case])


@pytest.mark.parametrize("case", EXPECTED)
def test_conversion_of_survival_plans_matches_r_with_observed_events(case):
    ref = EXPECTED[case]
    options = dict(ref["input"])
    events = options.pop("sample_sizes")
    null, alternative = options.pop("null_probability"), options.pop("alternative_probability")
    ratio = null / (1 - null)
    hr = alternative / (1 - alternative) / ratio
    trial = SurvivalTrial(
        control_hazards=.09, allocation_ratio=ratio, hazard_ratio=hr, control_dropout=.015,
        accrual_rates=16, accrual_durations=12,
    )
    times = [1.] if len(events) == 1 else [.35, .68, 1.]
    source = group_sequential_survival_design(
        times, trial=trial, final_time=27, alpha=options["alpha"], beta=options["beta"],
        test_type=1 if options["test_type"] == 1 else 4, futility_parameter=-2,
    )
    _assert_reference(ref, binomial_spending_from_survival(source, observed_events=events, **options))


def test_conversion_inherits_survival_monitoring_and_planned_event_total():
    trial = SurvivalTrial(null_hazard_ratio=.87, hazard_ratio=.55, allocation_ratio=1.32)
    source = group_sequential_survival_design(
        [.3, .65, 1], trial=trial, alpha=.034, beta=.17, test_type=4,
        spending="hsd", parameter=-3, futility_spending="ldof", futility_parameter=.9,
    )
    converted = binomial_spending_from_survival(source)
    planned = np.floor(source.event_targets + .5).astype(int)
    odds = trial.allocation_ratio * np.array([trial.null_hazard_ratio, trial.hazard_ratio])
    options = dict(test_type=4, alpha=.034, beta=.17, efficacy_spending="hsd", efficacy_parameter=-3,
                   lower_spending="ldof", lower_parameter=.9)
    expected = binomial_spending_design(planned, *(odds / (1 + odds)), **options)
    np.testing.assert_array_equal(converted.sample_sizes, planned)
    np.testing.assert_array_equal(converted.efficacy_boundaries, expected.efficacy_boundaries)
    np.testing.assert_array_equal(converted.futility_boundaries, expected.futility_boundaries)
    observed = planned[:2] - 2
    updated = binomial_spending_from_survival(source, observed_events=observed)
    actual = binomial_spending_design(observed, *(odds / (1 + odds)), planned_events=planned[-1], **options)
    np.testing.assert_allclose(updated.cumulative_alpha, actual.cumulative_alpha, atol=1e-15, rtol=0)
    assert updated.cumulative_alpha[-1] < .034
    with pytest.raises(ValueError, match="sequential plan requires at least two"):
        binomial_spending_from_survival(source, observed_events=[int(observed[0])])
    binding = group_sequential_survival_design(test_type=3)
    with pytest.raises(ValueError, match="requires nonbinding"):
        binomial_spending_from_survival(binding)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_binomial_spending_matches_live_gsdesign():
    env = os.environ.copy()
    lib = env.get("BIOMED_GSDESIGN_REFERENCE_LIB")
    if lib:
        env["R_LIBS_USER"] = os.pathsep.join(value for value in (lib, env.get("R_LIBS_USER")) if value)
    output = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=120, check=True)
    result = json.loads(output.stdout)
    for reference in result["results"].values():
        _assert_reference(reference)
    _assert_size_search(result["sample_size"])


def test_integer_size_search_matches_exhaustive_r_sweep_despite_power_drops():
    _assert_size_search(SNAPSHOT["sample_size"])


def test_integer_size_search_checks_impossible_targets_and_limits():
    with pytest.raises(ValueError, match="randomized fixed-sample"):
        binomial_spending_sample_size([.3, .65, 1.], .5, .3, maximum_events=12)
    with pytest.raises(ValueError, match="no integer design"):
        binomial_spending_sample_size([.3, .64, 1.], .5, .3, maximum_events=58, target_power=.85, beta=.15)
    with pytest.raises(ValueError, match="alternative probability below"):
        binomial_spending_sample_size([.3, .65, 1.], .5, .55, maximum_events=12)


def test_automatic_lower_stopping_does_not_change_nonbinding_efficacy_cutoffs():
    sizes = [18, 39, 65]
    single = binomial_efficacy_boundaries(sizes, .57, direction="lower", spending="ldof")
    for code in (1, 4, 6, 8):
        both = binomial_spending_design(sizes, .57, .37, test_type=code, astar=.13)
        np.testing.assert_array_equal(both.efficacy_boundaries, single.lower_boundaries)
        np.testing.assert_allclose(both.achieved_alpha, single.cumulative_error, atol=1e-15, rtol=0)


def test_small_counts_and_disabled_looks_recover_exact_boundary_masses():
    # At final look reject only X=0 and harm only X=4. The skipped first
    # look keeps both point masses in the running binomial distribution.
    linear = lambda budget, timing, _: budget * timing
    result = binomial_spending_design(
        [2, 4], .5, .25, test_type=8, alpha=.07, astar=.07,
        efficacy_spending=linear, harm_spending=linear, test_efficacy=[False, True],
        test_futility=False, test_harm=[False, True],
    )
    np.testing.assert_array_equal(result.efficacy_boundaries, [-1, 0])
    np.testing.assert_array_equal(result.harm_boundaries, [3, 4])
    np.testing.assert_array_equal(result.futility_boundaries, [3, 5])
    np.testing.assert_allclose(result.achieved_alpha, [0, 1 / 16], atol=2e-16, rtol=0)
    np.testing.assert_allclose(result.achieved_harm_spending, [0, 1 / 16], atol=2e-16, rtol=0)
    assert result.power == pytest.approx(.75**4, abs=2e-16, rel=0)


def test_incomplete_event_followup_and_explicit_final_spending():
    options = dict(test_type=1, efficacy_spending="hsd", efficacy_parameter=0, planned_events=100)
    partial = binomial_spending_design([18, 38, 72], .55, .34, **options)
    full = binomial_spending_design([18, 38, 72], .55, .34, **options, max_spend=True)
    np.testing.assert_allclose(partial.cumulative_alpha, .025 * np.array([.18, .38, .72]))
    np.testing.assert_array_equal(full.efficacy_boundaries[:2], partial.efficacy_boundaries[:2])
    assert full.cumulative_alpha[-1] == .025
    assert full.efficacy_boundaries[-1] >= partial.efficacy_boundaries[-1]


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"test_type": 3}, "must be 1, 4, 6, or 8"),
        ({"test_type": 6, "astar": .99}, "must not exceed 1 - alpha"),
        ({"test_type": 8, "test_harm": [1, 0, 1]}, "Boolean"),
        ({"planned_events": 27}, "reach 1 only at the last analysis"),
        ({"lower_timing": [.2, .2, 1.]}, "strictly increase"),
    ],
)
def test_spending_design_rejects_invalid_arguments(options, error):
    with pytest.raises(ValueError, match=error):
        binomial_spending_design([15, 30, 60], .5, .25, **options)
