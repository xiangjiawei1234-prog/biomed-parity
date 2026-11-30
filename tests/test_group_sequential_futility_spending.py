from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import ndtr

from biomed_parity.group_sequential_spending import FutilitySpending
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    FlemingHarringtonWeight, weighted_logrank_information, weighted_logrank_power,
)
from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_futility_spending"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
TRIAL = json.loads((REFERENCE.with_name("group_sequential_weighted_logrank_design") / "cases.json").read_text())[0]


def _trial():
    fields = ("control_dropout", "control_hazards", "hazard_durations", "accrual_rates", "accrual_durations",
              "allocation_ratio")
    trial = SurvivalTrial(**{name: TRIAL[name] for name in fields})
    options = dict(analysis_times=TRIAL["analysis_times"], hazard_ratios=TRIAL["hazard_ratios"],
                   weight=FlemingHarringtonWeight(0, 1))
    return trial, options


def _options(case):
    fields = ("alpha", "spending", "parameter", "binding", "efficacy_timing", "test_futility", "test_efficacy",
              "upper_boundaries")
    options = {name: case[name] for name in fields if name in case}
    spending = dict(case["futility"])
    if spending["spending"] == "power":
        spending["spending"] = lambda budget, timing, exponent: budget * timing**exponent
    return options | {"futility_spending": FutilitySpending(**spending)}


def _assert_reference(case, expected):
    trial, schedule = _trial()
    options = _options(case)
    if case.get("design"):
        fit = weighted_logrank_design(trial, **schedule, beta=case["beta"], information_scale="alternative", **options)
        assert fit.accrual_multiplier == pytest.approx(expected["multiplier"], abs=3e-7, rel=0)
        np.testing.assert_allclose(fit.information.counts.total_enrollment, expected["enrollment"], atol=3e-5, rtol=0)
        np.testing.assert_allclose(fit.event_targets, expected["events"], atol=2e-5, rtol=0)
        result = fit.operating_characteristics
        assert result.power == pytest.approx(1 - case["beta"], abs=1e-10, rel=0)
        assert result.lower_boundaries[-1] == pytest.approx(result.upper_boundaries[-1], abs=1e-10, rel=0)
        assert result.alternative.lower.sum() == pytest.approx(case["beta"], abs=1e-10, rel=0)
    else:
        base = weighted_logrank_information(trial, **schedule)
        moments = replace(base, null_information=np.array(case["null"]), information=np.array(case["alternative"]),
                          theta=np.array(case["theta"]))
        result = weighted_logrank_power(moments, information_scale=case["scale"], **options)
    for side in ("upper", "lower"):
        np.testing.assert_allclose(getattr(result, f"{side}_boundaries"), np.asarray(expected["bounds"][side], dtype=float),
                                   atol=4e-7, rtol=0, err_msg=side)
    for hypothesis in ("null", "alternative"):
        for field, expected_values in expected[hypothesis].items():
            actual = getattr(getattr(result, hypothesis), field)
            np.testing.assert_allclose(actual, expected_values, atol=9e-8, rtol=0, err_msg=f"{hypothesis}.{field}")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_futility_spending_matches_gsdesign2(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_futility_spending_matches_live_r():
    env = os.environ.copy()
    reference_lib = env.get("BIOMED_WLR_REFERENCE_LIB")
    if reference_lib:
        env["R_LIBS_USER"] = os.pathsep.join(value for value in (reference_lib, env.get("R_LIBS_USER")) if value)
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        _assert_reference(case, live[case["id"]])


def test_prior_unspent_alpha_carries_to_the_next_eligible_look():
    trial, schedule = _trial()
    information = weighted_logrank_information(trial, **schedule)
    plan = weighted_logrank_power(
        information, spending=lambda budget, times, _: budget * times, efficacy_timing=[.2, .6, .8],
        test_efficacy=[False, True, True],
    )
    assert np.isposinf(plan.upper_boundaries[0])
    assert plan.null.upper[1] == pytest.approx(.025 * .6, abs=2e-12, rel=0)
    assert plan.type1_error == pytest.approx(.025 * .8, abs=2e-12, rel=0)


def test_futility_spend_is_limited_when_both_tails_meet():
    trial, schedule = _trial()
    base = weighted_logrank_information(trial, **schedule)
    information = replace(base, null_information=np.array([1.]), information=np.array([1.]), theta=np.array([4.]))
    result = weighted_logrank_power(information, upper_boundaries=[2.], futility_spending=FutilitySpending(.15))
    np.testing.assert_array_equal(result.lower_boundaries, [2.])
    assert result.power == pytest.approx(ndtr(2), abs=1e-13, rel=0)
    assert result.alternative.lower.sum() == pytest.approx(ndtr(-2), abs=1e-13, rel=0)
    assert result.alternative.continuing[-1] == pytest.approx(0., abs=1e-14, rel=0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"lower_boundaries": [-np.inf] * 3, "futility_spending": FutilitySpending(.1)}, "mutually exclusive"),
        ({"test_futility": [1, 0, 1]}, "Boolean"),
        ({"efficacy_timing": [.2, .1, 1]}, "nondecreasing"),
        ({"futility_spending": FutilitySpending(.1, hypothesis="hypothesis")}, "valid FutilitySpending"),
        ({"spending": lambda budget, t, p: np.array([budget, 0, budget])}, "nondecreasing cumulative spend"),
    ],
)
def test_futility_spending_rejects_invalid_settings(options, message):
    trial, schedule = _trial()
    with pytest.raises(ValueError, match=message):
        weighted_logrank_power(weighted_logrank_information(trial, **schedule), **options)
