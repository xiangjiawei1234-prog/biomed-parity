from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import ndtr

from biomed_parity.group_sequential_spending import FutilitySpending, HarmSpending, normal_harm_probabilities
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import weighted_logrank_information, weighted_logrank_power
from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_harm"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _trial():
    return SurvivalTrial(control_hazards=[.08], hazard_durations=[], accrual_rates=[20], accrual_durations=[12],
                         allocation_ratio=1.)


def _reference_power(case):
    base = weighted_logrank_information(_trial(), analysis_times=[12, 18, 24], hazard_ratios=[.65])
    information = replace(base, null_information=np.array(case["null"]), information=np.array(case["alternative"]),
                          theta=np.array(case["theta"]))
    options = {f"{name}_boundaries": np.asarray(case[name], dtype=float)
               for name in ("upper", "lower", "harm") if name in case}
    if "beta_spend" in case:
        options["futility_spending"] = FutilitySpending(case["beta_spend"], parameter=-2)
    if "harm_total" in case:
        options["harm_spending"] = HarmSpending(case["harm_total"], parameter=case["harm_parameter"],
                                                timing=case.get("harm_timing"))
    return weighted_logrank_power(information, information_scale=case["scale"], spending="ldof",
                                  binding=case.get("binding", False), test_harm=case["test_harm"], **options)


def _assert_reference(case, expected):
    result = _reference_power(case)
    for side, values in expected["bounds"].items():
        np.testing.assert_allclose(getattr(result, f"{side}_boundaries"), np.asarray(values, dtype=float),
                                   atol=1e-6, rtol=0)
    for hypothesis in ("null", "alternative"):
        actual = getattr(result, hypothesis)
        monitor = getattr(result, f"harm_monitoring_{hypothesis}").lower
        for name, want in expected[hypothesis].items():
            got = monitor if name == "harm_monitoring" else getattr(actual, name)
            np.testing.assert_allclose(got, want, atol=4e-8, rtol=0, err_msg=f"{hypothesis}.{name}")
        np.testing.assert_allclose(actual.harm + actual.futility, actual.lower, atol=2e-14, rtol=0)
        np.testing.assert_allclose(np.cumsum(actual.upper + actual.harm + actual.futility) + actual.continuing,
                                   1, atol=2e-12, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_normal_harm_monitoring_matches_r(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_normal_harm_monitoring_matches_live_r():
    env = os.environ.copy()
    lib = env.get("BIOMED_WLR_REFERENCE_LIB")
    if lib:
        env["R_LIBS_USER"] = os.pathsep.join(value for value in (lib, env.get("R_LIBS_USER")) if value)
    output = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(output.stdout)["results"]
    for case in CASES:
        _assert_reference(case, live[case["id"]])


def test_exclusive_harm_can_be_the_only_lower_stop():
    plan = normal_harm_probabilities([1.], [2.], [0.], [-1.5], effect=.25, test_futility=False)
    np.testing.assert_allclose(plan.harm, [ndtr(-1.75)], atol=1e-15)
    np.testing.assert_array_equal(plan.futility, [0.])
    np.testing.assert_allclose(plan.upper, [ndtr(-1.75)], atol=1e-15)
    assert plan.continuing[-1] == pytest.approx(1 - 2 * ndtr(-1.75), abs=1e-15)


def test_harm_monitoring_uses_selected_weighted_logrank_enrollment():
    common = dict(analysis_times=[12., 18., 24.], hazard_ratios=[.65], beta=.15,
                  futility_spending=FutilitySpending(.15, parameter=-2))
    baseline = weighted_logrank_design(_trial(), **common)
    fitted = weighted_logrank_design(_trial(), **common, harm_spending=HarmSpending(.05, parameter=-3))
    assert fitted.accrual_multiplier == baseline.accrual_multiplier
    assert fitted.power == baseline.power
    result = fitted.operating_characteristics
    assert np.all(result.harm_boundaries <= result.lower_boundaries)
    assert result.harm_monitoring_null.lower.sum() > result.null.harm.sum()


def test_harm_does_not_reassign_futility_stops_at_disabled_look():
    plan = normal_harm_probabilities([.5, 1.], [np.inf, 2.], [-.5, 0], [-.2, -.9], test_harm=[False, True])
    assert plan.harm[0] == 0
    assert plan.futility[0] == pytest.approx(ndtr(-.5), abs=1e-15)
    with pytest.raises(ValueError, match="must not exceed"):
        normal_harm_probabilities([1.], [0.], [-1.], [.5])
