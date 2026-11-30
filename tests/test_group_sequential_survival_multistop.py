import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential import crossing_probabilities
from biomed_parity.group_sequential_binomial_spending import binomial_spending_from_survival
from biomed_parity.group_sequential_spending import normal_harm_probabilities
from biomed_parity.group_sequential_survival import SurvivalTrial, group_sequential_survival_design


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_survival_multistop"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, expected):
    fit = group_sequential_survival_design(case["fractions"], trial=SurvivalTrial(**case.get("trial", {})),
                                           **case["options"])
    for name in ("analysis_times", "minimum_followup", "event_targets"):
        np.testing.assert_allclose(getattr(fit, name), expected[name], atol=1.4e-6, rtol=0)
    for name in ("alternative_effect", "upper_boundaries", "lower_boundaries", "power"):
        np.testing.assert_allclose(getattr(fit, name), expected[name], atol=2e-8, rtol=0)
    np.testing.assert_allclose(fit.fixed_design.counts.total_events, expected["fixed_events"], atol=2e-8, rtol=0)
    np.testing.assert_allclose(fit.trial.accrual_rates, expected["accrual_rates"], atol=1.4e-6, rtol=0)
    np.testing.assert_allclose(fit.trial.accrual_durations, np.atleast_1d(expected["accrual_durations"]), atol=2e-7, rtol=0)
    for name, values in expected["counts"].items():
        np.testing.assert_allclose(getattr(fit.counts, name), values, atol=1.4e-6, rtol=0)
    means = (0.0, fit.alternative_effect)
    if expected["harm_boundaries"] is None:
        assert fit.harm_boundaries is None
        curves = [crossing_probabilities(fit.information_fractions, fit.lower_boundaries, fit.upper_boundaries,
                                        effect=value) for value in means]
        lower = np.column_stack([curve.lower for curve in curves])
        if case["id"] == "type6-close-final":
            assert fit.lower_boundaries[-1] == fit.upper_boundaries[-1]
        else:
            assert curves[0].lower.sum() == pytest.approx(expected["astar"], abs=1e-12, rel=0)
    else:
        np.testing.assert_allclose(fit.harm_boundaries, expected["harm_boundaries"], atol=2e-8, rtol=0)
        curves = [normal_harm_probabilities(fit.information_fractions, fit.upper_boundaries, fit.lower_boundaries,
                                            fit.harm_boundaries, effect=value) for value in means]
        lower = np.column_stack([curve.futility for curve in curves])
        np.testing.assert_allclose(np.column_stack([curve.harm for curve in curves]), expected["harm_probability"],
                                   atol=7e-9, rtol=0)
        if case["id"] == "type8-capped-harm":
            np.testing.assert_array_equal(fit.harm_boundaries[:2], fit.lower_boundaries[:2])
            assert np.all(fit.harm_boundaries[2:] < fit.lower_boundaries[2:])
    np.testing.assert_allclose(np.column_stack([curve.upper for curve in curves]), expected["upper_probability"],
                               atol=7e-9, rtol=0)
    np.testing.assert_allclose(lower, expected["lower_probability"], atol=7e-9, rtol=0)
    nominal = crossing_probabilities(fit.information_fractions, fit.lower_boundaries, fit.upper_boundaries,
                                     respect_lower=False)
    assert nominal.upper_total == pytest.approx(case["options"].get("alpha", .025) / case["options"].get("sided", 1),
                                                abs=2e-13, rel=0)
    if expected["exact"] is not None:
        exact = binomial_spending_from_survival(fit)
        assert exact.test_type == case["options"]["test_type"]
        for name, values in expected["exact"].items():
            if name == "power":
                assert exact.power == pytest.approx(values, abs=6e-14, rel=0)
            else:
                np.testing.assert_array_equal(getattr(exact, name), values)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_multistop_calendar_matches_gsdesign(case):
    _check(case, next(row for row in EXPECTED["cases"] if row["id"] == case["id"]))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R oracle is opt-in")
def test_multistop_calendar_matches_live_gsdesign():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    env = os.environ.copy()
    if reference := env.get("BIOMED_GSDESIGN_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    version = subprocess.run(["Rscript", "-e", 'cat(packageVersion("gsDesign") >= "4.0.0")'],
                             capture_output=True, text=True, env=env, check=True).stdout
    if version.strip() != "TRUE":
        pytest.skip("this gsSurv oracle requires gsDesign >= 4.0.0")
    output = subprocess.run(["Rscript", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
                            capture_output=True, text=True, env=env, check=True)
    for case, result in zip(CASES, json.loads(output.stdout)["cases"], strict=True):
        _check(case, result)


def test_type8_uses_type4_efficacy_and_futility_and_validates_null_budget():
    a = group_sequential_survival_design(test_type=4, futility_parameter=-3.)
    b = group_sequential_survival_design(test_type=8, astar=.27, futility_parameter=-3.)
    np.testing.assert_array_equal(a.event_targets, b.event_targets)
    np.testing.assert_array_equal(a.upper_boundaries, b.upper_boundaries)
    np.testing.assert_array_equal(a.lower_boundaries, b.lower_boundaries)
    assert np.all(b.harm_boundaries <= b.lower_boundaries)
    with pytest.raises(ValueError, match="astar must be between"):
        group_sequential_survival_design(test_type=6, astar=.99)
