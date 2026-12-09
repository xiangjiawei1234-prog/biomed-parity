import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_binomial_inference import (
    binomial_efficacy_confidence_intervals,
    binomial_repeated_pvalues,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_binomial_inference"
EXPECTED = json.loads((REFERENCE / "expected-hull.json").read_text())


def _compare(actual, expected):
    values = [np.nan if value == "NA" else float(value) for value in expected]
    np.testing.assert_allclose(actual, values, rtol=2e-8, atol=2e-9)


def _check(case):
    options = {key: case[key] for key in (
        "allocation_ratio", "confidence_level", "planned_final_events",
        "spending_times", "final_review", "spending", "parameter",
    ) if key in case}
    current = binomial_efficacy_confidence_intervals(
        case["sizes"], case["counts"], **options, inversion="hull", tolerance=1e-12,
    )
    _compare(current.estimate, case["repeated"]["estimate"])
    for mode in ("repeated", "sequential"):
        _compare(getattr(current, mode).lower, case[mode]["conf.low"])
        _compare(getattr(current, mode).upper, case[mode]["conf.high"])
    if case["id"] == "returns_to_acceptance":
        previous = binomial_efficacy_confidence_intervals(case["sizes"], case["counts"], **options)
        assert current.repeated.lower[1] < previous.repeated.lower[1] - .25


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_binomial_confidence_hull_matches_saved_gsdesign(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_binomial_hull_inference_matches_live_gsdesign():
    env = os.environ.copy()
    reference = env.get("BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB")
    if not reference:
        pytest.skip("set BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB for the current gsDesign build")
    env["R_LIBS_USER"] = os.pathsep.join(filter(None, (
        reference, env.get("BIOMED_GSDESIGN_REFERENCE_LIB"), env.get("R_LIBS_USER"),
    )))
    output = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "hull-intervals.R")],
                            env=env, capture_output=True, check=True, text=True, timeout=120)
    results = json.loads(output.stdout)
    for case in results["cases"]:
        _check(case)
    for case in results["pvalues"]:
        _check_pvalues(case)


def _check_pvalues(case):
    options = {key: case[key] for key in (
        "spending_times", "planned_final_events", "spending", "parameter", "final_review", "direction",
    ) if key in case}
    if options["spending"] == "power":
        exponent = options.pop("parameter")
        options["spending"] = lambda alpha, times: alpha * times**exponent
    result = binomial_repeated_pvalues(
        case["sizes"], case["counts"], case["probability"], **options, inversion="hull", tolerance=1e-10,
    )
    np.testing.assert_allclose(result.repeated, case["repeated"], atol=3e-10, rtol=1e-9)
    np.testing.assert_array_equal(result.efficacy_boundaries, case["bounds"])
    assert result.sequential == pytest.approx(case["sequential"], abs=3e-10)
    if case["id"] == "later_alpha_accepted":
        previous = binomial_repeated_pvalues(case["sizes"], case["counts"], case["probability"], **options)
        assert result.repeated[2] > previous.repeated[2] + .07


@pytest.mark.parametrize("case", EXPECTED["pvalues"], ids=lambda case: case["id"])
def test_binomial_pvalue_hull_matches_saved_gsdesign(case):
    _check_pvalues(case)
