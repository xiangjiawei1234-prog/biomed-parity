import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import expit
from scipy.stats import beta

from biomed_parity.group_sequential_binomial import _increment_masses, _integer_efficacy_thresholds
from biomed_parity.group_sequential_binomial_inference import _spending_limit
from biomed_parity.group_sequential_binomial_median import binomial_efficacy_median_estimates


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_binomial_inference"
CASES = json.loads((REFERENCE / "expected-median.json").read_text())["cases"]


def _r_column(rows, name):
    return np.array([np.nan if row[name] == "NA" else float(row[name]) for row in rows])


def _check(case):
    options = {name: case[name] for name in (
        "allocation_ratio", "planned_final_events", "spending_times", "final_review", "spending", "parameter", "scale",
    ) if name in case}
    if case["spending"] == "power":
        exponent = options.pop("parameter")
        options["spending"] = lambda alpha, times: alpha * times**exponent
    result = binomial_efficacy_median_estimates(case["counts"], case["events"], tolerance=1e-10, **options)
    assert result.scale == case["scale"]
    np.testing.assert_allclose(result.spending_times, _r_column(case["repeated"], "spending_time"), rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.estimate, _r_column(case["repeated"], "estimate"), rtol=1e-14, atol=2e-15)
    for mode in ("repeated", "sequential"):
        for column in ("lower", "upper", "median_unbiased"):
            np.testing.assert_allclose(getattr(getattr(result, mode), column), _r_column(case[mode], column),
                                       rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_binomial_median_estimates_match_saved_gsdesign(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_binomial_median_estimates_match_live_gsdesign():
    env = os.environ.copy()
    reference = env.get("BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (
            reference, env.get("BIOMED_GSDESIGN_REFERENCE_LIB"), env.get("R_LIBS_USER"),
        )))
    else:
        probe = subprocess.run(
            ["Rscript", "--vanilla", "-e",
             'quit(status = as.integer(!requireNamespace("gsDesign", quietly=TRUE) || '
             '!("sequentialMedianEstimateBinomialExact" %in% getNamespaceExports("gsDesign"))))'],
            env=env, capture_output=True, timeout=30,
        )
        if probe.returncode:
            pytest.skip("install gsDesign with exact median estimates or set BIOMED_GSDESIGN_MEDIAN_REFERENCE_LIB")
    results = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "median-estimates.R")],
                             env=env, capture_output=True, check=True, text=True, timeout=120)
    for case in json.loads(results.stdout)["cases"]:
        _check(case)


def test_exact_hull_retains_accepted_probability_after_a_rejection_gap():
    sizes, counts = np.array([14, 16, 26]), [7, 8, 12]
    times = np.array([.344, .538, .557])
    result = binomial_efficacy_median_estimates(
        sizes, counts, spending_times=times, scale="HR", tolerance=1e-10,
    )
    budget = _spending_limit(.5, times, "hsd", -4)
    # The final observed count is rejected, accepted and rejected again.
    assert [_integer_efficacy_thresholds(_increment_masses(sizes, p), budget)[0][-1] >= counts[-1]
            for p in (.635, .648, .66)] == [True, False, True]
    assert expit(np.log(result.repeated.upper[-1])) == pytest.approx(.652527, abs=5e-4)


@pytest.mark.parametrize("count", [0, 6, 19])
def test_fixed_look_uses_geometric_midpoint_of_beta_medians(count):
    result = binomial_efficacy_median_estimates([19], [count], scale="HR", allocation_ratio=3)
    lower = beta.ppf(.5, count, 20 - count) if count else 0.
    upper = beta.ppf(.5, count + 1, 19 - count) if count < 19 else 1.
    expected_lower = lower / (3 * (1 - lower))
    expected_upper = upper / (3 * (1 - upper)) if upper < 1 else np.inf
    np.testing.assert_allclose(result.sequential.lower, [expected_lower], rtol=2e-8)
    np.testing.assert_allclose(result.sequential.upper, [expected_upper], rtol=2e-8)
    np.testing.assert_allclose(result.sequential.median_unbiased, [np.sqrt(expected_lower * expected_upper)], rtol=2e-8)
