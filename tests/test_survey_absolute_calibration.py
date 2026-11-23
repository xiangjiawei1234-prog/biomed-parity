import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_calibration import calibrate, calibrate_replicates, calibrated_total
from biomed_parity.survey_replicates import svrepdesign


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "survey_absolute_calibration"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text())["results"]


def _check(case, expected):
    weights = np.asarray(case["weights"])
    controls = np.column_stack((np.ones(len(weights)), case["x"]))
    options = dict(
        calfun=case["method"], bounds=case["bounds"], variance=case.get("variance"),
        epsilon=1e-12, maxit=150, bounds_const=True,
    )
    fit = calibrated_total(case["y"], weights, controls, case["population"], **options)
    error = 1e-10
    np.testing.assert_allclose(fit.calibration.weights, expected["weights"], atol=error, rtol=0)
    np.testing.assert_allclose(fit.estimate, expected["total"], atol=error, rtol=0)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], atol=error, rtol=0)
    assert fit.calibration.converged
    np.testing.assert_allclose(fit.calibration.control_totals, case["population"], atol=1e-11, rtol=0)

    if "replicates" in case:
        design = svrepdesign(
            case["replicates"], weights, type="other", scale=1 / 3, rscales=[1, 1, 1],
            combined_weights=True, mse=True,
        )
        calibrated = calibrate_replicates(design, controls, case["population"], **options)
        result = calibrated.total(case["y"])
        np.testing.assert_allclose(calibrated.analysis_weights, expected["replicates"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(result.replicate_estimates[:, 0], expected["replicate_totals"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(result.covariance, expected["replicate_variance"], atol=1e-11, rtol=0)
        np.testing.assert_array_equal(calibrated.analysis_weights[np.asarray(case["replicates"]) == 0], 0.)
        relative = calibrate_replicates(design, controls, case["population"], **(options | {"bounds_const": False}))
        np.testing.assert_allclose(relative.analysis_weights, expected["legacy_replicates"], atol=1e-11, rtol=0)
        assert np.max(np.abs(calibrated.analysis_weights - relative.analysis_weights)) > .1


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_absolute_calibration_matches_r(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_absolute_calibration_against_survey():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=60,
    )
    records = json.loads(output.stdout)["results"]
    for case in CASES:
        _check(case, records[case["id"]])


@pytest.mark.parametrize(("method", "bounds"), [("linear", (10, 35)), ("raking", (10, 35)), ("logit", (.5, 35))])
def test_large_benchmark_respects_absolute_bounds_from_original_units(method, bounds):
    fit = calibrate([1., 0., 1., 1.], [1., 1., 1., 1.], [90.], calfun=method,
                    bounds=bounds, bounds_const=True, epsilon=1e-12)
    np.testing.assert_allclose(fit.weights, [30, 0, 30, 30], atol=1e-10, rtol=0)
    assert np.all(fit.weights[fit.weights > 0] <= bounds[1])


def test_impossible_bounds_warn_or_fail_with_the_control_residual():
    with pytest.raises(RuntimeError, match="failed to converge"):
        calibrate([1., 1.], [1., 1.], [5.], bounds=(.5, 2.), bounds_const=True)
    with pytest.warns(RuntimeWarning, match="failed to converge"):
        constrained = calibrate([1., 1.], [1., 1.], [5.], bounds=(.5, 2.), bounds_const=True, force=True)
    assert not constrained.converged
    assert np.max(constrained.weights) <= 2
    assert constrained.relative_errors[0] >= 1 / 6


def test_absolute_logit_brackets_the_positive_original_weights():
    with pytest.raises(ValueError, match="strictly bracket each positive input weight"):
        calibrate([1., 2., 3.], [1., 1., 1.], [7.], calfun="logit", bounds=(0., 3.), bounds_const=True)
    fit = calibrate([1., 2., 3.], [1., 1., 1.], [6.5], bounds=(2., 2.5), bounds_const=True)
    np.testing.assert_allclose(fit.weights, [2., 2., 2.5], atol=1e-12)


def test_absolute_calibration_with_many_rows_and_few_controls():
    rows = np.arange(20000)
    weights = 1.2 + (rows % 7) / 5
    control = (rows * 17 % 101) / 101
    matrix = np.column_stack((np.ones(len(rows)), control))
    expected = weights * (1 + 0.2 * control)
    population = np.einsum("ni,n->i", matrix, expected)
    fit = calibrate(weights, matrix, population, bounds=(0.8, 3.5), bounds_const=True, epsilon=1e-12)
    np.testing.assert_allclose(fit.weights, expected, atol=1e-12, rtol=0)
