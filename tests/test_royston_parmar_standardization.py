import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import RoystonParmarFit, fit_royston_parmar
from biomed_parity.royston_parmar_standardization import (
    RoystonParmarScenario, standardize_royston_parmar,
)


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_standardization"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _inputs(case):
    i = np.arange(1, 71)
    x = ((i * 7) % 23 - 11) / 10
    arm = i % 2
    time = np.exp(1.3 - 0.4 * arm + 0.2 * x + (0.55 + 0.16 * arm) * np.sin(3 * i))
    right = np.where(i % 5 > 0, time, np.inf)
    weights = 1 + (i % 4) / 3 if case.get("weighted") else None
    scenarios = {}
    for group in (0, 1):
        arm_rows = np.full(len(time), group)
        scenarios[f"at{group + 1}"] = RoystonParmarScenario(
            np.column_stack((arm_rows, x)), {1: arm_rows[:, None]} if case.get("ancillary") else None,
            weights,
        )
    return time, right, np.column_stack((arm, x)), weights, scenarios


def _check(case, reference):
    time, right, design, weights, scenarios = _inputs(case)
    knots = np.asarray(case["knots"])
    ancillary = {1: design[:, :1]} if case.get("ancillary") else None
    fit = fit_royston_parmar(
        time, right, design, knots=knots, scale=case["scale"], weights=weights, ancillary=ancillary,
    )
    expected = np.asarray(reference["coefficients"])
    actual = np.r_[fit.gamma, fit.coefficients, *fit.ancillary_coefficients.values()]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=8e-7)
    np.testing.assert_allclose(fit.covariance, reference["covariance"], rtol=2e-7, atol=5e-9)
    # Feed the same fit into both computations to compare the post-fit estimator.
    reference_fit = replace(
        fit, gamma=expected[:len(knots)], coefficients=expected[len(knots):len(knots) + 2],
        ancillary_coefficients={1: expected[len(knots) + 2:]} if ancillary else {},
        covariance=np.asarray(reference["covariance"]),
    )
    for measure in case["measures"]:
        points = [0.25, 0.5] if measure == "quantile" else [0.7, 2.5, 6]
        transform = case.get("rmst_transform", case["transform"]) if measure == "rmst" else case["transform"]
        result = standardize_royston_parmar(
            reference_fit, points, scenarios, measure=measure, contrast=case["contrast"],
            reference=f"at{1 + case.get('reference', 0)}", confidence_level=0.90, transform=transform,
        )
        native = standardize_royston_parmar(fit, points, scenarios, measure=measure)
        rows = {**result.curves, "contrast": next(iter(result.contrasts.values()))}
        for name, curve in rows.items():
            ref = np.asarray(reference["measures"][measure][name], dtype=float)
            np.testing.assert_allclose(curve.estimate, ref[:, 0], rtol=0, atol=8e-6,
                                       err_msg=f"{measure} {name} estimate")
            np.testing.assert_allclose(curve.standard_error, ref[:, 1], rtol=0, atol=3.4e-4)
            np.testing.assert_allclose(curve.confidence_intervals, ref[:, 2:], rtol=0, atol=8e-5)
            if name in native.curves:
                np.testing.assert_allclose(curve.estimate, native.curves[name].estimate, rtol=0, atol=3e-6)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_comparison_with_flexsurv_snapshot(case):
    _check(case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_comparison_with_live_flexsurv():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120,
    )
    outputs = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, outputs[case["id"]])


@pytest.mark.parametrize("measure", ["survival", "hazard", "rmst", "quantile"])
def test_delta_standard_errors_against_central_differences(measure):
    p = np.array([-0.35, 1.55, 0.02, -0.4])
    scenarios = {
        "control": RoystonParmarScenario([[0.0], [0.4], [1.2]], weights=[1, 1, 3]),
        "treated": RoystonParmarScenario([[0.5], [0.9], [1.7]], weights=[1, 1, 3]),
    }
    evaluation = [0.25, 0.5] if measure == "quantile" else [0.5, 3.0]

    def compare(parameters, level=None):
        fit = RoystonParmarFit(parameters[:3], parameters[3:], {}, np.eye(4),
                              np.array([-3.0, 0.5, 2.5]), "normal", "log", 0.0, 10)
        return standardize_royston_parmar(
            fit, evaluation, scenarios, measure=measure, contrast="ratio", confidence_level=level,
        )

    evaluated = compare(p, 0.95)
    columns = []
    step = 2e-6
    for perturbation in np.eye(4) * step:
        low = compare(p - perturbation)
        high = compare(p + perturbation)
        columns.append((high.contrasts["treated"].estimate - low.contrasts["treated"].estimate) / (2 * step))
    np.testing.assert_allclose(evaluated.contrasts["treated"].standard_error,
                               np.linalg.norm(columns, axis=0), rtol=3e-8, atol=2e-9)


def test_boundary_predictions_and_mixture_quantile_use_the_requested_tail():
    gamma = np.array([0.0, 1.0])
    fit = RoystonParmarFit(gamma, np.empty(0), {}, np.eye(2), np.array([-10., 10.]),
                          "hazard", "log", 0.0, 1)
    quantile = standardize_royston_parmar(fit, [1e-20, 0.5], measure="quantile")
    np.testing.assert_allclose(quantile.curves["baseline"].estimate,
                               -np.log1p(-np.array([1e-20, 0.5])), rtol=1e-11)
    times = [2., 0., 1., 2.]
    result = standardize_royston_parmar(fit, times, measure="rmst", confidence_level=0.9)
    np.testing.assert_allclose(result.curves["baseline"].estimate, -np.expm1(-np.asarray(times)), atol=2e-12)
    np.testing.assert_array_equal(result.curves["baseline"].confidence_intervals[1], [0., 0.])
