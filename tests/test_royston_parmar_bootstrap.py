import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_bootstrap import bootstrap_standardize_royston_parmar
from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_bootstrap"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, expected):
    knots = np.asarray(case["knots"])
    coefficients = np.asarray(expected["coefficients"])
    location_stop = len(knots) + 2
    ancillary = {1: coefficients[location_stop:]} if case.get("ancillary") else {}
    fit = RoystonParmarFit(
        coefficients[:len(knots)], coefficients[len(knots):location_stop], ancillary,
        None, knots, case["scale"], "log", 0.0, 70,
    )
    i = np.arange(1, 71)
    x = ((i * 7) % 23 - 11) / 10
    weights = 1 + (i % 4) / 3 if case.get("weighted") else None
    scenarios = {}
    for group in (0, 1):
        arm = np.full(len(i), group)
        scenarios[f"at{group + 1}"] = RoystonParmarScenario(
            np.column_stack((arm, x)), {1: arm[:, None]} if ancillary else None, weights,
        )
    reference = f"at{1 + case.get('reference', 0)}"
    comparison = next(name for name in scenarios if name != reference)
    tolerances = {"survival": 5e-13, "hazard": 5e-13, "rmst": 1.1e-5, "quantile": 4e-5}
    for measure in case["measures"]:
        points = [0.25, 0.5] if measure == "quantile" else [0.7, 2.5, 6.0]
        result = bootstrap_standardize_royston_parmar(
            fit, points, scenarios, measure=measure, contrast=case["contrast"],
            reference=reference, confidence_level=case["confidence_level"],
            coefficient_draws=expected["draws"],
        )
        np.testing.assert_array_equal(result.coefficient_draws, expected["draws"])
        np.testing.assert_array_equal(result.evaluation, points)
        assert result.reference == reference
        assert result.measure == measure
        rows = {name: (curve, result.curve_draws[name]) for name, curve in result.curves.items()}
        rows["contrast"] = result.contrasts[comparison], result.contrast_draws[comparison]
        for name, (curve, draws) in rows.items():
            ref = expected["measures"][measure][name]
            for field, actual in (
                ("estimate", curve.estimate), ("standard_error", curve.standard_error),
                ("intervals", curve.confidence_intervals), ("draws", draws),
            ):
                np.testing.assert_allclose(
                    actual, ref[field], rtol=0, atol=tolerances[measure],
                    err_msg=f"{case['id']} {measure} {name} {field}",
                )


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


def _exponential_fit(covariance=None):
    return RoystonParmarFit(
        np.array([0.0, 1.0]), np.empty(0), {}, covariance,
        np.array([-10.0, 10.0]), "hazard", "log", 0.0, 1,
    )


@pytest.mark.parametrize(("contrast", "expected"), [("difference", 0.0), ("ratio", 1.0)])
def test_singular_covariance_and_shared_draws(contrast, expected):
    fit = _exponential_fit(np.array([[0.01, 0.02], [0.02, 0.04]]))
    scenarios = {"a": RoystonParmarScenario(), "b": RoystonParmarScenario()}
    options = dict(contrast=contrast, reference="b", n_resamples=16, seed=32)
    result = bootstrap_standardize_royston_parmar(fit, [1.0, 2.0], scenarios, **options)
    repeated = bootstrap_standardize_royston_parmar(fit, [1.0, 2.0], scenarios, **options)
    np.testing.assert_array_equal(result.coefficient_draws, repeated.coefficient_draws)
    np.testing.assert_allclose(result.coefficient_draws[:, 1] - 1, 2 * result.coefficient_draws[:, 0], atol=1e-15)
    np.testing.assert_array_equal(result.curve_draws["a"], result.curve_draws["b"])
    np.testing.assert_array_equal(result.contrast_draws["a"], np.full((16, 2), expected))
    np.testing.assert_array_equal(result.contrasts["a"].standard_error, [0.0, 0.0])
    np.testing.assert_array_equal(result.contrasts["a"].confidence_intervals, np.full((2, 2), expected))


def test_quantile_keeps_invalid_draw_alignment():
    draws = [[0, 1], [0, -1], [np.log(2), 1]]
    result = bootstrap_standardize_royston_parmar(
        _exponential_fit(), [0.5], measure="quantile", coefficient_draws=draws, confidence_level=0.8,
    )
    median = np.log(2)
    curve = result.curves["baseline"]
    np.testing.assert_allclose(result.curve_draws["baseline"][:, 0], [median, np.nan, median / 2], atol=1e-12)
    np.testing.assert_allclose(curve.estimate, [median], atol=1e-12)
    np.testing.assert_allclose(curve.standard_error, [median / (2 * np.sqrt(2))], atol=1e-12)
    np.testing.assert_allclose(curve.confidence_intervals, [[0.55 * median, 0.95 * median]], atol=1e-12)


def test_generated_draw_input_validation():
    fit = _exponential_fit(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="positive semidefinite"):
        bootstrap_standardize_royston_parmar(fit, [1.0], n_resamples=10)
    with pytest.raises(ValueError, match="requires fitted coefficient covariance"):
        bootstrap_standardize_royston_parmar(_exponential_fit(), [1.0], n_resamples=10)
    with pytest.raises(ValueError, match="when coefficient_draws is omitted"):
        bootstrap_standardize_royston_parmar(fit, [1.0], coefficient_draws=[[0.0, 1.0]], seed=4)
