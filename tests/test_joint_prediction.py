import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_prediction import JointPredictionDraw, dynamic_survival_prediction


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "joint_prediction"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _compare(case, expected):
    result = dynamic_survival_prediction(
        case["measurement_times"], case["measurements"], case["landmark"], case["horizons"],
        [JointPredictionDraw(**entry) for entry in case["draws"]],
        baseline_breakpoints=case["baseline_breakpoints"], confidence_level=case["confidence_level"],
        quadrature_order=case.get("quadrature_order", 48),
    )
    np.testing.assert_array_equal(result.horizons, case["horizons"])
    for name, value in expected.items():
        if value is None:
            assert getattr(result, name) is None
        else:
            np.testing.assert_allclose(getattr(result, name), value, atol=2e-9, rtol=0, err_msg=name)
    np.testing.assert_allclose(result.risk + result.survival, 1, atol=4e-15, rtol=0)
    order = np.argsort(result.horizons)
    assert np.all(np.diff(result.risk[order]) >= 0)
    np.testing.assert_array_equal(result.risk[result.horizons == case["landmark"]], 0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_comparison_with_independent_r_snapshot(case):
    _compare(case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_comparison_with_live_r():
    command = ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")]
    run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    output = json.loads(run.stdout)["results"]
    for case in CASES:
        _compare(case, output[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_predictions_from_live_jmbayes2_model_draws():
    env = os.environ.copy()
    reference = env.get("BIOMED_JMBAYES2_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    else:
        installed = subprocess.run(
            ["Rscript", "--vanilla", "-e", 'quit(status = as.integer(!requireNamespace("JMbayes2", quietly=TRUE)))'],
            capture_output=True, env=env, timeout=30,
        )
        if installed.returncode:
            pytest.skip("install JMbayes2 or set BIOMED_JMBAYES2_REFERENCE_LIB for direct package comparisons")
    command = ["Rscript", "--vanilla", str(FIXTURES / "jmbayes2.R")]
    run = subprocess.run(command, capture_output=True, text=True, check=True, env=env, timeout=180)
    output = json.loads(run.stdout)
    parameters = np.asarray(output["parameters"])
    horizons = np.asarray(output["horizons"])
    landmark = output["landmark"]
    assert parameters.shape == (1200, 11)
    draws = [
        JointPredictionDraw(mu, slope, sigma, [[v0, v01], [v01, v1]], [base], association, offset)
        for mu, slope, sigma, v0, v01, v1, base, association, offset, _, _ in parameters
    ]
    result = dynamic_survival_prediction(
        output["measurement_times"], output["measurements"], landmark, horizons, draws,
        quadrature_order=24,
    )

    # Check the coefficient conversion and observed risk using the exact random
    # effects sampled during R prediction. The native predictor integrates out
    # the random effects conditional on each exported model parameter draw.
    mu, slope, _, _, _, _, base, alpha, offset, b0, b1 = parameters.T
    log_slope = alpha * (slope + b1)
    rate_at_landmark = base * np.exp(offset + alpha * (mu + b0) + log_slope * landmark)
    duration = np.broadcast_to(horizons - landmark, (len(draws), len(horizons)))
    integral = np.divide(
        np.expm1(log_slope[:, None] * duration), log_slope[:, None],
        out=duration.copy(), where=log_slope[:, None] != 0,
    )
    sampled_risk = -np.expm1(-rate_at_landmark[:, None] * integral)
    np.testing.assert_allclose(sampled_risk, output["sampled_risks"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(sampled_risk.mean(axis=0), output["risk"], rtol=0, atol=1e-11)
    np.testing.assert_allclose(result.risk, output["risk"], rtol=0, atol=0.004)


def test_baseline_only_with_zero_rate_segment_and_underflow():
    draw = JointPredictionDraw(0, 0, 1, [[1]], [500.0, 0.0, 4e-15, 800.0], 0, np.log(2))
    result = dynamic_survival_prediction(
        [0, 0.7], [20, 30], 1.5, [1.5, 2, 3, 4], [draw], baseline_breakpoints=[1, 2, 3],
    )
    np.testing.assert_allclose(result.draw_log_landmark_survival, [-1000], atol=8e-13, rtol=0)
    np.testing.assert_allclose(result.risk, [0, 0, 8e-15, 1], atol=0, rtol=3e-14)
    np.testing.assert_allclose(result.log_survival, [0, 0, -8e-15, -1600], atol=2e-12, rtol=0)
    np.testing.assert_array_equal(result.survival[[0, 1, 3]], [1, 1, 0])


def test_zero_covariance_reduces_to_affine_hazard():
    draw = JointPredictionDraw(-0.2, 0.4, 0.6, [[0, 0], [0, 0]], [0.2], -0.8, 0.12)
    result = dynamic_survival_prediction([0, 0.5], [50, -10], 0.75, [5, 10], [draw])
    coefficient = draw.association * draw.longitudinal_slope
    expected = 0.2 * np.exp(draw.log_hazard_offset + draw.association * draw.longitudinal_intercept)
    expected = expected * np.exp(coefficient * 0.75) * np.expm1(coefficient * (result.horizons - 0.75)) / coefficient
    np.testing.assert_allclose(result.log_survival, -expected, atol=2e-15, rtol=0)


def test_rank_deficient_covariance_and_duplicate_draws():
    draw = JointPredictionDraw(0.4, 0.1, 0.5, [[0.25, 0.125], [0.125, 0.0625]], [0.3], 0.65)
    result = dynamic_survival_prediction([0, 0.5], [0.8, 1], 0.75, [2, 3], (entry for entry in (draw, draw)))
    np.testing.assert_array_equal(result.risk_draws[0], result.risk_draws[1])
    np.testing.assert_array_equal(result.parameter_standard_deviation, [0, 0])
    np.testing.assert_array_equal(result.risk_credible_intervals.T, result.risk_draws)
    assert np.all((0 < result.risk) & (result.risk < 1))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("measurement_times", [0, 2], "within"),
        ("measurements", [0.6], "align"),
        ("landmark", -1, "landmark"),
        ("horizons", [-0.5], "at or after"),
        ("baseline_breakpoints", [1, 0.2], "strictly increasing"),
        ("quadrature_order", True, "quadrature_order"),
        ("confidence_level", 1, "confidence_level"),
        ("draws", [], "at least one"),
    ],
)
def test_invalid_prediction_inputs(field, value, message):
    options = dict(
        measurement_times=[0, 0.3], measurements=[0.9, 1.1], landmark=0.3,
        horizons=[0.3, 0.4], draws=[JointPredictionDraw(0, 0, 0.2, [[0.1]], [0.25], 1)],
    )
    options[field] = value
    with pytest.raises(ValueError, match=message):
        dynamic_survival_prediction(**options)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"residual_sd": 0}, "residual_sd"),
        ({"baseline_rates": [0.3, -0.2]}, "one rate per interval"),
        ({"baseline_rates": [-0.2]}, "nonnegative"),
        ({"random_effect_covariance": [[1, 2], [2, 1]]}, "positive semidefinite"),
        ({"random_effect_covariance": [[1, 2], [0, 1]]}, "symmetric"),
    ],
)
def test_invalid_draws(changes, message):
    draw = JointPredictionDraw(0, 0, 1, [[1]], [1], 1)
    with pytest.raises(ValueError, match=message):
        dynamic_survival_prediction([0], [0], 0.5, [1], [replace(draw, **changes)])
