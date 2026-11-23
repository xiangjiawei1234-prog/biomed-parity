import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_prediction_calibration import dynamic_calibration


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "joint_prediction_calibration"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["cases"]
PUBLIC_CASES = [case for case in CASES if EXPECTED[case["id"]]["public"] is not None]


def _fit(case, values, convention, **overrides):
    options = dict(
        entry=values["entry"],
        df=case.get("df"),
        prediction_grid=case.get("grid"),
        confidence_level=case.get("confidence_level", 0.95),
        convention=convention,
    )
    options.update(overrides)
    return dynamic_calibration(
        values["time"], values["event"], values["risk"], case["landmark"], case["horizon"], **options,
    )


def _check_estimates(result, expected, tolerance):
    np.testing.assert_allclose(result.predicted, expected["predicted"], rtol=0, atol=2e-15)
    np.testing.assert_allclose(result.observed, expected["observed"], rtol=0, atol=tolerance)
    np.testing.assert_allclose(
        result.confidence_intervals, expected["interval"], rtol=0, atol=tolerance,
    )
    assert np.all(result.confidence_intervals[:, 0] <= result.observed)
    assert np.all(result.confidence_intervals[:, 1] >= result.observed)
    np.testing.assert_allclose(
        result.subject_predictions[result.included], expected["subject_predicted"], rtol=0, atol=2e-15,
    )
    np.testing.assert_allclose(
        result.subject_calibrated[result.included], expected["subject_calibrated"], rtol=0, atol=tolerance,
    )
    np.testing.assert_allclose((result.ici, result.e50, result.e90), expected["metrics"], rtol=0, atol=tolerance)


def _check_manual(case, expected, convention):
    result = _fit(case, expected["data"], convention)
    stats = expected[convention]
    np.testing.assert_array_equal(result.included, stats["included"])
    assert np.isnan(result.subject_predictions[~result.included]).all()
    assert np.isnan(result.subject_calibrated[~result.included]).all()
    assert result.n_events == stats["n_events"]
    assert result.log_likelihood == pytest.approx(stats["log_likelihood"], rel=0, abs=2e-11)
    np.testing.assert_allclose(result.knots, stats["knots"], rtol=0, atol=1e-13)
    np.testing.assert_allclose(result.coefficients, stats["coefficients"], rtol=2e-10, atol=1e-11)
    np.testing.assert_allclose(result.coefficient_covariance, stats["covariance"], rtol=2e-9, atol=1e-11)
    _check_estimates(result, stats, 3e-11)
    offset = 1e-6 if convention == "jmbayes2" else 0
    assert result.landmark == case["landmark"] + offset
    assert result.horizon == case["horizon"] + offset


def _check_public(case, expected):
    result = _fit(case, expected["data"], "jmbayes2", prediction_grid=None, confidence_level=0.95)
    _check_estimates(result, expected["public"], 3e-9)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("convention", ("standard", "jmbayes2"))
def test_calibration_against_survival_coxph(case, convention):
    _check_manual(case, EXPECTED[case["id"]], convention)


@pytest.mark.parametrize("case", PUBLIC_CASES, ids=lambda case: case["id"])
def test_calibration_against_public_jmbayes2_snapshot(case):
    _check_public(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_survival_coxph_and_jmbayes2():
    environment = os.environ.copy()
    reference = environment.get("BIOMED_JMBAYES2_REFERENCE_LIB")
    if reference:
        environment["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, environment.get("R_LIBS_USER"))))
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120, env=environment,
    )
    parsed = json.loads(output.stdout)
    if reference:
        assert parsed["versions"]["JMbayes2"]
    for case in CASES:
        expected = parsed["cases"][case["id"]]
        _check_manual(case, expected, "standard")
        _check_manual(case, expected, "jmbayes2")
        if expected["public"] is not None:
            _check_public(case, expected)


def test_without_intervals_preserves_curve_and_accepts_na_outside_landmark_set():
    case = CASES[1]
    expected = EXPECTED[case["id"]]
    data = expected["data"]
    risks = np.where(expected["standard"]["included"], data["risk"], np.nan)
    plain = _fit(case, dict(data, risk=risks), "standard", confidence_level=None)
    band = _fit(case, data, "standard")
    assert plain.confidence_intervals is None
    np.testing.assert_array_equal(plain.observed, band.observed)
    np.testing.assert_array_equal(plain.subject_calibrated, band.subject_calibrated)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"df": False}, "df must be a positive integer"),
        ({"df": 1.5}, "df must be a positive integer"),
        ({"confidence_level": 1.0}, "confidence_level"),
        ({"prediction_grid": [0, 0.5]}, "strictly between zero and one"),
        ({"prediction_grid": []}, "nonempty"),
        ({"risks": [0.3] * 4}, "distinct spline boundary"),
        ({"risks": [0, 0.3, 0.45, 0.8]}, "strictly between zero and one"),
        ({"event": [0] * 4}, "requires an observed event"),
    ],
)
def test_degenerate_and_invalid_inputs(overrides, message):
    values = dict(time=[1.2, 1.6, 2.1, 2.7], event=[1, 0, 0, 1], risks=[0.15, 0.3, 0.45, 0.8],
                  landmark=1.0, horizon=2.0, df=1)
    values.update(overrides)
    with pytest.raises(ValueError, match=message):
        dynamic_calibration(**values)
