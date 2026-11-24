import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.risk_roc import competing_risk_roc
from biomed_parity.risk_scores import score_competing_risks


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "risk_roc"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text())["results"]
METRICS = ("sensitivity", "specificity", "positive_predictive_value", "negative_predictive_value")


def _check(case, expected):
    options = dict(
        cause=case["cause"], censoring_covariates=case.get("covariates"),
        thresholds=case.get("thresholds"), cutpoints=case["cutpoints"], confidence_level=.95,
    )
    data = (case["time"], case["status"], case["horizons"], expected["risks"])
    scores = score_competing_risks(*data, cause=case["cause"], censoring_covariates=case.get("covariates"))
    for convention in ("weighted", "riskregression"):
        result = competing_risk_roc(*data, **options, predictive_values=convention)
        for model, curves in enumerate(result.curves):
            for j, curve in enumerate(curves):
                reference = expected["outputs"][model][j]
                np.testing.assert_allclose(
                    np.column_stack((curve.thresholds, curve.true_positive_rate, curve.false_positive_rate)),
                    reference["roc"], atol=5e-12, rtol=0,
                )
                assert curve.auc == pytest.approx(reference["auc"], abs=5e-12)
                assert curve.auc == pytest.approx(scores.auc.estimate[model, j], abs=5e-12)
                points = result.operating_points
                for k, field in enumerate(METRICS):
                    actual = getattr(points, field)
                    target = reference[convention]
                    np.testing.assert_allclose(actual.estimate[model, j], np.asarray(target["estimate"], float)[:, k],
                                               atol=8e-12, rtol=0)
                    np.testing.assert_allclose(actual.influence[model, j], np.asarray(target["influence"][k], float),
                                               atol=3e-7, rtol=0)
                    np.testing.assert_allclose(actual.standard_error[model, j], np.asarray(target["standard_error"], float)[:, k],
                                               atol=3e-8, rtol=0)
                if convention == "riskregression":
                    published = np.asarray(reference["published"], float)
                    actual = np.column_stack((points.cutpoints, points.sensitivity.estimate[model, j],
                        1 - points.specificity.estimate[model, j], points.positive_predictive_value.estimate[model, j],
                        points.negative_predictive_value.estimate[model, j]))
                    np.testing.assert_allclose(actual[:, :4], published[:, :4], atol=1e-11, rtol=0)
                    defined = np.isfinite(actual[:, 4])
                    np.testing.assert_allclose(actual[defined, 4], published[defined, 4], atol=1e-11, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_competing_risk_roc_matches_r(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_risk_regression_roc():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120,
    )
    result = json.loads(output.stdout)["results"]
    for case in CASES:
        _check(case, result[case["id"]])


def test_boolean_predictions_preserve_ties_and_threshold_order():
    fitted = competing_risk_roc(
        [1, 2, 3, 4], [1, 2, 1, 1], [2], np.array([[True], [True], [False], [False]]),
        thresholds=[0, 1, np.inf], cutpoints=[0, 1, np.inf], confidence_level=.95,
    )
    curve = fitted.curves[0][0]
    np.testing.assert_array_equal(curve.true_positive_rate, [1, 1, 0])
    np.testing.assert_allclose(curve.false_positive_rate, [1, 1 / 3, 0], atol=1e-15)
    assert curve.auc == pytest.approx(5 / 6)
    points = fitted.operating_points
    np.testing.assert_array_equal(points.sensitivity.estimate[0, 0], [1, 0, 0])
    np.testing.assert_allclose(points.positive_predictive_value.estimate[0, 0], [.5, np.nan, np.nan])
    np.testing.assert_array_equal(points.sensitivity.standard_error[0, 0], [0, 0, 0])


def test_absent_event_case_and_no_confidence_intervals():
    result = competing_risk_roc([1.0, 2.0], [2, 0], [1.0], [[.2], [.1]], cause=1, cutpoints=[.85])
    assert np.isnan(result.curves[0][0].auc)
    points = result.operating_points
    assert np.isnan(points.sensitivity.estimate[0, 0, 0])
    assert points.specificity.estimate[0, 0, 0] == 1
    assert points.specificity.confidence_interval is None
