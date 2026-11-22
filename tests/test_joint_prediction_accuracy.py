import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_prediction_accuracy import dynamic_brier, dynamic_roc


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "joint_prediction_accuracy"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
MODES = ("model-based", "IPCW")
CONVENTIONS = ("standard", "jmbayes2")


def _compare(case, reference, weighting, convention):
    observed = [case[key] for key in ("time", "event", "risks", "landmark", "horizon")]
    options = dict(entry=case.get("entry"), censoring=weighting, convention=convention,
                   censored_risks=case.get("censored_risks"))
    roc = dynamic_roc(*observed, **options, risk_draws=case["risk_draws"])
    brier = dynamic_brier(*observed, **options, midpoint_risks=case["midpoint_risks"],
                          midpoint_censored_risks=case.get("midpoint_censored_risks"))
    assert roc.landmark == brier.landmark == case["landmark"] + (1e-6 if convention == "jmbayes2" else 0)
    assert roc.horizon == brier.horizon == case["horizon"] + (1e-6 if convention == "jmbayes2" else 0)
    np.testing.assert_array_equal(roc.survival_thresholds, np.linspace(0, 1, 1001))
    for name in ("auc", "grid_auc", "youden_threshold", "f1_threshold"):
        assert getattr(roc, name) == pytest.approx(reference[name], abs=3e-15, rel=0), name
    for name, value in (("brier", brier.score), ("midpoint", brier.midpoint_score),
                        ("integrated", brier.integrated_score)):
        assert value == pytest.approx(reference[name], abs=3e-15, rel=0), name
    assert brier.n_events == reference["n_events"]
    assert brier.n_censored == reference["n_censored"]
    if convention == "standard":
        np.testing.assert_array_equal(roc.included, reference["included"])
        np.testing.assert_allclose(roc.case_weights, reference["case_weights"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(roc.control_weights, reference["control_weights"], atol=1e-13, rtol=0)
        np.testing.assert_allclose(brier.loss_contributions, reference["losses"], atol=1e-13, rtol=0)
    else:
        assert brier.included.sum() == reference["nr"]

    indices = np.searchsorted(reference["curves"]["index"], np.arange(1001), side="right") - 1
    expected_curve = np.asarray(reference["curves"]["values"])[indices]
    actual = np.column_stack((
        roc.true_positive_rate, roc.false_positive_rate, roc.true_positives, roc.false_positives,
        roc.false_negatives, roc.true_negatives, roc.draw_true_positive_rate.T, roc.draw_false_positive_rate.T,
    ))
    np.testing.assert_allclose(actual, expected_curve, atol=1e-13, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda x: x["id"])
@pytest.mark.parametrize("convention", CONVENTIONS)
@pytest.mark.parametrize("weighting", MODES)
def test_prediction_accuracy_against_r_snapshot(case, weighting, convention):
    _compare(case, EXPECTED["cases"][case["id"]][convention][weighting], weighting, convention)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_landmark_accuracy():
    env = os.environ.copy()
    reference = env.get("BIOMED_JMBAYES2_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, env=env, timeout=120,
    )
    output = json.loads(result.stdout)
    if reference:
        assert output["versions"]["JMbayes2"]
    for case in CASES:
        for convention, modes in output["cases"][case["id"]].items():
            if modes is not None:
                for weighting, values in modes.items():
                    _compare(case, values, weighting, convention)


def test_exact_auc_preserves_subgrid_order_and_half_ties():
    risks = [0.50011, 0.5, 0.50009, 0.5]
    result = dynamic_roc([1, 1, 3, 3], [1, 1, 0, 0], risks, 0, 2)
    assert result.auc == 0.625
    assert result.grid_auc == 0.5


def test_subsample_risk_set_and_undefined_controls():
    time = [1.0, 1.3, 1.5, 3.0]
    event = [1, 1, 1, 0]
    entry = [0.0, 1.0, 1.4, 1.2]
    risk = [np.nan, 0.6, np.nan, np.nan]
    roc = dynamic_roc(time, event, risk, 1.0, 2.0, entry=entry)
    brier = dynamic_brier(time, event, risk, 1.0, 2.0, entry=entry)
    np.testing.assert_array_equal(roc.included, [False, True, False, False])
    np.testing.assert_array_equal(roc.case_weights, [0., 1., 0., 0.])
    assert np.isnan(roc.auc)
    assert np.isnan(roc.false_positive_rate).all()
    assert np.isnan(roc.youden_threshold)
    assert brier.score == pytest.approx(0.16)


def test_no_observed_event_supported_for_point_errors():
    assert dynamic_brier([3, 4], [0, 1], [0.2, 0.3], 1, 2, censoring="IPCW").score == pytest.approx(0.065)
    with pytest.raises(ValueError, match="requires an observed event"):
        dynamic_brier([3, 4], [0, 1], [0.2, 0.3], 1, 2, censoring="IPCW", convention="jmbayes2")


def test_ipcw_rejects_censoring_positivity_failure_for_brier():
    with pytest.raises(ValueError, match="must be positive"):
        dynamic_brier([1.2, 1.4], [1, 0], [0.6, 0.3], 1, 2, censoring="IPCW")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"censoring": 2}, "censoring"),
        ({"horizon": 1}, "landmark"),
        ({"risks": [0.4, np.nan, 0.3]}, "finite probabilities"),
        ({"censored_risks": None}, "required for subjects censored"),
        ({"risk_draws": [[0.4], [0.8]]}, "each draw"),
        ({"entry": [1, 1, 3.5]}, "at or before"),
        ({"convention": "unknown"}, "convention"),
    ],
)
def test_invalid_inputs(options, message):
    inputs = dict(time=[1.2, 1.3, 3], event=[0, 1, 0], risks=[0.4, 0.5, 0.2], landmark=1,
                  horizon=2, censored_risks=[0.25, np.nan, np.nan])
    inputs.update(options)
    with pytest.raises(ValueError, match=message):
        dynamic_roc(**inputs)
