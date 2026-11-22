import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_prediction_accuracy import dynamic_brier
from biomed_parity.joint_prediction_decisions import dynamic_decision_curve


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "joint_prediction_decisions"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["cases"]
MODES = ("model-based", "IPCW")


def _curve(case, weighting, convention):
    return dynamic_decision_curve(
        case["time"], case["event"], case["risks"], case["landmark"], case["horizon"],
        case["thresholds"], entry=case.get("entry"), censoring=weighting,
        censored_risks=case["censored_risks"], convention=convention, beta_shape=case["beta_shape"],
    )


def _check(case, expected, weighting, convention):
    result = _curve(case, weighting, convention)
    shift = 1e-6 if convention == "jmbayes2" else 0
    assert result.landmark == case["landmark"] + shift
    assert result.horizon == case["horizon"] + shift
    assert result.n_events == expected["n_events"]
    assert result.n_censored == expected["n_censored"]
    np.testing.assert_array_equal(result.included, expected["included"])
    np.testing.assert_array_equal(result.thresholds, case["thresholds"])
    np.testing.assert_allclose(result.case_weights, expected["case_weights"], atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.control_weights, expected["control_weights"], atol=2e-14, rtol=0)

    prevalence = result.case_weights.sum() / result.included.sum()
    for rule in ("model", "treat_all", "treat_none"):
        estimate = getattr(result, rule)
        for name in ("net_benefit", "expected_cost", "weighted_expected_cost"):
            np.testing.assert_allclose(getattr(estimate, name), expected[rule][name], atol=2e-11, rtol=2e-12)
        np.testing.assert_allclose(
            estimate.expected_cost, (1 - result.thresholds) * (prevalence - estimate.net_benefit),
            atol=2e-14, rtol=1e-14,
        )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("convention", ["standard", "jmbayes2"])
def test_decision_curve_against_r_snapshot(case, mode, convention):
    _check(case, EXPECTED[case["id"]][convention][mode], mode, convention)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_dynamic_decision_curves():
    environment = os.environ.copy()
    reference = environment.get("BIOMED_JMBAYES2_REFERENCE_LIB")
    if reference:
        environment["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, environment.get("R_LIBS_USER"))))
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90, env=environment,
    )
    parsed = json.loads(output.stdout)
    if reference:
        assert parsed["versions"]["JMbayes2"]
    for case in CASES:
        for convention, modes in parsed["cases"][case["id"]].items():
            if modes is not None:
                for weighting, expected in modes.items():
                    _check(case, expected, weighting, convention)


@pytest.mark.parametrize("mode", MODES)
def test_uniform_threshold_average_is_half_brier(mode):
    case = CASES[1]
    result = _curve(case, mode, "standard")
    brier = dynamic_brier(
        case["time"], case["event"], case["risks"], case["landmark"], case["horizon"],
        entry=case["entry"], censoring=mode, censored_risks=case["censored_risks"],
    )
    assert result.model.weighted_expected_cost == pytest.approx(brier.score / 2, abs=2e-16, rel=0)


def test_threshold_ties_are_untreated_and_counts_use_included_rows():
    result = dynamic_decision_curve(
        [1.2, 1.4, 3, 0.8], [1, 1, 0, 1], [0.5, 0.6, 0.5, np.nan], 1.0, 2.0, 0.5,
    )
    np.testing.assert_array_equal(result.model.true_positives, [1.])
    np.testing.assert_array_equal(result.model.false_positives, [0.])
    np.testing.assert_array_equal(result.model.false_negatives, [1.])
    np.testing.assert_array_equal(result.included, [True, True, True, False])
    assert result.model.net_benefit[0] == 1 / 3
    assert result.model.expected_cost[0] == 1 / 6
    assert result.model.weighted_expected_cost is None


def test_no_observed_cases_supported_in_standard_curve():
    result = dynamic_decision_curve([1.2, 3, 4], [0, 1, 0], [0.2, 0.4, 0.1], 1, 2, 0.3,
                                    censored_risks=[0.4, np.nan, np.nan])
    assert result.n_events == 0
    np.testing.assert_allclose(result.model.expected_cost, [0.58 / 3], rtol=0, atol=2e-17)
    with pytest.raises(ValueError, match="requires an observed event"):
        dynamic_decision_curve([3, 4], [1, 0], [0.2, 0.4], 1, 2, 0.3, convention="jmbayes2")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"thresholds": [0.0, 0.5]}, "strictly between"),
        ({"thresholds": [1.0]}, "strictly between"),
        ({"thresholds": []}, "nonempty"),
        ({"beta_shape": [0, 1]}, "two positive"),
        ({"beta_shape": [0.5, 1, 3]}, "two positive"),
        ({"censored_risks": [np.nan, 0.3, 0.9]}, "finite probabilities"),
        ({"censored_risks": None}, "required for subjects censored"),
    ],
)
def test_invalid_inputs(options, message):
    inputs = dict(time=[1.2, 1.3, 3], event=[0, 1, 0], risks=[0.4, 0.5, 0.2], landmark=1,
                  horizon=2, thresholds=[0.2, 0.4], censored_risks=[0.25, np.nan, np.nan])
    inputs.update(options)
    with pytest.raises(ValueError, match=message):
        dynamic_decision_curve(**inputs)
