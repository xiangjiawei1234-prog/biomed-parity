import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.joint_prediction_epce import dynamic_epce


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "joint_prediction_epce"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["cases"]
COMPATIBILITY_CASES = [case for case in CASES if EXPECTED[case["id"]]["jmbayes2"] is not None]


def _assert_cohort(result, expected):
    assert result.n_events == expected["n_events"]
    assert result.n_censored == expected["n_censored"]
    np.testing.assert_array_equal(result.included, expected["included"])
    np.testing.assert_allclose(
        result.evaluation_times, np.where(expected["included"], expected["times"], np.nan), rtol=0, atol=2e-15,
    )


def _check(case, expected, convention):
    time, rate = np.asarray(case["time"]), np.asarray(case["rate"])
    shift = 1e-6 if convention == "jmbayes2" else 0
    distance = np.minimum(time, case["horizon"] + shift) - case["landmark"] - shift
    observed = (time, case["event"], -rate * np.maximum(distance, 0), case["landmark"], case["horizon"])
    options = dict(entry=case.get("entry"), convention=convention)
    if convention == "standard":
        result = dynamic_epce(*observed, **options, event_hazard=rate)
        _assert_cohort(result, expected)
        np.testing.assert_allclose(result.loss_contributions, expected["losses"], rtol=0, atol=1e-14)
        assert result.score == pytest.approx(expected["score"], rel=0, abs=1e-14)

    for eps, score in zip(case["eps"], expected["difference_scores"], strict=True):
        result = dynamic_epce(*observed, **options, short_event_risks=-np.expm1(-rate * eps), eps=eps)
        _assert_cohort(result, expected)
        assert result.score == pytest.approx(score, rel=0, abs=1e-12)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_standard_epce_against_exponential_density(case):
    _check(case, EXPECTED[case["id"]]["standard"], "standard")


@pytest.mark.parametrize("case", COMPATIBILITY_CASES, ids=lambda case: case["id"])
def test_epce_against_jmbayes2_snapshot(case):
    _check(case, EXPECTED[case["id"]]["jmbayes2"], "jmbayes2")


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_epce():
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
        for convention, expected in parsed["cases"][case["id"]].items():
            if expected is not None:
                _check(case, expected, convention)


def test_log_survival_underflow_does_not_lose_finite_density_information():
    result = dynamic_epce([1.2, 1.3, 3], [0, 1, 0], [-1e3, -2e3, -3e3], 1, 2,
                          event_hazard=[np.nan, 0.5, np.nan])
    np.testing.assert_allclose(result.loss_contributions, [1e3, 2e3 - np.log(0.5), 3e3])
    assert np.isfinite(result.score)
    assert np.isfinite(dynamic_epce([3, 4], [0, 1], [-1e308, -1e308], 1, 2, event_hazard=[0, 0]).score)


@pytest.mark.parametrize("hazard", [{"event_hazard": [np.nan, 0.0]}, {"short_event_risks": [np.nan, 0.0]}])
def test_impossible_observed_event_has_infinite_loss(hazard):
    result = dynamic_epce([1.2, 1.7], [0, 1], [-0.1, -0.3], 1, 2, **hazard)
    np.testing.assert_array_equal(result.loss_contributions, [0.1, np.inf])
    assert np.isposinf(result.score)


def test_undefined_short_risk_for_nonevent_rows_does_not_enter_score():
    result = dynamic_epce([1.2, 1.7, 3], [0, 1, 0], [-0.1, -0.3, -1.0], 1, 2,
                          short_event_risks=[0, 0.2, np.nan], eps=0.05)
    assert result.score == pytest.approx((1.4 - np.log(4)) / 3)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"event_hazard": None}, "exactly one"),
        ({"short_event_risks": [0.5, 0.2]}, "exactly one"),
        ({"event_hazard": [0]}, "one real value per subject"),
        ({"event_hazard": [0.2, -0.1]}, "finite and nonnegative"),
        ({"log_survival": [-0.2, 1]}, "nonpositive"),
        ({"log_survival": [np.nan, -1]}, "nonpositive"),
        ({"event_hazard": None, "short_event_risks": [0.0, 0.2], "eps": 0}, "positive finite"),
    ],
)
def test_epce_rejects_invalid_likelihood_inputs(options, message):
    inputs = dict(time=[1.2, 1.5], event=[0, 1], log_survival=[-0.2, -0.3], landmark=1,
                  horizon=2, event_hazard=[np.nan, 0.5])
    inputs.update(options)
    with pytest.raises(ValueError, match=message):
        dynamic_epce(**inputs)
