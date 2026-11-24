import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from biomed_parity.royston_parmar_prediction import predict_royston_parmar_profiles
from biomed_parity.royston_parmar_regression import RoystonParmarFit


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_prediction"
SETTINGS = json.loads((REFERENCE_DIR / "cases.json").read_text())
REFERENCE = json.loads((REFERENCE_DIR / "expected.json").read_text())


def _fit(case):
    estimates = np.asarray(case["coefficients"])
    return RoystonParmarFit(
        estimates[:3], estimates[3:4], {1: estimates[4:]}, np.asarray(case["covariance"]),
        np.asarray(SETTINGS["knots"]), case["id"], "log", case["log_likelihood"], case["n_observations"],
    )


def _check_case(case, version):
    fit = _fit(case)
    coefficient_draws = np.asarray(case["coefficient_draws"])
    confidence = SETTINGS["confidence_level"]
    tail = (1 - confidence) / 2
    for measure, expected in case["results"].items():
        is_quantile = measure == "quantile"
        grid = SETTINGS["probabilities"] if is_quantile else SETTINGS["times"]
        entry = np.asarray(SETTINGS["quantile_entries"])[:, None] if is_quantile else SETTINGS["entries"]
        prediction = predict_royston_parmar_profiles(
            fit, grid, measure=measure, design=np.asarray(SETTINGS["design"])[:, None],
            ancillary={1: np.asarray(SETTINGS["ancillary"])[:, None]}, entry=entry,
            confidence_level=confidence, coefficient_draws=coefficient_draws,
        )
        draws = np.asarray(expected["draws"])
        assert prediction.measure == measure
        assert_array_equal(prediction.evaluation, np.broadcast_to(grid, prediction.estimate.shape))
        assert_array_equal(prediction.entry, np.broadcast_to(entry, prediction.estimate.shape))
        assert_array_equal(prediction.coefficient_draws, coefficient_draws)
        assert_array_equal(prediction.valid_draws, np.ones(draws.shape[:2], dtype=bool))
        assert_allclose(prediction.estimate, expected["point"], rtol=2e-10, atol=2e-10)
        assert_allclose(prediction.draws, draws, rtol=2e-10, atol=2e-10)
        assert_allclose(prediction.standard_error, draws.std(axis=0, ddof=1), rtol=2e-10, atol=2e-10)
        assert_allclose(prediction.confidence_intervals,
                        np.moveaxis(np.quantile(draws, (tail, 1 - tail), axis=0), 0, -1),
                        rtol=2e-10, atol=2e-10)
        tolerance = 5e-7 if measure == "rmst" else 2e-9
        assert max(expected["summary_gap"], expected["predict_gap"]) < tolerance
        if measure == "hazard" and version == "2.3.2":
            assert expected["legacy_hazard_gap"] > 0.01
        else:
            assert expected["legacy_hazard_gap"] == 0


@pytest.mark.parametrize("case", REFERENCE["cases"], ids=lambda case: case["id"])
def test_individual_conditional_prediction_with_r_coefficient_draws(case):
    _check_case(case, REFERENCE["flexsurv_version"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_individual_conditional_prediction_live_flexsurv():
    env = os.environ.copy()
    newer = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if newer:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (newer, env.get("R_LIBS_USER"))))
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90, env=env,
    )
    reference = json.loads(run.stdout)
    for case in reference["cases"]:
        _check_case(case, reference["flexsurv_version"])


def _exponential(*, slope_covariate=False, relative=False):
    ancillary = {1: np.array([0.0])} if slope_covariate else {}
    count = 2 + len(ancillary)
    return RoystonParmarFit(
        np.array([0.0, 1.0]), np.empty(0), ancillary, np.zeros((count, count)),
        np.array([-1.0, 2.0]), "hazard", "log", 0.0, 0, relative,
    )


def test_far_delayed_entry_remains_stable_after_unconditional_survival_underflows():
    fit = _exponential(relative=True)
    times = [1000.02, 999.0, 1000.0, 1000.01, 1000.02]
    elapsed = np.maximum(np.asarray(times) - 1000, 0)
    expected = {
        "survival": np.exp(-elapsed), "hazard": [1, 0, 1, 1, 1],
        "cumhaz": elapsed, "rmst": -np.expm1(-elapsed),
    }
    for measure, values in expected.items():
        result = predict_royston_parmar_profiles(fit, times, measure=measure, entry=1000)
        assert_allclose(result.estimate, [values], atol=3e-12, rtol=0)
        assert result.draws is result.confidence_intervals is None
    probabilities = [.9, .05, .5]
    quantile = predict_royston_parmar_profiles(fit, probabilities, measure="quantile", entry=1000)
    assert_allclose(quantile.estimate, [1000 - np.log1p(-np.asarray(probabilities))], atol=3e-12, rtol=0)


def test_paired_entries_and_profile_specific_invalid_draws():
    fit = _exponential(slope_covariate=True)
    result = predict_royston_parmar_profiles(
        fit, [2, 4], ancillary={1: [[0], [2]]}, entry=[1, 2.5], cross=False,
        confidence_level=.9, coefficient_draws=[[0, 1, 0], [0, 1, -2], [0, 1, -np.finfo(float).max]],
    )
    assert_array_equal(result.evaluation, [[2], [4]])
    assert_array_equal(result.entry, [[1], [2.5]])
    assert_allclose(result.estimate, np.exp([[-1], [-1.5]]))
    assert_array_equal(result.valid_draws, [[True, True], [True, False], [True, False]])
    assert np.isnan(result.draws[1:, 1]).all()
    assert_allclose(result.standard_error[0], [0])
    assert np.isnan(result.standard_error[1, 0])
    assert_allclose(result.confidence_intervals[..., 0], result.estimate)
    assert_allclose(result.confidence_intervals[..., 1], result.estimate)


def test_generated_intervals_reuse_asymptotic_draws():
    fit = _exponential()
    result = predict_royston_parmar_profiles(fit, [0, 3], confidence_level=.95, n_resamples=3, seed=8)
    assert_array_equal(result.coefficient_draws, np.tile(fit.gamma, (3, 1)))
    assert_allclose(result.draws, np.tile(result.estimate, (3, 1, 1)))
    assert_allclose(result.standard_error, [[0, 0]])
    assert_allclose(result.confidence_intervals[..., 0], result.estimate)
    assert_allclose(result.confidence_intervals[..., 1], result.estimate)


@pytest.mark.parametrize(("evaluation", "options", "message"), [
    ([0, 1], {"measure": "quantile"}, "strictly between zero and one"),
    ([1], {"entry": [1, 2]}, "entry must broadcast"),
    ([1], {"entry": -1}, "finite and nonnegative"),
    ([1, 2], {"cross": False}, "one evaluation per profile"),
    ([1], {"n_resamples": 2}, "require a confidence_level"),
    ([1], {"confidence_level": True}, "confidence_level must lie"),
])
def test_prediction_input_contract(evaluation, options, message):
    with pytest.raises(ValueError, match=message):
        predict_royston_parmar_profiles(_exponential(), evaluation, **options)
