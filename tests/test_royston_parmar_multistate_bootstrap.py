import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from biomed_parity import royston_parmar_multistate_bootstrap as multistate_bootstrap
from biomed_parity.royston_parmar_multistate_bootstrap import bootstrap_royston_parmar_multistate
from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario


VALIDATION = Path(__file__).resolve().parents[1] / "validation"
REFERENCE = VALIDATION / "royston_parmar_multistate_bootstrap"


def _check_reference(reference):
    cases = json.loads((VALIDATION / "royston_parmar_multistate" / "expected.json").read_text())["cases"]
    case = next(case for case in cases if case["id"] == reference["case_id"])
    models, profiles, draws = {}, {}, {}
    for edge, samples in zip(case["transitions"], reference["coefficient_draws"], strict=True):
        key = (edge["from"], edge["to"])
        models[key] = RoystonParmarFit(
            gamma=np.asarray(edge["gamma"]), coefficients=np.asarray(edge["coefficients"]),
            ancillary_coefficients={int(j): np.asarray(values) for j, values in edge["ancillary_coefficients"].items()},
            covariance=np.asarray(edge["covariance"]), knots=np.asarray(edge["knots"]),
            scale=edge["scale"], timescale=edge["timescale"], log_likelihood=np.nan, n_observations=0,
        )
        profiles[key] = RoystonParmarScenario(
            design=edge["design"], ancillary={int(j): values for j, values in edge["ancillary"].items()},
        )
        draws[key] = np.asarray(samples)
    for landmark in reference["landmarks"]:
        result = bootstrap_royston_parmar_multistate(
            case["states"], models, landmark["times"], entry=landmark["entry"], profiles=profiles,
            coefficient_draws=draws, confidence_level=reference["confidence_level"],
        )
        assert_array_equal(result.valid_draws, [True] * 5)
        for edge, values in result.coefficient_draws.items():
            assert_array_equal(values, draws[edge])
        assert_allclose(result.point.transition_probabilities, result.transition_probability_draws[2], atol=2e-12)
        assert_allclose(result.point.time_in_state, result.time_in_state_draws[2], atol=2e-12)
        for measure in ("transition_probability", "time_in_state"):
            expected = landmark[measure]
            interval = np.stack((expected["lower"], expected["upper"]), axis=-1)
            assert_allclose(getattr(result, f"{measure}_draws"), landmark[f"{measure}_draws"], atol=2e-8, rtol=0)
            assert_allclose(getattr(result, f"{measure}_standard_error"), expected["standard_error"], atol=2e-8, rtol=0)
            assert_allclose(getattr(result, f"{measure}_intervals"), interval, atol=2e-8, rtol=0)
        assert landmark["public_probability_draw_gap"] < 2e-8
        assert landmark["public_time_in_state_draw_gap"] < 2e-8
        direct_intervals = landmark["entry"] == 0 or reference["flexsurv_version"] != "2.3.2"
        if direct_intervals:
            assert landmark["public_probability_ci_gap"] < 2e-8
            assert landmark["public_raw_time_in_state_ci_gap"] < 2e-8
        if landmark["entry"] > 0:
            assert landmark["raw_time_in_state_interval_gap"] > 0.1
        else:
            assert landmark["raw_time_in_state_interval_gap"] < 2e-8


def test_fixed_correlated_multistate_bootstrap_matches_r():
    _check_reference(json.loads((REFERENCE / "expected.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_r_multistate_bootstrap():
    env = os.environ.copy()
    newer = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if newer:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (newer, env.get("R_LIBS_USER"))))
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90, env=env,
    )
    _check_reference(json.loads(run.stdout))


def _exponential(rate, covariance=None):
    return RoystonParmarFit(
        np.array([np.log(rate), 1.0]), np.empty(0), {}, covariance,
        np.array([-3.0, 3.0]), "hazard", "log", np.nan, 0,
    )


def test_invalid_draws_retain_alignment_and_valid_draws_supply_uncertainty():
    models = {(0, 1): _exponential(.2), (1, 0): _exponential(.5)}
    samples = {(0, 1): [[np.log(.2), 1], [np.log(.3), -.3]],
               (1, 0): [[np.log(.5), 1], [np.log(.4), 1]]}
    result = bootstrap_royston_parmar_multistate(
        ["first", "second"], models, [3, 1.5, 1, 3], entry=1, coefficient_draws=samples,
    )
    assert_array_equal(result.point.times, [3, 1.5, 1, 3])
    assert_array_equal(result.valid_draws, [True, False])
    assert np.isnan(result.transition_probability_draws[1]).all()
    assert np.isnan(result.time_in_state_draws[1]).all()
    assert np.isnan(result.transition_probability_standard_error).all()
    assert np.isnan(result.time_in_state_standard_error).all()
    for measure in ("transition_probability", "time_in_state"):
        expected = getattr(result, f"{measure}_draws")[0]
        intervals = getattr(result, f"{measure}_intervals")
        assert_allclose(intervals[..., 0], expected)
        assert_allclose(intervals[..., 1], expected)
        assert_array_equal(expected[0], expected[-1])
    with pytest.raises(ValueError, match="no coefficient draw yielded"):
        bootstrap_royston_parmar_multistate(
            ["first", "second"], models, [3], coefficient_draws={edge: values[1:] for edge, values in samples.items()},
        )


def test_generated_coefficient_draws_are_repeatable_and_independent_between_edges():
    fit = _exponential(.3, np.diag([.01, 0]))
    models = {(0, 1): fit, (1, 0): fit}
    options = dict(n_resamples=4, seed=221)
    first = bootstrap_royston_parmar_multistate(["first", "second"], models, [1.5], **options)
    second = bootstrap_royston_parmar_multistate(["first", "second"], models, [1.5], **options)
    for edge, values in first.coefficient_draws.items():
        assert_array_equal(values, second.coefficient_draws[edge])
    assert not np.array_equal(first.coefficient_draws[(0, 1)], first.coefficient_draws[(1, 0)])
    assert_allclose(first.transition_probability_draws, second.transition_probability_draws, atol=1e-13, rtol=0)
    assert_allclose(first.transition_probability_standard_error, first.transition_probability_draws.std(axis=0, ddof=1))


def test_singular_radau_factorization_invalidates_only_that_draw(monkeypatch):
    edge = (0, 1)
    predict = multistate_bootstrap.predict_royston_parmar_multistate

    def predict_raising_for_one_draw(states, models, times, **options):
        if models[edge].gamma[0] == 60:
            raise RuntimeError("Factor is exactly singular")
        return predict(states, models, times, **options)

    monkeypatch.setattr(multistate_bootstrap, "predict_royston_parmar_multistate", predict_raising_for_one_draw)
    result = bootstrap_royston_parmar_multistate(
        ["first", "second"], {edge: _exponential(.3)}, [1.],
        coefficient_draws={edge: [[60, 1], [np.log(.3), 1]]},
    )
    assert_array_equal(result.valid_draws, [False, True])
    assert np.isnan(result.transition_probability_draws[0]).all()
    assert np.isnan(result.time_in_state_draws[0]).all()


def test_empty_graph_has_deterministic_intervals():
    result = bootstrap_royston_parmar_multistate(["one", "two"], {}, [0, 2], n_resamples=2)
    assert result.coefficient_draws == {}
    assert_array_equal(result.valid_draws, [True, True])
    assert_array_equal(result.transition_probability_standard_error, np.zeros((2, 2, 2)))
    assert_array_equal(result.time_in_state_intervals[..., 0], result.point.time_in_state)
    assert_array_equal(result.time_in_state_intervals[..., 1], result.point.time_in_state)


@pytest.mark.parametrize(("options", "message"), [
    ({"coefficient_draws": {}}, "each modeled transition"),
    ({"coefficient_draws": {(0, 1): None, (1, 0): [[0, 1]]}}, "each modeled transition"),
    ({"coefficient_draws": {(0, 1): [[0, 1]], (1, 0): [[0, 1], [0, 1]]}}, "same number of rows"),
    ({"coefficient_draws": {(0, 1): [[0, 1]], (1, 0): [[0, 1]]}, "seed": 42}, "apply when"),
    ({"n_resamples": 0}, "positive integer"),
    ({"confidence_level": 1.0}, "strictly between"),
])
def test_multistate_bootstrap_rejects_misaligned_draw_controls(options, message):
    models = {(0, 1): _exponential(.3), (1, 0): _exponential(.2)}
    with pytest.raises(ValueError, match=message):
        bootstrap_royston_parmar_multistate(["first", "second"], models, [1], **options)
