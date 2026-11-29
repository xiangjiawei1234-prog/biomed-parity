import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_semimarkov import simulate_royston_parmar_semimarkov
from biomed_parity.royston_parmar_semimarkov_bootstrap import bootstrap_royston_parmar_semimarkov
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario


VALIDATION = Path(__file__).resolve().parents[1] / "validation"
REFERENCE = VALIDATION / "royston_parmar_semimarkov_bootstrap"
POINT_REFERENCE = VALIDATION / "royston_parmar_semimarkov" / "expected.json"
POINT_CASES = json.loads(POINT_REFERENCE.read_text())["cases"]
UNIFORMS = next(case for case in POINT_CASES if case["public"] is None)["replay"]["uniforms"]
FIELDS = {
    "occupancy": "transition_probabilities",
    "time_in_state": "time_in_state",
    "probability_monte_carlo_error": "probability_monte_carlo_error",
    "time_monte_carlo_error": "time_monte_carlo_error",
}
DRAW_FIELDS = dict(FIELDS, occupancy="transition_probability")


def _key(edge):
    return edge["source"], edge["destination"]


def _model(gamma, knots=(-4., 4.), scale="hazard", coefficients=(), ancillary=None, covariance=None):
    ancillary = {} if ancillary is None else {int(i): np.atleast_1d(v) for i, v in ancillary.items()}
    return RoystonParmarFit(np.asarray(gamma), np.atleast_1d(coefficients), ancillary, covariance,
                          np.asarray(knots), scale, "log", 0., 0)


def _verify_replay(ref):
    models = {_key(e): _model(e["gamma"], e["knots"], e["scale"], e.get("coefficients", ()),
                             e.get("ancillary_coefficients")) for e in ref["edges"]}
    profiles = {
        _key(e): RoystonParmarScenario(
            design=np.atleast_1d(e["design"]), ancillary={int(i): np.atleast_1d(v) for i, v in e["ancillary_profile"].items()},
        ) for e in ref["edges"] if "design" in e
    }
    draws = dict(zip(models, ref["coefficient_draws"], strict=True))
    options = dict(profiles=profiles, initial_durations=ref["initial_durations"], uniforms=UNIFORMS)
    result = bootstrap_royston_parmar_semimarkov(
        ref["states"], models, ref["times"], **options,
        coefficient_draws=draws, confidence_level=ref["confidence_level"],
    )
    point = simulate_royston_parmar_semimarkov(ref["states"], models, ref["times"], **options)
    np.testing.assert_array_equal(result.valid_draws, ref["valid_draws"])
    for key, value in result.coefficient_draws.items():
        np.testing.assert_array_equal(value, draws[key])
    for name, field in FIELDS.items():
        np.testing.assert_array_equal(getattr(result.point, field), getattr(point, field))
        numerical_tolerance = 3e-8 if name == "time_monte_carlo_error" else 2e-13
        np.testing.assert_allclose(getattr(result.point, field), ref["point"][name], atol=numerical_tolerance, rtol=0)
        expected = np.asarray([sample[name] for sample in ref["draws"]], dtype=float)
        np.testing.assert_allclose(getattr(result, DRAW_FIELDS[name] + "_draws"), expected,
                                   atol=numerical_tolerance, rtol=0, equal_nan=True)
        if name in ref["summaries"]:
            for measure, summary in ref["summaries"][name].items():
                np.testing.assert_allclose(getattr(result, DRAW_FIELDS[name] + "_" + measure), summary,
                                           atol=2e-13, rtol=0)


def _verify_public(ref):
    states = ["well", "ill", "dead"]
    models = {_key(edge): _model(edge["gamma"]) for edge in ref["edges"]}
    for name in ("occupancy", "time_in_state"):
        details = ref[name]
        draws = {edge: np.column_stack((values, np.ones_like(values)))
                 for edge, values in zip(models, details["coefficients"], strict=True)}
        result = bootstrap_royston_parmar_semimarkov(
            states, models, [ref["time"]], n_paths=ref["n_paths"],
            confidence_level=ref["confidence_level"], coefficient_draws=draws, seed=438,
        )
        assert result.valid_draws.all()
        # The endpoints are compared using the same parameter draws and independent paths.
        if name == "occupancy":
            assert np.max(np.abs(result.transition_probability_intervals - details["bounds"])) < .05
        else:
            assert np.max(np.abs(result.time_in_state_intervals[0, 0] - details["bounds"])) < .05 * ref["time"]


def test_semimarkov_bootstrap_against_recorded_r():
    fixture = json.loads((REFERENCE / "expected.json").read_text())
    _verify_replay(fixture["replay"])
    _verify_public(fixture["public"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_r_semimarkov_bootstrap():
    env = os.environ.copy()
    if library := env.get("BIOMED_FLEXSURV_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [library, env.get("R_LIBS_USER")]))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(POINT_REFERENCE)],
                            env=env, text=True, capture_output=True, check=True, timeout=60)
    fixture = json.loads(result.stdout)
    _verify_replay(fixture["replay"])
    _verify_public(fixture["public"])


def test_seeded_coefficients_do_not_depend_on_number_of_paths():
    models = {(0, 1): _model([0., 1.], covariance=np.diag([.2, 0.]))}

    def run(n_paths):
        return bootstrap_royston_parmar_semimarkov(["a", "b"], models, [.4, 1.], seed=173,
                                                   n_resamples=5, n_paths=n_paths)

    first, repeated, other_paths = run(62), run(62), run(80)
    for field in ("transition_probability_draws", "time_in_state_draws", "time_monte_carlo_error_draws"):
        np.testing.assert_array_equal(getattr(first, field), getattr(repeated, field))
    for other in (repeated, other_paths):
        np.testing.assert_array_equal(first.coefficient_draws[(0, 1)], other.coefficient_draws[(0, 1)])


def test_jump_depth_exhaustion_cannot_drop_valid_parameter_draws():
    models = {(0, 1): _model([-4., 1.]), (1, 0): _model([-4., 1.])}
    with pytest.raises(ValueError, match="exhausted"):
        bootstrap_royston_parmar_semimarkov(["a", "b"], models, [1.], uniforms=[[[.2, .2]]],
                                           coefficient_draws={edge: [[0., 1.]] for edge in models})


def test_all_invalid_and_misaligned_draws():
    models = {(0, 1): _model([-2., 1.]), (1, 0): _model([-2., 1.])}
    options = dict(n_paths=10, seed=7)
    with pytest.raises(ValueError, match="no coefficient draw"):
        bootstrap_royston_parmar_semimarkov(["a", "b"], models, [1.], **options,
                                           coefficient_draws={edge: [[-2., -.2]] for edge in models})
    with pytest.raises(ValueError, match="same number of rows"):
        bootstrap_royston_parmar_semimarkov(["a", "b"], models, [1.], **options,
                                           coefficient_draws={(0, 1): [[-2., 1.]], (1, 0): [[-2., 1.], [-2., 1.]]})


def test_single_valid_draw_and_one_simulation_path():
    model = {(0, 1): _model([-2., 1.])}
    result = bootstrap_royston_parmar_semimarkov(["a", "b"], model, [1.], uniforms=[[[.7]]],
                                               coefficient_draws={(0, 1): [[-2., 1.], [-2., -.2]]})
    np.testing.assert_array_equal(result.valid_draws, [True, False])
    assert np.isnan(result.probability_monte_carlo_error_draws).all()
    assert np.isnan(result.transition_probability_standard_error).all()
    np.testing.assert_array_equal(result.transition_probability_intervals[..., 0], result.transition_probability_draws[0])
    np.testing.assert_array_equal(result.transition_probability_intervals[..., 1], result.transition_probability_draws[0])
