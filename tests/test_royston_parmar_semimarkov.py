import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_semimarkov import simulate_royston_parmar_semimarkov


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_semimarkov"
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _model(gamma, knots, scale="hazard", timescale="log"):
    return RoystonParmarFit(np.asarray(gamma), np.empty(0), {}, None, np.asarray(knots), scale, timescale, 0., 0)


def _verify(case):
    states, times = case["states"], np.asarray(case["times"])
    models = {(e["source"], e["destination"]): _model(e["gamma"], e["knots"], e["scale"], e["timescale"])
              for e in case["edges"]}
    replay = case["replay"]
    fit = simulate_royston_parmar_semimarkov(states, models, times,
                                           initial_durations=replay["initial_durations"], uniforms=replay["uniforms"])
    np.testing.assert_allclose(fit.transition_probabilities, replay["occupancy"], atol=1e-14, rtol=0)
    np.testing.assert_allclose(fit.time_in_state, replay["time_in_state"], atol=2e-13, rtol=0)
    np.testing.assert_allclose(fit.transition_probabilities.sum(axis=2), 1., atol=4e-16, rtol=0)
    np.testing.assert_allclose(fit.time_in_state.sum(axis=2), np.broadcast_to(times[:, None], (len(times), len(states))),
                               atol=2e-14, rtol=0)
    if case["public"] is None:
        return
    fit = simulate_royston_parmar_semimarkov(states, models, times, n_paths=20_000, seed=98)
    for reference in (case["public"], case["analytic"]):
        if reference is None:
            continue
        assert np.max(np.abs(fit.transition_probabilities - reference["occupancy"])) < .028
        difference = np.abs(fit.time_in_state - reference["time_in_state"])
        assert (difference <= .028 * times[:, None, None]).all()


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_semimarkov_against_recorded_r(case):
    _verify(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_r_semimarkov():
    env = os.environ.copy()
    if library := env.get("BIOMED_FLEXSURV_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [library, env.get("R_LIBS_USER")]))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, text=True, capture_output=True, check=True, timeout=60)
    for case in json.loads(result.stdout)["cases"]:
        _verify(case)


def test_monte_carlo_errors_and_unsorted_repeated_times():
    models = {(0, 1): _model([0., 1.], [-2., 2.])}
    result = simulate_royston_parmar_semimarkov(["a", "b"], models, [1., 0., 1.], uniforms=[[[.2]], [[.8]]])
    duration = -np.log1p(-.2)
    np.testing.assert_array_equal(result.times, [1., 0., 1.])
    np.testing.assert_array_equal(result.transition_probabilities[:, 0, 0], [.5, 1., .5])
    np.testing.assert_array_equal(result.probability_monte_carlo_error[:, 0, 0], [.5, 0., .5])
    np.testing.assert_allclose(result.time_in_state[:, 0, 0], [(1 + duration)/2, 0., (1 + duration)/2])
    np.testing.assert_allclose(result.time_monte_carlo_error[:, 0, 0], [(1 - duration)/2, 0., (1 - duration)/2])


def test_replayed_uniforms_cannot_silently_truncate_a_path():
    fit = _model([0., 1.], [-2., 2.])
    with pytest.raises(ValueError, match="exhausted"):
        simulate_royston_parmar_semimarkov(["a", "b"], {(0, 1): fit, (1, 0): fit}, [3.],
                                          uniforms=[[[.1, .1]]])
    with pytest.raises(ValueError, match="strictly between"):
        simulate_royston_parmar_semimarkov(["a", "b"], {(0, 1): fit}, [3.], uniforms=[[[0.]]])
