import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm

from biomed_parity.royston_parmar_multistate import predict_royston_parmar_multistate
from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_multistate"


def _verify(case):
    models, profiles = {}, {}
    for spec in case["transitions"]:
        edge = (spec["from"], spec["to"])
        models[edge] = RoystonParmarFit(
            gamma=np.asarray(spec["gamma"], dtype=float), knots=np.asarray(spec["knots"], dtype=float),
            coefficients=np.asarray(spec["coefficients"], dtype=float),
            ancillary_coefficients={int(j): np.asarray(x, dtype=float) for j, x in spec["ancillary_coefficients"].items()},
            covariance=np.asarray(spec["covariance"], dtype=float), scale=spec["scale"], timescale=spec["timescale"],
            log_likelihood=np.nan, n_observations=0,
        )
        profiles[edge] = RoystonParmarScenario(
            design=spec["design"], ancillary={int(j): x for j, x in spec["ancillary"].items()},
        )
    for landmark in case["landmarks"]:
        fit = predict_royston_parmar_multistate(case["states"], models, landmark["times"],
                                               entry=landmark["entry"], profiles=profiles)
        np.testing.assert_allclose(fit.transition_probabilities, landmark["transition_probabilities"],
                                   atol=2e-8, rtol=0)
        np.testing.assert_allclose(fit.time_in_state, landmark["time_in_state"], atol=2e-8, rtol=0)
        if landmark["public_probabilities"] is not None:
            np.testing.assert_allclose(fit.transition_probabilities, landmark["public_probabilities"],
                                       atol=2e-8, rtol=0)
        if landmark["public_time_in_state"] is not None:
            np.testing.assert_allclose(fit.time_in_state, landmark["public_time_in_state"], atol=2e-8, rtol=0)


def test_public_flexsurv_and_independent_fixed_multistate():
    for case in json.loads((REFERENCE / "expected.json").read_text())["cases"]:
        _verify(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_r_multistate():
    ref = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                         capture_output=True, check=True, text=True)
    for case in json.loads(ref.stdout)["cases"]:
        _verify(case)


def _weibull(rate, shape=1.0):
    return RoystonParmarFit(
        gamma=np.array([np.log(rate), shape]), coefficients=np.empty(0), ancillary_coefficients={},
        covariance=None, knots=np.array([-3., 3.]), scale="hazard", timescale="log",
        log_likelihood=np.nan, n_observations=0,
    )


@pytest.mark.parametrize("shape,entry", [(1.0, .75), (.17, 0.0), (.17, .75)])
def test_reversible_shared_power_generator(shape, entry):
    states = ("healthy", "ill", "dead", "other")
    rates = np.array([[-.48, .33, .15, 0], [.26, -.44, .18, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    models = {(i, j): _weibull(rate, shape) for (i, j), rate in np.ndenumerate(rates) if rate > 0}
    times = np.array([3.2, entry, max(entry, .001), 3.2, 1.35, 7.91])
    result = predict_royston_parmar_multistate(states, models, times, entry=entry)

    def reference(t):
        return expm(rates * (t**shape - entry**shape))

    np.testing.assert_array_equal(times, result.times)
    assert result.states == states
    np.testing.assert_allclose(result.transition_probabilities, [reference(t) for t in times], atol=8e-10, rtol=0)
    dwell = [quad_vec(reference, entry, t, epsabs=1e-11, epsrel=1e-11)[0] for t in times]
    np.testing.assert_allclose(result.time_in_state, dwell, atol=8e-10, rtol=0)
    np.testing.assert_allclose(result.transition_probabilities.sum(axis=2), 1., atol=4e-16)
    np.testing.assert_allclose(result.time_in_state.sum(axis=2), np.broadcast_to((times-entry)[:, None], (len(times), 4)))
    assert np.all(result.transition_probabilities[:, 1, 0] >= 0)


def test_empty_graph_and_bad_inputs():
    result = predict_royston_parmar_multistate(["excluded"], {}, [3, 2, 5], entry=2)
    np.testing.assert_array_equal(result.transition_probabilities[:, 0, 0], 1.)
    np.testing.assert_array_equal(result.time_in_state[:, 0, 0], [1, 0, 3])
    with pytest.raises(ValueError, match="distinct"):
        predict_royston_parmar_multistate(["same"], {(0, 0): _weibull(1.)}, [1])
    with pytest.raises(ValueError, match="at or after"):
        predict_royston_parmar_multistate(["same"], {}, [1], entry=2)
    with pytest.raises(ValueError, match="nonnegative intensity"):
        predict_royston_parmar_multistate(["a", "b"], {(0, 1): _weibull(1., -1.)}, [1.])


def test_adjacent_physical_times_can_share_transformed_coordinate():
    times = np.array([1., np.nextafter(1., 2.)])
    result = predict_royston_parmar_multistate(["a", "b"], {(0, 1): _weibull(1., .17)}, times)
    np.testing.assert_array_equal(result.times, times)
    np.testing.assert_allclose(result.transition_probabilities[:, 0, 0], np.exp(-times**.17), atol=2e-10, rtol=0)
    np.testing.assert_allclose(result.time_in_state[:, 1, 1], times, atol=0, rtol=0)


def test_short_residence_time_over_long_horizon():
    rate = 1e6
    result = predict_royston_parmar_multistate(["a", "b"], {(0, 1): _weibull(rate)}, [1.])
    np.testing.assert_allclose(result.transition_probabilities[0, 0], [0., 1.], atol=1e-11, rtol=0)
    np.testing.assert_allclose(result.time_in_state[0, 0], [1/rate, 1 - 1/rate], atol=1e-12, rtol=0)
