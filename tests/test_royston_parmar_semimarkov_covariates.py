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


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_semimarkov_covariates"
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _ancillary(value):
    return {int(k): np.atleast_1d(v) for k, v in (value or {}).items()}


def _models(case):
    models, profiles, rates = {}, {}, {}
    for edge in case["edges"]:
        key = (edge["source"], edge["destination"])
        models[key] = RoystonParmarFit(np.asarray(edge["gamma"]), np.asarray(edge["coefficients"]),
                                     _ancillary(edge["ancillary_coefficients"]), None, np.asarray(edge["knots"]),
                                     edge["scale"], "log", 0., 0)
        profiles[key] = RoystonParmarScenario(design=edge["design"], ancillary=_ancillary(edge["ancillary"]))
        rates[key] = RoystonParmarScenario(design=edge["design_rates"], ancillary=_ancillary(edge["ancillary_rates"]))
    return models, profiles, rates


def _nonlinear(profile, rate):
    def at_entry(times):
        change = np.log1p(times) + .4 * (times >= 2)
        design = np.asarray(profile.design) + change[:, None] * rate.design
        ancillary = {k: values + np.sqrt(times[:, None]) * rate.ancillary[k]
                     for k, values in profile.ancillary.items()}
        return RoystonParmarScenario(design=design, ancillary=ancillary)

    return at_entry


def _replay(case, reference):
    models, profiles, rates = _models(case)
    expected = case["replay"]
    options = dict(initial_durations=expected["initial_durations"], uniforms=expected["uniforms"],
                   profiles=profiles, covariate_rates=rates)
    if case["id"] == "nonlinear_entry":
        options = dict(initial_durations=expected["initial_durations"], uniforms=expected["uniforms"],
                       entry_profiles={k: _nonlinear(profiles[k], rates[k]) for k in models})
    fit = simulate_royston_parmar_semimarkov(reference["states"], models, reference["times"], **options)
    np.testing.assert_allclose(fit.transition_probabilities, expected["probabilities"], atol=2e-14, rtol=0)
    np.testing.assert_allclose(fit.time_in_state, expected["time_in_state"], atol=2e-12, rtol=0)
    if "public" in case:
        result = simulate_royston_parmar_semimarkov(reference["states"], models, reference["times"], profiles=profiles,
                                                 covariate_rates=rates, n_paths=case["public"]["n_paths"], seed=711)
        assert np.max(np.abs(result.transition_probabilities - case["public"]["probabilities"])) < .028
        difference = np.abs(result.time_in_state - case["public"]["time_in_state"])
        assert (difference <= .028 * np.asarray(reference["times"])[:, None, None]).all()


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_semimarkov_dynamic_covariates_against_recorded_r(case):
    _replay(case, FIXTURE)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_semimarkov_dynamic_covariates_against_live_r():
    env = os.environ.copy()
    if library := env.get("BIOMED_FLEXSURV_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [library, env.get("R_LIBS_USER")]))
    out = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], env=env, text=True,
                         capture_output=True, check=True, timeout=90)
    reference = json.loads(out.stdout)
    for case in reference["cases"]:
        _replay(case, reference)


def test_parameter_resampling_uses_dynamic_profiles():
    case = FIXTURE["cases"][1]
    models, profiles, rates = _models(case)
    replay = case["replay"]
    coefficients = {key: [np.concatenate((m.gamma, m.coefficients, *m.ancillary_coefficients.values()))]
                    for key, m in models.items()}
    result = bootstrap_royston_parmar_semimarkov(
        FIXTURE["states"], models, FIXTURE["times"], profiles=profiles, covariate_rates=rates,
        initial_durations=replay["initial_durations"], uniforms=replay["uniforms"], coefficient_draws=coefficients,
    )
    np.testing.assert_array_equal(result.valid_draws, [True])
    np.testing.assert_allclose(result.transition_probability_draws[0], replay["probabilities"], atol=2e-14, rtol=0)
    np.testing.assert_allclose(result.time_in_state_draws[0], replay["time_in_state"], atol=2e-12, rtol=0)


def test_dynamic_ancillary_must_remain_monotone():
    model = RoystonParmarFit(np.array([0., 1.]), np.empty(0), {1: np.array([-.3])}, None,
                           np.array([-2., 2.]), "hazard", "log", 0., 0)
    with pytest.raises(ValueError, match="nondecreasing.*horizon"):
        simulate_royston_parmar_semimarkov(["a", "b"], {(0, 1): model}, [0., 6.],
                                        covariate_rates={(0, 1): RoystonParmarScenario(ancillary={1: [1.]})})


def test_nonlinear_profile_bootstrap_replays_entry_updates():
    case = FIXTURE["cases"][2]
    models, profiles, rates = _models(case)
    replay = case["replay"]
    draws = {edge: [np.concatenate((m.gamma, m.coefficients, *m.ancillary_coefficients.values()))]
             for edge, m in models.items()}
    fit = bootstrap_royston_parmar_semimarkov(
        FIXTURE["states"], models, FIXTURE["times"],
        entry_profiles={k: _nonlinear(profiles[k], rates[k]) for k in models},
        initial_durations=replay["initial_durations"], uniforms=replay["uniforms"], coefficient_draws=draws,
    )
    np.testing.assert_allclose(fit.time_in_state_draws[0], replay["time_in_state"], atol=2e-12, rtol=0)
    np.testing.assert_allclose(fit.transition_probability_draws[0], replay["probabilities"], atol=2e-14, rtol=0)


def test_entry_profile_checks_each_encountered_duration():
    model = RoystonParmarFit(np.array([0., 1.]), np.empty(0), {1: np.array([-.3])}, None,
                           np.array([-2., 2.]), "hazard", "log", 0., 0)
    models = {(0, 1): model, (1, 2): model}
    options = dict(uniforms=np.full((4, 2, 2), .5))

    def simulate(function, **kwargs):
        simulate_royston_parmar_semimarkov(["a", "b", "c"], models, [0., 3.],
                                            entry_profiles={(1, 2): function}, **options, **kwargs)

    with pytest.raises(ValueError, match="right-tail"):
        simulate(lambda t: RoystonParmarScenario(ancillary={1: 10 * t[:, None]}))
    with pytest.raises(ValueError, match="one design row"):
        simulate(lambda t: RoystonParmarScenario(ancillary={1: [1.]}))
    with pytest.raises(ValueError, match="same transition"):
        simulate(lambda t: RoystonParmarScenario(), profiles={(1, 2): RoystonParmarScenario()})
    with pytest.raises(ValueError, match="callable"):
        simulate(False)
