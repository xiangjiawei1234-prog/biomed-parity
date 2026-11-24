import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.population_mortality import PopulationMortality
from biomed_parity.royston_parmar_competing import (
    bootstrap_royston_parmar_competing,
    predict_royston_parmar_competing,
)
from biomed_parity.royston_parmar_regression import RoystonParmarFit, fit_royston_parmar
from biomed_parity.royston_parmar_standardization import RoystonParmarScenario


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_competing"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
REFERENCE = {
    row["id"]: row for row in json.loads((REFERENCE_DIR / "expected.json").read_text())["cases"]
}


def _fixed_model(values):
    covariance = values["covariance"]
    return RoystonParmarFit(
        gamma=np.asarray(values["gamma"]),
        coefficients=np.asarray(values["coefficients"]),
        ancillary_coefficients={int(k): np.asarray(v) for k, v in dict(values["ancillary"]).items()},
        covariance=np.asarray(covariance) if covariance is not None else None,
        knots=np.asarray(values["knots"]),
        scale=values["scale"],
        timescale=values["timescale"],
        log_likelihood=values["log_likelihood"],
        n_observations=values["n_observations"],
    )


def _options(case):
    rows = case["profiles"]

    def matrix(columns):
        if not columns:
            return None
        return [[row[column] for column in columns] for row in rows]

    options = {
        "profiles": {
            cause["name"]: RoystonParmarScenario(
                design=matrix(cause.get("location")),
                ancillary={int(k): matrix(v) for k, v in cause.get("ancillary", {}).items()},
            )
            for cause in case["causes"]
        },
        "weights": case["weights"],
    }
    if "population" in case:
        table = case["population"]
        options["population_mortality"] = PopulationMortality(table["cutpoints"], table["hazards"])
        options["population_cause"] = table["cause"]
    return options


def _check_landmarks(case, reference, models, *, atol):
    options = _options(case)
    keep = np.asarray(case["weights"]) > 0
    for landmark in reference["landmarks"]:
        entry, times = landmark["entry"], np.asarray(landmark["times"])
        estimate = predict_royston_parmar_competing(
            models, times, entry=entry, return_individual=True, **options,
        )
        assert estimate.states == tuple(reference["states"])
        np.testing.assert_array_equal(estimate.times, times)
        for field in ("occupancy", "time_in_state"):
            individual = np.asarray([row[field] for row in landmark["individual"]])[keep]
            np.testing.assert_allclose(getattr(estimate, field), landmark[field], atol=atol, rtol=0)
            np.testing.assert_allclose(
                getattr(estimate, f"individual_{field}"), individual.transpose(1, 0, 2),
                atol=atol, rtol=0,
            )
            if "public" in landmark:
                direct = np.asarray([row[field] for row in landmark["public"]["individual"]])[keep]
                np.testing.assert_allclose(
                    getattr(estimate, f"individual_{field}"), direct.transpose(1, 0, 2),
                    atol=max(atol, 2e-8), rtol=0,
                )
                np.testing.assert_allclose(
                    getattr(estimate, field), landmark["public"][field], atol=max(atol, 2e-8), rtol=0,
                )
        np.testing.assert_allclose(estimate.occupancy.sum(axis=1), 1, atol=5e-10, rtol=0)
        np.testing.assert_allclose(estimate.time_in_state.sum(axis=1), times - entry, atol=5e-10, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_royston_parmar_competing_against_r_snapshot(case):
    reference = REFERENCE[case["id"]]
    _check_landmarks(
        case, reference, {name: _fixed_model(values) for name, values in reference["models"].items()},
        atol=4e-10,
    )


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_royston_parmar_competing_live_flexsurv():
    env = os.environ.copy()
    newer = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if newer:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (newer, env.get("R_LIBS_USER"))))
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120, env=env,
    )
    for case, reference in zip(CASES, json.loads(run.stdout)["cases"], strict=True):
        models = {name: _fixed_model(values) for name, values in reference["models"].items()}
        _check_landmarks(case, reference, models, atol=4e-10)
        if "bootstrap" in case:
            _check_bootstrap(case, reference, models)


def test_cause_specific_refits_reproduce_competing_predictions():
    case = next(case for case in CASES if not case.get("fixed_parameters"))
    reference = REFERENCE[case["id"]]
    training = reference["training"]
    time = np.asarray(training["time"])
    status = np.asarray(training["status"])

    def design(columns):
        return np.column_stack([training[name] for name in columns]) if columns else None

    models = {}
    for index, spec in enumerate(case["causes"], start=1):
        models[spec["name"]] = fit_royston_parmar(
            time, np.where(status == index, time, np.inf),
            design(spec.get("location")),
            knots=spec["knots"], scale=spec["scale"], initial=spec["initial"],
            ancillary={int(k): design(v) for k, v in spec.get("ancillary", {}).items()},
        )
    _check_landmarks(case, reference, models, atol=3e-6)


def _only_cause(rate):
    return RoystonParmarFit(
        np.array([np.log(rate), 1.]), np.empty(0), {}, None, np.array([-4., 4.]),
        "hazard", "log", 0., 1,
    )


def test_broadcasts_and_retains_unsorted_repeated_horizons():
    models = {"disease": _only_cause(.2)}
    mortality = PopulationMortality([3.], [[.15, .3], [.1, .12], [.5, .6]])
    times = [2., 1., 2., 3., 1.5]
    options = {"population_mortality": mortality, "weights": [2., 1., 0.], "entry": 1.}
    average = predict_royston_parmar_competing(models, times, **options)
    profiles = predict_royston_parmar_competing(models, times, return_individual=True, **options)
    assert average.individual_occupancy is None
    assert average.individual_time_in_state is None
    assert profiles.individual_occupancy.shape == (5, 2, 3)
    np.testing.assert_array_equal(profiles.occupancy[0], profiles.occupancy[2])
    np.testing.assert_array_equal(profiles.occupancy[1], [1., 0., 0.])
    np.testing.assert_array_equal(profiles.time_in_state[1], [0., 0., 0.])
    np.testing.assert_allclose(average.occupancy, profiles.occupancy, atol=2e-12, rtol=0)
    np.testing.assert_allclose(average.time_in_state, profiles.time_in_state, atol=2e-12, rtol=0)
    duration = np.asarray(times) - 1.
    np.testing.assert_allclose(
        average.occupancy[:, 0], (2 * np.exp(-.35 * duration) + np.exp(-.3 * duration)) / 3,
        atol=2e-12, rtol=0,
    )


def test_rejects_misaligned_weights_and_landmarks():
    models = {"disease": _only_cause(.2)}
    with pytest.raises(ValueError, match="times must"):
        predict_royston_parmar_competing(models, [1.], entry=1.1)
    with pytest.raises(ValueError, match="must align"):
        predict_royston_parmar_competing(
            models, [1.], weights=[1., 1.],
            population_mortality=PopulationMortality([], [[.01], [.02], [.03]]),
        )


def test_identity_time_scale_conditions_on_the_right_limit_at_zero():
    model = RoystonParmarFit(
        np.array([np.log(.3), 1.]), np.empty(0), {}, None, np.array([0., 2.]),
        "hazard", "identity", 0., 1,
    )
    times = np.array([0., .15, .7, 2.])
    estimate = predict_royston_parmar_competing({"event": model}, times)
    survival = np.exp(-.3 * np.expm1(times))
    np.testing.assert_allclose(
        estimate.occupancy, np.column_stack((survival, 1 - survival)), rtol=0, atol=2e-12,
    )
    np.testing.assert_allclose(estimate.time_in_state.sum(axis=1), times, rtol=0, atol=2e-12)


def _check_bootstrap(case, reference, models):
    options = _options(case)
    for landmark in reference["landmarks"]:
        estimate = bootstrap_royston_parmar_competing(
            models, landmark["times"], entry=landmark["entry"],
            coefficient_draws=case["bootstrap"]["draws"],
            confidence_level=case["bootstrap"]["confidence_level"], **options,
        )
        assert np.all(estimate.valid_draws)
        assert estimate.valid_draws.shape == (5,)
        for name, draws in case["bootstrap"]["draws"].items():
            np.testing.assert_array_equal(estimate.coefficient_draws[name], draws)
        for field in ("occupancy", "time_in_state"):
            target = landmark["bootstrap"][field]
            np.testing.assert_allclose(getattr(estimate.point, field), landmark[field], rtol=0, atol=4e-10)
            np.testing.assert_allclose(
                getattr(estimate, f"{field}_draws"), target["draws"], rtol=0, atol=4e-10,
            )
            np.testing.assert_allclose(
                getattr(estimate, f"{field}_standard_error"), target["standard_error"], rtol=0, atol=4e-10,
            )
            np.testing.assert_allclose(
                getattr(estimate, f"{field}_interval"),
                np.stack((target["lower"], target["upper"]), axis=-1), rtol=0, atol=4e-10,
            )


def test_competing_bootstrap_matches_fixed_draw_r_reference():
    case = next(case for case in CASES if "bootstrap" in case)
    reference = REFERENCE[case["id"]]
    models = {name: _fixed_model(values) for name, values in reference["models"].items()}
    _check_bootstrap(case, reference, models)


def test_competing_bootstrap_keeps_invalid_cause_draw_aligned():
    models = {"first": _only_cause(.2), "second": _only_cause(.3)}
    draws = {
        "first": [[np.log(.1), 1.], [np.log(.15), -1.], [np.log(.3), 1.]],
        "second": [[np.log(.2), 1.], [np.log(.3), 1.], [np.log(.4), 1.]],
    }
    times = np.array([.5, 2.])
    estimate = bootstrap_royston_parmar_competing(models, times, coefficient_draws=draws)
    np.testing.assert_array_equal(estimate.valid_draws, [True, False, True])
    assert np.isnan(estimate.occupancy_draws[1]).all()
    assert np.isnan(estimate.time_in_state_draws[1]).all()
    np.testing.assert_allclose(
        estimate.occupancy_draws[[0, 2], :, 0],
        np.exp(-np.array([.3, .7])[:, None] * times),
        atol=2e-12, rtol=0,
    )
