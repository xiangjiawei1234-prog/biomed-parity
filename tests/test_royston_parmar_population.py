from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.population_mortality import PopulationMortality
from biomed_parity.royston_parmar_bootstrap import bootstrap_standardize_royston_parmar
from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_standardization import (
    RoystonParmarScenario,
    standardize_royston_parmar,
)


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_population"
TRAINING = REFERENCE_DIR.parent / "royston_parmar_relative" / "cases.json"
SPEC = json.loads((REFERENCE_DIR / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text())
MEASURES = ("survival", "hazard", "rmst", "quantile")


def _inputs(expected):
    population = PopulationMortality.from_table(
        SPEC["age_breakpoints"], SPEC["calendar_breakpoints"], SPEC["hazards"],
        SPEC["age"], SPEC["calendar"], strata=SPEC["strata"],
    )
    beta = np.asarray(expected["coefficients"])
    fit = RoystonParmarFit(
        beta[:3], beta[3:4], {1: beta[4:]}, np.asarray(expected["covariance"]),
        np.array([-3, .8, 3]), "hazard", "log", 0.0, 72, True,
    )
    scenarios = {
        f"at{index}": RoystonParmarScenario(
            np.full((len(population), 1), x), {1: np.asarray(SPEC["ancillary"])[:, None]},
            SPEC["weights"], population,
        )
        for index, x in enumerate(SPEC["scenario_x"], start=1)
    }
    return fit, scenarios


def _check(measure, expected):
    fit, scenarios = _inputs(expected)
    times = SPEC["probabilities"] if measure == "quantile" else SPEC["times"]
    result = standardize_royston_parmar(
        fit, times, scenarios, measure=measure, contrast="difference", confidence_level=.95, transform="none",
    )
    independent = [np.asarray(case[measure]) for case in expected["independent"]]
    result_rows = (result.curves["at1"], result.curves["at2"], result.contrasts["at2"])
    for row, reference in zip(result_rows, (*independent, independent[1] - independent[0]), strict=True):
        np.testing.assert_allclose(row.estimate, reference, atol=6e-11, rtol=0)
    direct = expected["public"][measure]
    public_mask = np.arange(len(times)) != 2 if measure == "hazard" else np.ones(len(times), dtype=bool)
    tolerance = {"survival": 1e-12, "hazard": 5e-12, "rmst": 1e-6, "quantile": 5e-5}
    for row, field in zip(result_rows, ("first", "second", "contrast"), strict=True):
        np.testing.assert_allclose(row.estimate[public_mask], np.asarray(direct[field])[public_mask],
                                   atol=tolerance[measure], rtol=0)
        if measure in expected["independent_delta"]:
            inference = expected["independent_delta"][measure][field]
            np.testing.assert_allclose(row.standard_error, inference["se"], atol=2e-9, rtol=0)
            limits = np.column_stack((inference["lci"], inference["uci"]))
            np.testing.assert_allclose(row.confidence_intervals, limits, atol=4e-9, rtol=0)
    if measure == "hazard":
        # R estimates background hazard by a positive 0.001-unit increment.
        # At t=2.2496 that increment crosses one background breakpoint.
        assert abs(result.curves["at1"].estimate[2] - direct["first"][2]) > 1e-4


@pytest.mark.parametrize("measure", MEASURES)
def test_all_cause_against_r_reference(measure):
    _check(measure, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_relative_standsurv():
    env = os.environ.copy()
    library = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if library:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (library, env.get("R_LIBS_USER"))))
    version = subprocess.run(
        ["Rscript", "--vanilla", "-e", 'quit(status=as.integer(packageVersion("flexsurv") < "2.4.0"))'],
        check=False, capture_output=True, text=True, env=env, timeout=20,
    )
    if version.returncode == 1 and not library:
        pytest.skip("flexsurv >= 2.4.0 is required for the public all-cause reference")
    assert version.returncode == 0, version.stderr
    read = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json"), str(TRAINING)],
        capture_output=True, text=True, env=env, timeout=120, check=True,
    )
    expected = json.loads(read.stdout)
    for measure in MEASURES:
        _check(measure, expected)


@pytest.mark.parametrize("measure", MEASURES)
def test_all_cause_delta_and_contrast_gradients(measure):
    fit, scenarios = _inputs(EXPECTED)
    times = SPEC["probabilities"] if measure == "quantile" else SPEC["times"]
    options = dict(measure=measure, contrast="ratio")
    result = standardize_royston_parmar(fit, times, scenarios, confidence_level=.95, **options)
    values = np.asarray(EXPECTED["coefficients"])
    step = 1e-6

    def evaluate(beta):
        candidate = replace(fit, gamma=beta[:3], coefficients=beta[3:4], ancillary_coefficients={1: beta[4:]})
        curves = standardize_royston_parmar(candidate, times, scenarios, **options)
        return np.stack((curves.curves["at2"].estimate, curves.contrasts["at2"].estimate))

    gradient = np.stack([(evaluate(values + offset) - evaluate(values - offset)) / (2 * step)
                         for offset in step * np.eye(len(values))], axis=-1)
    error = np.sqrt(np.einsum("ijk,kl,ijl->ij", gradient, fit.covariance, gradient))
    np.testing.assert_allclose(error, [result.curves["at2"].standard_error, result.contrasts["at2"].standard_error],
                               atol=4e-7, rtol=3e-7)


def test_population_broadcasting_and_shared_parameter_draws():
    fit = RoystonParmarFit(
        np.array([np.log(.2), 1.]), np.array([0.]), {}, np.diag([.04, 0., 0.]),
        np.array([-10., 10.]), "hazard", "log", 0., 12, True,
    )
    mortality = PopulationMortality([], [.15])
    scenario = RoystonParmarScenario([[0.], [1.]], weights=[5., 1.], population_mortality=mortality)
    net = replace(scenario, population_mortality=None)
    points = [0., 0.3, 2., 5.]
    np.testing.assert_allclose(
        standardize_royston_parmar(fit, points, {"all": scenario}).curves["all"].estimate,
        np.exp(-.35 * np.array(points)), atol=1e-15, rtol=0,
    )
    hazard = standardize_royston_parmar(fit, points, {"all": scenario}, measure="hazard")
    np.testing.assert_allclose(hazard.curves["all"].estimate, [.15, .35, .35, .35], atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="requires a relative survival fit"):
        standardize_royston_parmar(replace(fit, relative_survival=False), points, {"all": scenario})
    with pytest.raises(ValueError, match="consistent net or all-cause"):
        standardize_royston_parmar(fit, points, {"net": net, "all": scenario}, contrast="difference")
    resamples = [[np.log(rate), 1., 0.] for rate in (.18, .2, .28)]
    boot = bootstrap_standardize_royston_parmar(fit, points, {"all": scenario}, coefficient_draws=resamples)
    expected = np.exp(-np.outer([.33, .35, .43], points))
    np.testing.assert_allclose(boot.curve_draws["all"], expected, atol=1e-15, rtol=0)
    np.testing.assert_allclose(boot.curves["all"].standard_error, expected.std(axis=0, ddof=1), atol=1e-15, rtol=0)
