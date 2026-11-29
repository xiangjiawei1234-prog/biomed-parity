import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import fit_royston_parmar, royston_parmar_log_likelihood


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_splines2ns_fit"
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _ancillary(matrix):
    return {int(j): np.asarray(values, dtype=float) for j, values in (matrix or {}).items()}


def _compare(case, *, use_initial=False):
    design = np.asarray(case["design"], dtype=float)
    ancillary = _ancillary(case["ancillary"])
    options = {name: case[name] for name in ("knots", "scale", "timescale", "entry", "weights")}
    right = np.asarray(case["right"], dtype=float)
    fit = fit_royston_parmar(case["left"], right, design, ancillary=ancillary, spline="splines2ns",
                           initial=case["initial"] if use_initial else None, **options)
    assert fit.spline == "splines2ns"
    assert tuple(fit.ancillary_coefficients) == tuple(sorted(ancillary))
    np.testing.assert_array_equal(fit.knots, case["knots"])

    expected = case["expected"]
    parameters = np.concatenate((fit.gamma, fit.coefficients, *fit.ancillary_coefficients.values()))
    coefficient_tol = 1.1e-5 if case["scale"] == "normal" else 3e-7
    np.testing.assert_allclose(parameters, expected["parameters"], atol=coefficient_tol, rtol=0)
    assert fit.log_likelihood == pytest.approx(expected["log_likelihood"], abs=2e-9, rel=0)
    assert np.linalg.eigvalsh(fit.covariance).min() > 0
    covariance = np.asarray(expected["covariance"], dtype=float)
    assert np.linalg.norm(fit.covariance - covariance) / np.linalg.norm(covariance) < 1e-4
    independent_covariance = np.asarray(expected["independent_covariance"], dtype=float)
    assert np.linalg.norm(fit.covariance - independent_covariance) / np.linalg.norm(independent_covariance) < 3e-6

    gamma = np.broadcast_to(fit.gamma, (len(design), len(fit.gamma))).copy()
    gamma[:, 0] += design @ fit.coefficients
    for j, values in ancillary.items():
        gamma[:, j] += values @ fit.ancillary_coefficients[j]
    reevaluated = royston_parmar_log_likelihood(case["left"], right, gamma, spline="splines2ns", **options)
    assert reevaluated == pytest.approx(fit.log_likelihood, abs=2e-10, rel=0)

    prediction = case["prediction"]
    result = fit.predict(np.asarray(prediction["times"])[None, :], np.asarray(prediction["design"])[:, None, :],
                        ancillary={j: values[:, None, :] for j, values in _ancillary(prediction["ancillary"]).items()})
    prediction_tol = 5e-6 if case["scale"] == "normal" else 5e-8
    for name in ("survival", "hazard", "cumulative_hazard"):
        np.testing.assert_allclose(getattr(result, name), prediction[name], atol=prediction_tol, rtol=0)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_alternative_basis_fit_against_recorded_flexsurv(case):
    _compare(case)


def test_initial_values_use_the_selected_basis():
    _compare(FIXTURE["cases"][0], use_initial=True)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_alternative_basis_fit_against_live_flexsurv():
    env = os.environ.copy()
    optional_lib = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if optional_lib:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [optional_lib, env.get("R_LIBS_USER")]))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=60)
    if result.returncode == 77:
        pytest.skip("flexsurv 2.4.0 or later exposes the splines2ns reference")
    result.check_returncode()
    for case in json.loads(result.stdout)["cases"]:
        _compare(case)
