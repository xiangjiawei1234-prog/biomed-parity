import json
import os
from pathlib import Path
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from biomed_parity.royston_parmar import royston_parmar, royston_parmar_basis_transform, royston_parmar_quantile
from biomed_parity.royston_parmar_competing import predict_royston_parmar_competing
from biomed_parity.royston_parmar_multistate import predict_royston_parmar_multistate
from biomed_parity.royston_parmar_prediction import predict_royston_parmar_profiles
from biomed_parity.royston_parmar_regression import RoystonParmarFit
from biomed_parity.royston_parmar_standardization import standardize_royston_parmar


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_splines2ns"
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _compare(case):
    opts = {name: case[name] for name in ("knots", "scale", "timescale")}
    fit = royston_parmar(case["time"], case["gamma"], spline="splines2ns", **opts)
    for name, reference in case["expected"].items():
        expected = np.asarray(reference, dtype=float)
        valid = np.isfinite(expected)
        np.testing.assert_allclose(getattr(fit, name)[valid], expected[valid], atol=1.1e-13, rtol=5e-13)
        assert np.isneginf(getattr(fit, name)[~valid]).all()
    quantiles = royston_parmar_quantile(case["probability"], case["gamma"], spline="splines2ns",
                                      lower_tail=case.get("lower_tail", True), log_p=case.get("log_p", False), **opts)
    np.testing.assert_allclose(quantiles, case["quantile"], atol=1.1e-13, rtol=2e-13)
    matrix = royston_parmar_basis_transform(case["knots"])
    if "transform_to_rp" in case:
        np.testing.assert_allclose(matrix, case["transform_to_rp"], atol=1e-14, rtol=3e-13)
    beta = np.einsum("...ij,...j->...i", matrix, case["gamma"])
    np.testing.assert_allclose(beta, case["rp_gamma"], atol=1e-14, rtol=3e-13)
    inverse = royston_parmar_basis_transform(case["knots"], source="rp", target="splines2ns")
    np.testing.assert_allclose(np.einsum("...ij,...j->...i", inverse, beta), case["gamma"], atol=4e-13, rtol=0)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_splines2ns_matches_recorded_flexsurv(case):
    _compare(case)


def test_row_specific_splines2ns_parameters_and_knots():
    _compare(FIXTURE["rowwise"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_flexsurv_splines2ns():
    env = os.environ.copy()
    optional_lib = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if optional_lib:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [optional_lib, env.get("R_LIBS_USER")]))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip("flexsurv 2.4.0 or later exposes the splines2ns reference")
    result.check_returncode()
    reference = json.loads(result.stdout)
    for case in [*reference["cases"], reference["rowwise"]]:
        _compare(case)


def test_invalid_spline_arguments():
    with pytest.raises(ValueError, match="spline basis"):
        royston_parmar([1.], [0, 1], spline="unknown")
    with pytest.raises(ValueError, match="strictly increasing"):
        royston_parmar_basis_transform([0, 4, 4])
    with pytest.raises(ValueError, match="finite"):
        royston_parmar([1.], [np.inf, 1], spline="splines2ns")


def test_equivalent_fitted_bases_in_downstream_predictions():
    knots = np.array([-1.8, .3, 2.8])
    original = RoystonParmarFit(np.array([-1.3, 1.1, .02]), np.empty(0), {}, np.diag([.3, .04, .002]),
                               knots, "hazard", "log", -20., 25)
    matrix = royston_parmar_basis_transform(knots, source="rp", target="splines2ns")
    alternative = replace(original, gamma=matrix @ original.gamma, covariance=matrix @ original.covariance @ matrix.T,
                          spline="splines2ns")
    times = [.1, .8, 2.3, 6.5]
    direct = [m.predict(times, entry=.1) for m in (original, alternative)]
    np.testing.assert_allclose(direct[0].survival, direct[1].survival, atol=5e-13, rtol=0)
    individual = [predict_royston_parmar_profiles(m, times, measure="rmst", entry=.1) for m in (original, alternative)]
    np.testing.assert_allclose(individual[0].estimate, individual[1].estimate, atol=5e-13, rtol=0)
    standardized = [standardize_royston_parmar(m, [.2, .5, .7], measure="quantile", confidence_level=.90).curves["baseline"]
                    for m in (original, alternative)]
    for name in ("estimate", "standard_error", "confidence_intervals"):
        np.testing.assert_allclose(getattr(standardized[0], name), getattr(standardized[1], name), atol=2e-10, rtol=0)
    competing = [predict_royston_parmar_competing({"event": m}, times, entry=.1) for m in (original, alternative)]
    np.testing.assert_allclose(competing[0].time_in_state, competing[1].time_in_state, atol=2e-11, rtol=0)
    multistate = [predict_royston_parmar_multistate(["a", "b"], {(0, 1): m}, times, entry=.1)
                  for m in (original, alternative)]
    np.testing.assert_allclose(multistate[0].transition_probabilities, multistate[1].transition_probabilities,
                               atol=1e-11, rtol=0)
