import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.coxme_covariance import coxme_covariance


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "coxme_covariance"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
CASES = ("kernel", "fixed_kernel", "efron_kernel", "multiple_kernels", "stratified_weighted", "offset_weighted")


def _fit(reference, case, *, hold_scales=False):
    data = reference["data"]
    kernel = np.asarray(reference["kernel"])
    x = np.column_stack((data["x"], data["z"]))
    weighted = case in ("stratified_weighted", "offset_weighted")
    delayed = case == "efron_kernel" or weighted
    kernel_scales = None
    if hold_scales or case == "fixed_kernel":
        kernel_scales = np.atleast_1d(reference["cases"][case]["variance"]["center"])
    if case == "multiple_kernels":
        kernel = np.stack((kernel, np.eye(len(kernel))))
    return coxme_covariance(data["stop"] if delayed else data["time"], data["event"], x, data["center"], kernel,
                            kernel_scales=kernel_scales, start=data["start"] if delayed else None,
                            strata=data["cohort"] if weighted else None, weights=data["case_weight"] if weighted else None,
                            offset=data["known_offset"] if case == "offset_weighted" else None,
                            ties="efron" if delayed else "breslow")


def _check(result, expected, fixed_scale_fit):
    np.testing.assert_allclose(result.coefficients, expected["beta"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(result.covariance, expected["fixed_covariance"], atol=3e-8, rtol=0)
    np.testing.assert_allclose(result.kernel_scales, np.atleast_1d(expected["variance"]["center"]), rtol=4e-4)
    mode = result if result.offset is None else fixed_scale_fit
    np.testing.assert_allclose(mode.random_effects, expected["random"]["center"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(mode.linear_predictor, expected["linear"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(result.integrated_log_likelihood, expected["loglik"][0], atol=5e-8, rtol=0)
    np.testing.assert_allclose(fixed_scale_fit.partial_log_likelihood, expected["loglik"][1], atol=1e-7, rtol=0)
    np.testing.assert_allclose(fixed_scale_fit.penalized_log_likelihood, expected["raw_loglik"][2], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.null_log_likelihood, expected["raw_loglik"][0], atol=1e-9, rtol=0)


@pytest.fixture(scope="module")
def fits():
    return {case: _fit(EXPECTED, case) for case in CASES}


@pytest.mark.parametrize("case", CASES)
def test_cluster_kernel_cox_matches_saved_coxme(fits, case):
    _check(fits[case], EXPECTED["cases"][case], _fit(EXPECTED, case, hold_scales=True))


def test_offset_constant_shift_preserves_cox_fit():
    data = EXPECTED["data"]
    x = np.column_stack((data["x"], data["z"]))
    known = np.asarray(data["known_offset"])
    fit = _fit(EXPECTED, "offset_weighted", hold_scales=True)
    np.testing.assert_allclose(fit.risk_linear_predictor, EXPECTED["cases"]["offset_weighted"]["linear"] + known,
                               atol=3e-5, rtol=0)
    shifted = coxme_covariance(data["stop"], data["event"], x, data["center"], EXPECTED["kernel"], start=data["start"],
                               strata=data["cohort"], weights=data["case_weight"], offset=known + 50,
                               kernel_scales=fit.kernel_scales)
    np.testing.assert_allclose(shifted.coefficients, fit.coefficients, atol=1e-10, rtol=0)
    np.testing.assert_allclose(shifted.risk_linear_predictor, fit.risk_linear_predictor + 50, atol=1e-9, rtol=0)
    np.testing.assert_allclose(shifted.null_log_likelihood, fit.null_log_likelihood, atol=1e-10, rtol=0)


def test_explicit_covariance_order_and_time_origin(fits):
    data = EXPECTED["data"]
    x, kernel = np.column_stack((data["x"], data["z"])), np.asarray(EXPECTED["kernel"])
    reference = fits["fixed_kernel"]
    result = coxme_covariance(np.asarray(data["time"]) - 20, data["event"], x, data["center"], kernel[::-1, ::-1],
                              cluster_order=reference.cluster_ids[::-1], kernel_scales=[.48], ties="breslow")
    np.testing.assert_allclose(result.coefficients, reference.coefficients, atol=1e-12)
    np.testing.assert_allclose(result.random_effects, reference.random_effects[::-1], atol=1e-12)
    np.testing.assert_allclose(result.linear_predictor, reference.linear_predictor, atol=1e-12)


def test_kernel_scales_must_be_identifiable():
    data = EXPECTED["data"]
    x, kernel = np.column_stack((data["x"], data["z"])), np.asarray(EXPECTED["kernel"])
    with pytest.raises(ValueError, match="linearly independent"):
        coxme_covariance(data["time"], data["event"], x, data["center"], np.stack((kernel, 2 * kernel)))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_cluster_kernel_cox_matches_live_coxme(fits):
    library = os.environ.get("BIOMED_COXME_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_COXME_REFERENCE_LIB to the coxme R library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True, env=dict(os.environ, R_LIBS_USER=paths))
    reference = json.loads(result.stdout)
    for case in CASES:
        _check(fits[case], reference["cases"][case], _fit(reference, case, hold_scales=True))
