import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.survey_mixed_cox import svycoxme, svycoxme_replicates
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_mixed_cox"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
CASES = ("taylor", "counting", "analytic", "combined", "uncombined", "stratified", "offset_taylor", "offset_replicates")


def _fit(reference, case, *, hold_scale=False):
    data = reference["data"]
    x = np.column_stack((data["x"], data["z"]))
    weight = np.asarray(data["sample_weight"])
    offset = data["known_offset"] if case.startswith("offset_") else None
    if case in ("taylor", "counting", "analytic", "stratified", "offset_taylor"):
        stratified = case in ("stratified", "offset_taylor")
        counting = stratified or case == "counting"
        psu = np.column_stack((data["site"], data["patient"]))
        fpc = np.column_stack((8 / np.asarray(data["psu_total"]), 18 / np.asarray(data["person_total"])))
        return svycoxme(data["stop"] if counting else data["time"], data["event"], x, data["site"], weight,
                         start=data["start"] if counting else None, offset=offset, psu=psu, strata=data["sample_stratum"], fpc=fpc,
                         model_strata=data["cohort"] if stratified else None,
                         covariance_kernels=reference["kernel"] if stratified else None,
                         kernel_scales=[reference["cases"][case]["variance"]] if hold_scale else None,
                         case_weights=data["analytic_weight"] if case == "analytic" else None,
                         subset=data["in_domain"] if case == "counting" else None, ties="efron" if counting else "breslow")
    combined = case != "uncombined"
    factors = np.asarray(reference["replicates"])
    repweights = factors * weight[:, None] if combined else factors
    design = svrepdesign(repweights, weight, type="other", scale=reference["scale"], rscales=reference["rscales"],
                         combined_weights=combined, mse=combined)
    return svycoxme_replicates(data["time"], data["event"], x, data["site"], design, offset=offset,
                                kernel_scales=[reference["cases"][case]["variance"]] if case == "offset_replicates" else None,
                                rescale=None if combined else True, ties="breslow")


@pytest.fixture(scope="module")
def fits():
    return {case: _fit(EXPECTED, case) for case in CASES}


def _check(fit, reference, case):
    expected = reference["cases"][case]
    if case in ("stratified", "offset_taylor"):
        np.testing.assert_allclose(fit.fit.integrated_log_likelihood, expected["integrated"], rtol=0, atol=5e-8)
        np.testing.assert_allclose(fit.fit.kernel_scales[0], expected["variance"], rtol=3e-4)
        fit = _fit(reference, case, hold_scale=True)
    np.testing.assert_allclose(fit.coefficients, expected["beta"], rtol=0, atol=1e-6)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], rtol=0, atol=2e-7)
    assert fit.residual_df == expected["design_df"]
    if case == "uncombined":
        assert fit.fit.kernel_scales[0] < 1e-4 and expected["variance"] < 1e-4
    else:
        np.testing.assert_allclose(fit.fit.kernel_scales[0], expected["variance"], rtol=1e-5)
    if case in ("combined", "uncombined", "offset_replicates"):
        np.testing.assert_allclose(fit.replicate_estimates, expected["replicates"], rtol=0, atol=1e-6)
        center = fit.replicate_estimates.mean(axis=0) if case == "uncombined" else fit.coefficients
        np.testing.assert_allclose(fit.variance_center, center, rtol=0, atol=1e-12)
    else:
        np.testing.assert_allclose(fit.fit.covariance, expected["naive_covariance"], rtol=0, atol=1e-7)
        if case == "counting":
            np.testing.assert_array_equal(fit.included, reference["data"]["in_domain"])
            assert np.count_nonzero(fit.linearized[~fit.included]) == 0
        if case in ("stratified", "offset_taylor"):
            np.testing.assert_allclose(fit.linearized, expected["linearized"], rtol=0, atol=1e-7)


@pytest.mark.parametrize("case", CASES)
def test_svycoxme_matches_saved_r(fits, case):
    _check(fits[case], EXPECTED, case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_svycoxme_matches_live_r(fits):
    library = os.environ.get("BIOMED_SVYCOXME_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_SVYCOXME_REFERENCE_LIB to the svycoxme R library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("BIOMED_COXME_REFERENCE_LIB"),
                                           os.environ.get("R_LIBS_USER"))))
    source = REFERENCE.with_name("coxme_covariance") / "expected.json"
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(source)], check=True,
                            capture_output=True, text=True, env=dict(os.environ, R_LIBS_USER=paths))
    reference = json.loads(result.stdout)
    for case in CASES:
        _check(fits[case], reference, case)
