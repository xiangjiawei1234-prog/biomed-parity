import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_glm import svyglm
from biomed_parity.survey_glm_taylor import svyglm_taylor
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_glm_standard"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _fit(case, expected):
    data = expected["data"]
    options = dict(family=case["family"], link=case["link"], offset=data["offset"], subset=data["subset"],
                   start=data["start"], epsilon=1e-12, maxit=120)
    options.update({name: case[name] for name in ("theta", "variance") if name in case})
    if case["design"] == "taylor":
        options.update(psu=data["psu"], strata=data["strata"], fpc=data["fpc"], case_weights=data["case_weights"])
        return svyglm_taylor(data["values"], data["covariates"], data["weights"], **options)
    design = svrepdesign(data["repweights"], data["weights"], rscales=data["rscales"],
                         type="other", combined_weights=False, scale=1 / 8, mse=True)
    return svyglm(data["values"], data["covariates"], design, grouped_replication="survey", **options)


def _check(case, expected):
    fit = _fit(case, expected)
    np.testing.assert_array_equal(fit.included, expected["fit"]["included"])
    for field, target in expected["fit"].items():
        np.testing.assert_allclose(getattr(fit, field), target, atol=1e-8, rtol=3e-8, err_msg=field)
    if case["design"] == "taylor":
        for scale in ("link", "response"):
            prediction = expected["prediction"]
            point = fit.predict(prediction["covariates"], type=scale, vcov=True, offset=prediction["offset"])
            np.testing.assert_allclose(point.estimate, prediction[scale]["estimate"], atol=3e-9, rtol=3e-8)
            np.testing.assert_allclose(point.covariance, prediction[scale]["covariance"], atol=4e-9, rtol=3e-8)
            marginal = fit.predict(prediction["covariates"], type=scale, offset=prediction["offset"])
            np.testing.assert_allclose(marginal.standard_errors, point.standard_errors, atol=1e-14, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_standard_families_and_links_match_r(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_standard_families_and_links_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        check=True, capture_output=True, text=True, timeout=60,
    )
    expected = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, expected[case["id"]])


def test_inverse_gaussian_default_link_and_response_validation():
    data = EXPECTED["ig_canonical"]["data"]
    fit = svyglm_taylor(data["values"], data["covariates"], data["weights"], family="inverse.gaussian")
    explicit = svyglm_taylor(data["values"], data["covariates"], data["weights"],
                            family="inverse.gaussian", link="1/mu^2")
    np.testing.assert_array_equal(fit.coefficients, explicit.coefficients)
    with pytest.raises(ValueError, match="responses must be strictly positive"):
        svyglm_taylor([0, 1, 2], None, [1, 1, 1], family="inverse.gaussian")


def test_quasi_and_negative_binomial_options():
    data = EXPECTED["nb_log_large_shape"]["data"]
    fit = svyglm_taylor(data["values"], data["covariates"], data["weights"], family="negative_binomial", theta=55)
    explicit = svyglm_taylor(data["values"], data["covariates"], data["weights"],
                            family="negative_binomial", link="log", theta=55)
    np.testing.assert_array_equal(fit.coefficients, explicit.coefficients)
    with pytest.raises(ValueError, match="only to the quasi"):
        svyglm_taylor([0, 1, 2], None, [1, 1, 1], family="gaussian", variance="constant")
    with pytest.raises(ValueError, match="variance must be one of"):
        svyglm_taylor([1, 2, 3], None, [1, 1, 1], family="quasi", variance="mu^9")
    with pytest.raises(ValueError, match="finite positive theta"):
        svyglm_taylor([1, 2, 3], None, [1, 1, 1], family="negative_binomial", theta=0)
