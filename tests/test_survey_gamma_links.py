import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_glm import svyglm
from biomed_parity.survey_glm_taylor import svyglm_taylor
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_gamma_links"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _fit(case, reference, **overrides):
    data = reference["data"]
    options = {name: case[name] for name in ("intercept", "start", "rescale") if name in case}
    options.update(family="gamma", link=case["link"], offset=data["offset"], subset=data["subset"],
                   epsilon=1e-12, maxit=90)
    options.update(overrides)
    if case["design"] == "taylor":
        return svyglm_taylor(data["values"], data["covariates"], data["weights"],
                            case_weights=data["case_weights"], psu=data.get("psu"), strata=data.get("strata"),
                            fpc=data.get("fpc"), **options)
    design = svrepdesign(data["repweights"], data["weights"], type="other", scale=case["scale"],
                         rscales=data["rscales"], combined_weights=case.get("combined", False),
                         mse=case.get("mse", False))
    return svyglm(data["values"], data["covariates"], design, **options)


def _check(case, reference):
    fit = _fit(case, reference)
    if case.get("halving"):
        assert any("step size truncated" in warning for warning in reference["warnings"])
        assert np.all(fit.fitted_values > 0)
    np.testing.assert_array_equal(fit.included, reference["fit"]["included"])
    for field, target in reference["fit"].items():
        np.testing.assert_allclose(getattr(fit, field), target, atol=4e-9, rtol=3e-8, err_msg=field)
    if case["design"] != "taylor":
        return
    assert fit.link == case["link"]
    new = reference["prediction"]
    for scale, offset, field in (("link", None, "link"), ("response", None, "response"),
                                 ("response", new["offset"], "shifted_response")):
        point = fit.predict(new["covariates"], offset=offset, type=scale, vcov=True)
        np.testing.assert_allclose(point.estimate, new[field]["estimate"], atol=3e-10, rtol=3e-9)
        np.testing.assert_allclose(point.covariance, new[field]["covariance"], atol=4e-9, rtol=3e-8)
        independent = fit.predict(new["covariates"], offset=offset, type=scale)
        np.testing.assert_allclose(independent.standard_errors, point.standard_errors, atol=2e-15, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_matches_recorded_gamma_links(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_matches_live_survey_gamma_links():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            check=True, capture_output=True, text=True, timeout=45)
    reference = json.loads(result.stdout)["results"]
    for case in CASES:
        _check(case, reference[case["id"]])


def test_infeasible_first_update_requires_a_feasible_start():
    case = next(c for c in CASES if c.get("stress"))
    reference = EXPECTED[case["id"]]
    with pytest.raises(ValueError, match="first step is infeasible"):
        _fit(case, reference, start=None)
    with pytest.raises(ValueError, match="start must produce finite positive means"):
        _fit(case, reference, start=[-1., 0.])
    with pytest.raises(ValueError, match="one finite value per model coefficient"):
        _fit(case, reference, start=[3.])
    assert np.all(_fit(case, reference).fitted_values > 0)


@pytest.mark.parametrize("link", ["identity", "inverse"])
def test_intercept_mean_has_closed_form_in_both_designs(link):
    values = np.array([1.2, 1.8, 2.6, 1.1, 3.8])
    weights = np.array([.8, 1.4, 2.7, 1.2, .9])
    replicate_weights = np.column_stack((np.roll(weights, 1), np.roll(weights, 2), np.roll(weights, 3)))
    design = svrepdesign(replicate_weights, weights, type="other", mse=True)
    fit = svyglm(values, None, design, family="gamma", link=link, epsilon=1e-12)
    taylor = svyglm_taylor(values, None, weights, family="gamma", link=link, epsilon=1e-12)
    means = np.average(values, weights=weights)
    rep_means = np.average(np.broadcast_to(values[:, None], replicate_weights.shape), weights=replicate_weights, axis=0)
    np.testing.assert_allclose(fit.coefficients, [means if link == "identity" else 1 / means], atol=6e-10)
    np.testing.assert_allclose(fit.coefficients, taylor.coefficients, atol=1e-12)
    np.testing.assert_allclose(fit.replicate_estimates[:, 0], rep_means if link == "identity" else 1 / rep_means,
                               atol=6e-10)
    np.testing.assert_allclose(taylor.fitted_values, means, atol=6e-10)


def test_family_link_validation():
    with pytest.raises(ValueError, match="link for gamma"):
        svyglm_taylor([1, 2], None, [1, 1], family="gamma", link="sqrt")
    with pytest.raises(ValueError, match="link for poisson must be log"):
        svyglm_taylor([1, 2], None, [1, 1], family="poisson", link="inverse")
