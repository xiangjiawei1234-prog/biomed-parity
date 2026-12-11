import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._cox import _RiskSets
from biomed_parity.coxme_covariance import coxme_covariance, coxme_covariance_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "coxme_covariance"
CASES = json.loads((REFERENCE / "laplace-expected.json").read_text())["cases"]


def _fit(case, **kwargs):
    args = case["time"], case["event"], case["x"]
    options = dict(kernel_scales=[case["scale"]], ties=case["ties"], **kwargs)
    if case["id"] == "entry_weighted_efron":
        return coxme_covariance_design(*args, case["z"], case["covariance_kernel"], start=case["start"],
                                       strata=case["stratum"], weights=case["weight"], offset=case["offset"],
                                       **options)
    return coxme_covariance(*args, case["group"], case["covariance_kernel"], **options)


def _check(case):
    base = _fit(case)
    assert base.refinement is None
    np.testing.assert_allclose(np.r_[base.coefficients, base.random_effects], case["parameters"], atol=5e-8, rtol=0)
    assert base.integrated_log_likelihood == pytest.approx(case["laplace"], abs=3e-7, rel=0)
    exact = case["correction"] + case["laplace"] - base.integrated_log_likelihood
    estimates = {}
    for method in ("direct", "control"):
        fit = _fit(case, refine_samples=8192, refine_method=method, random_state=24)
        result = fit.refinement
        assert result.method == method
        assert result.samples == 8192
        assert 1 <= result.effective_sample_size <= result.samples
        assert result.integrated_log_likelihood == fit.integrated_log_likelihood + result.correction
        np.testing.assert_array_equal(np.r_[fit.coefficients, fit.random_effects],
                                      np.r_[base.coefficients, base.random_effects])
        assert fit.integrated_log_likelihood == base.integrated_log_likelihood
        assert abs(result.correction - exact) < 3.5 * result.standard_error
        if case["package"]:
            r_estimate, r_error = case["package"][method]
            assert abs(r_estimate - case["correction"]) < 3.5 * r_error
            assert abs(r_estimate - result.correction) < 3.5 * np.hypot(r_error, result.standard_error)
        estimates[method] = result
    assert estimates["control"].standard_error < estimates["direct"].standard_error / 30
    reproducible = _fit(case, refine_samples=8192, random_state=24)
    assert reproducible.refinement == estimates["control"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_laplace_refinement_matches_r_quadrature(case):
    _check(case)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_batch_log_likelihood_matches_r_risk_sets(case):
    time, event, start, stratum, weight, offset = (
        np.asarray(case[name]) for name in ("time", "event", "start", "stratum", "weight", "offset")
    )
    design = np.column_stack((case["x"], case["z"]))
    draws = np.column_stack((np.full(len(case["probes"]), case["parameters"][0]), case["probes"]))
    sets = [_RiskSets.build(time, event, design, weight, np.flatnonzero(stratum == group),
                            entry=start if case["ties"] == "efron" else None, offset=offset)
            for group in np.unique(stratum)]
    actual = sum(risk.log_likelihood_many(draws, case["ties"]) for risk in sets)
    np.testing.assert_allclose(actual, case["probe_loglik"], atol=2e-13, rtol=0)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_laplace_refinement_matches_live_r():
    env = os.environ.copy()
    library = env.get("BIOMED_COXME_REFERENCE_LIB")
    if library:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (library, env.get("R_LIBS_USER"))))
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "laplace-refinement.R")],
                         capture_output=True, text=True, check=True, env=env, timeout=120)
    for case in json.loads(run.stdout)["cases"]:
        _check(case)


def test_laplace_refinement_requires_a_variance_estimable_number_of_draws():
    with pytest.raises(ValueError, match="at least two"):
        _fit(CASES[0], refine_samples=1)
