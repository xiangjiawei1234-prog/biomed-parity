import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

from biomed_parity._cox import _RiskSets, _fit_likelihood
from biomed_parity.jomo_substantive import SubstantiveModelOptions
from biomed_parity.jomo_substantive_cox import _CoxImputationRisk, impute_substantive_cox


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "jomo_substantive_cox"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _design(x):
    exposure, arm, adjustment = x.T
    return np.column_stack((exposure, arm, exposure ** 2, adjustment, exposure * arm))


def _inputs(reference):
    data = reference["data"]
    code = {"control": 0., "active": 1., None: np.nan}
    x = np.column_stack((np.asarray(data["exposure"], dtype=float), [code[value] for value in data["arm"]],
                         data["adjustment"]))
    return np.asarray(data["time"]), np.asarray(data["status"], dtype=bool), x


@pytest.mark.parametrize("sequential", [False, True], ids=["breslow", "sequential"])
def test_proposed_cox_likelihood_updates_all_affected_risk_sets(sequential):
    time = np.array([1., 1., 1., 2., 3., 4.])
    event = np.array([True, True, False, True, False, True])
    eta = np.array([.2, 1., -.3, .7, 2., -.6])
    risk = _CoxImputationRisk(time, event, sequential)

    def likelihood(prior):
        actual = 0.
        for row in np.flatnonzero(event):
            eligible = np.arange(len(time)) >= row if sequential else time >= time[row]
            actual += prior[row] - logsumexp(prior[eligible])
        return actual

    for row, candidate in [(0, .8), (1, -2.), (4, -40.), (5, 42.)]:
        changed = eta.copy()
        changed[row] = candidate
        difference = likelihood(changed) - likelihood(eta)
        assert not risk.accept(eta, np.array([row]), np.array([candidate]), np.array([difference + 1e-10]))[0]
        assert risk.accept(eta, np.array([row]), np.array([candidate]), np.array([difference - 1e-10]))[0]
        np.testing.assert_array_equal(eta, changed)


@pytest.fixture(scope="module")
def cox_moments():
    time, event, x = _inputs(EXPECTED)
    indices = np.arange(len(time))
    draws = 240
    result = impute_substantive_cox(time[::-1], event[::-1], x[::-1], _design, category_levels={1: [0, 1]},
                                   options=SubstantiveModelOptions(burn_in=2400, thin=42), m=draws, seed=6913)
    covariates = result.covariates[:, ::-1]
    missing = np.isnan(x)
    assert np.isfinite(covariates).all()
    np.testing.assert_array_equal(covariates[:, ~missing], np.broadcast_to(x[~missing], (draws, (~missing).sum())))
    marker, treatment, _ = covariates.transpose(2, 0, 1)
    missing_exposure, missing_treatment = missing[:, 0], missing[:, 1]
    fitted = []
    for values in covariates:
        risk = _RiskSets.build(time, event, _design(values), np.ones(len(time)), indices)
        coef, loglik, _, _ = _fit_likelihood([risk], 5, "breslow")
        fitted.append(np.r_[coef, loglik])
    moments = np.column_stack((
        marker[:, missing_exposure].mean(axis=1), (marker[:, missing_exposure] ** 2).mean(axis=1),
        (marker * event)[:, missing_exposure].mean(axis=1), (marker * np.log1p(time))[:, missing_exposure].mean(axis=1),
        treatment[:, missing_treatment].mean(axis=1), (treatment * marker)[:, missing_treatment].mean(axis=1),
        (treatment * event)[:, missing_treatment].mean(axis=1), fitted,
    ))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    return moments.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(len(batches))


def _compare(moments, reference):
    mean, mcse = moments
    np.testing.assert_array_less(abs(mean - reference["expected"]) / np.hypot(mcse, reference["mcse"]), 4.)


def test_cox_substantive_imputation_matches_saved_jomo_moments(cox_moments):
    _compare(cox_moments, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_cox_substantive_imputation_matches_live_jomo(cox_moments):
    library = os.environ.get("BIOMED_JOMO_COX_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_JOMO_COX_REFERENCE_LIB to the isolated jomo Cox reference library")
    libraries = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True, env=dict(os.environ, R_LIBS_USER=libraries))
    reference = json.loads(result.stdout)
    for actual, saved in zip(_inputs(reference), _inputs(EXPECTED), strict=True):
        np.testing.assert_allclose(actual, saved, rtol=1e-13, atol=1e-14)
    _compare(cox_moments, reference)
