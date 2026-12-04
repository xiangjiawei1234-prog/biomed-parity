import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr

from biomed_parity.jomo_substantive import SubstantiveModelOptions, impute_substantive_glm, impute_substantive_linear


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "jomo_substantive"


def _design(values):
    exposure, arm, adjustment = values.T
    return np.column_stack((np.ones(len(values)), exposure, arm, exposure ** 2, adjustment, exposure * arm))


def _probit_fit(values, outcomes):
    matrix = _design(values) * (2 * outcomes[:, None] - 1)

    def objective(coefficient):
        signed = np.einsum("ni,i->n", matrix, coefficient)
        log_probability = log_ndtr(signed)
        slope = np.exp(-.5 * signed ** 2 - .5 * np.log(2 * np.pi) - log_probability)
        return -log_probability.sum(), -np.einsum("ni,n->i", matrix, slope)

    fit = minimize(objective, np.zeros(matrix.shape[1]), method="BFGS", jac=True)
    assert np.linalg.norm(fit.jac, ord=np.inf) < 1e-4
    return fit.x


def _compare(reference):
    data = reference["data"]
    label = {"control": 0., "active": 1., None: np.nan}
    binomial = "outcome_labels" in reference
    outcome_label = {"no": 0., "yes": 1., None: np.nan}
    y = np.asarray([outcome_label[v] for v in data["outcome"]] if binomial else data["outcome"], dtype=float)
    x = np.column_stack((np.asarray(data["exposure"], dtype=float), [label[v] for v in data["arm"]], data["adjustment"]))
    sampler = impute_substantive_glm if binomial else impute_substantive_linear
    result = sampler(y, x, _design, category_levels={1: [0, 1]},
                     options=SubstantiveModelOptions(burn_in=2700, thin=38), m=336, seed=428)
    missing_y, missing_x = np.isnan(y), np.isnan(x)
    np.testing.assert_array_equal(result.outcomes[:, ~missing_y], np.broadcast_to(y[~missing_y], (336, (~missing_y).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~missing_x], np.broadcast_to(x[~missing_x], (336, (~missing_x).sum())))
    assert np.isin(result.covariates[:, :, 1], [0, 1]).all()
    assert (result.residual_variance > 0).all()
    coefficients, variances = [], []
    for values, response in zip(result.covariates, result.outcomes, strict=True):
        if binomial:
            coefficients.append(_probit_fit(values, response))
        else:
            coef, rss, rank, _ = np.linalg.lstsq(_design(values), response, rcond=None)
            coefficients.append(coef)
            variances.append(rss[0] / (len(y) - rank))
    exposure = result.covariates[:, :, 0]
    arm = result.covariates[:, :, 1]
    mx, ma = missing_x[:, 0], missing_x[:, 1]
    outcomes = result.outcomes
    if binomial:
        assert np.isin(outcomes, [0, 1]).all() and (result.residual_variance == 1.).all()
        response_product = outcomes * arm
    else:
        response_product = outcomes ** 2
    moments = np.column_stack((
        exposure[:, mx].mean(axis=1), (exposure[:, mx] ** 2).mean(axis=1),
        (exposure * outcomes)[:, mx & ~missing_y].mean(axis=1), arm[:, ma].mean(axis=1),
        (arm * exposure)[:, ma].mean(axis=1), outcomes[:, missing_y].mean(axis=1),
        response_product[:, missing_y].mean(axis=1), (outcomes * exposure)[:, missing_y].mean(axis=1), coefficients,
    ))
    if variances:
        moments = np.column_stack((moments, variances))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    error = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), reference["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - reference["expected"]) / error, 4.)


@pytest.mark.parametrize("fixture", ["expected.json", "expected-probit.json"], ids=["gaussian", "binomial"])
def test_substantive_models_match_r_reference(fixture):
    _compare(json.loads((REFERENCE / fixture).read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
@pytest.mark.parametrize("script", ["oracle.R", "probit.R"], ids=["gaussian", "binomial"])
def test_substantive_models_match_live_jomo(script):
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / script)], check=True, capture_output=True,
                            text=True)
    _compare(json.loads(result.stdout))
