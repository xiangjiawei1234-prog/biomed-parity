import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_ndtr

from biomed_parity.jomo_substantive import (
    SubstantiveModelOptions,
    impute_substantive_glm,
    impute_substantive_linear,
    impute_substantive_ordinal,
)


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


def _ordinal_design(values):
    return _design(values)[:, 1:]


def _ordinal_fit(values, outcomes):
    matrix = _ordinal_design(values)
    width = matrix.shape[1]
    levels = outcomes.astype(int)
    count = int(levels.max()) + 1

    def objective(parameters):
        if np.any(np.abs(parameters[width + 1:]) > 25):
            return np.inf, np.zeros_like(parameters)
        gaps = np.exp(parameters[width + 1:])
        thresholds = parameters[width] + np.r_[0, np.cumsum(gaps)]
        edges = np.r_[-np.inf, thresholds, np.inf]
        fitted = np.einsum("ni,i->n", matrix, parameters[:width])
        lower, upper = edges[levels] - fitted, edges[levels + 1] - fitted
        upper_tail = lower > 0
        hi = log_ndtr(np.where(upper_tail, -lower, upper))
        lo = log_ndtr(np.where(upper_tail, -upper, lower))
        log_probability = hi + np.log(-np.expm1(lo - hi))
        density_lo = np.exp(-.5 * lower ** 2 - .5 * np.log(2 * np.pi) - log_probability)
        density_hi = np.exp(-.5 * upper ** 2 - .5 * np.log(2 * np.pi) - log_probability)
        grad_coefficient = np.einsum("ni,n->i", matrix, density_hi - density_lo)
        grad_cuts = (np.bincount(levels, weights=density_lo, minlength=count)[1:]
                     - np.bincount(levels, weights=density_hi, minlength=count)[:-1])
        tail = np.cumsum(grad_cuts[::-1])[::-1]
        return -log_probability.sum(), np.r_[grad_coefficient, tail[0], tail[1:] * gaps]

    initial = np.r_[np.zeros(width), -.5, np.full(count - 2, -.3)]
    fit = minimize(objective, initial, method="BFGS", jac=True)
    assert np.linalg.norm(fit.jac, ord=np.inf) < 1e-4
    return np.r_[fit.x[:width], fit.x[width] + np.r_[0, np.exp(fit.x[width + 1:]).cumsum()]]


def _compare(reference):
    data = reference["data"]
    label = {"control": 0., "active": 1., None: np.nan}
    outcome_labels = reference.get("outcome_labels", [])
    ordinal, binomial = len(outcome_labels) > 2, len(outcome_labels) == 2
    outcome_label = {None: np.nan} | {name: float(j) for j, name in enumerate(outcome_labels)}
    y = np.asarray([outcome_label[v] for v in data["outcome"]] if outcome_labels else data["outcome"], dtype=float)
    x = np.column_stack((np.asarray(data["exposure"], dtype=float), [label[v] for v in data["arm"]], data["adjustment"]))
    options = SubstantiveModelOptions(burn_in=2700, thin=38)
    if ordinal:
        result = impute_substantive_ordinal(y, x, _ordinal_design, outcome_levels=range(len(outcome_labels)),
                                             category_levels={1: [0, 1]}, options=options, m=336, seed=428)
    else:
        sampler = impute_substantive_glm if binomial else impute_substantive_linear
        result = sampler(y, x, _design, category_levels={1: [0, 1]}, options=options, m=336, seed=428)
    missing_y, missing_x = np.isnan(y), np.isnan(x)
    np.testing.assert_array_equal(result.outcomes[:, ~missing_y], np.broadcast_to(y[~missing_y], (336, (~missing_y).sum())))
    np.testing.assert_array_equal(result.covariates[:, ~missing_x], np.broadcast_to(x[~missing_x], (336, (~missing_x).sum())))
    assert np.isin(result.covariates[:, :, 1], [0, 1]).all()
    assert (result.residual_variance > 0).all()
    coefficients, variances = [], []
    for values, response in zip(result.covariates, result.outcomes, strict=True):
        if ordinal:
            coefficients.append(_ordinal_fit(values, response))
        elif binomial:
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
    elif ordinal:
        assert np.isin(outcomes, np.arange(len(outcome_labels))).all() and (result.residual_variance == 1.).all()
        assert np.all(np.diff(result.thresholds, axis=1) > 0)
        response_product = outcomes == len(outcome_labels) - 1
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


@pytest.mark.parametrize("fixture", ["expected.json", "expected-probit.json", "expected-ordinal.json"],
                         ids=["gaussian", "binomial", "ordinal"])
def test_substantive_models_match_r_reference(fixture):
    _compare(json.loads((REFERENCE / fixture).read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
@pytest.mark.parametrize("script", ["oracle.R", "probit.R", "ordinal.R"], ids=["gaussian", "binomial", "ordinal"])
def test_substantive_models_match_live_jomo(script):
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / script)], check=True, capture_output=True,
                            text=True)
    _compare(json.loads(result.stdout))


def test_substantive_ordinal_preserves_explicit_level_order_without_predictor_effects():
    x = np.linspace(-1, 1, 36)[:, None]
    y = np.tile([10., 4., 120.], 12)
    y[1::5] = np.nan
    x[::4] = np.nan
    options = SubstantiveModelOptions(burn_in=25, thin=2)
    result = impute_substantive_ordinal(y, x, lambda values: values[:, :0], outcome_levels=[10, 4, 120],
                                         options=options, m=3, seed=66)
    known = np.isfinite(y)
    np.testing.assert_array_equal(result.outcomes[:, known], np.broadcast_to(y[known], (3, known.sum())))
    assert result.coefficients.shape == (3, 0) and np.isin(result.outcomes, (10, 4, 120)).all()
    assert (np.diff(result.thresholds, axis=1) > 0).all()
    with pytest.raises(ValueError, match="omit the intercept"):
        impute_substantive_ordinal(y, x, lambda values: np.ones((len(values), 1)), outcome_levels=[10, 4, 120],
                                   options=options, m=1, seed=66)
