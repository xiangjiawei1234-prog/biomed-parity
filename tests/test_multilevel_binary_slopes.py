import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._multilevel_logistic import _LaplaceMixedLogistic
from biomed_parity.chained_imputation import mice_impute
from biomed_parity.multilevel_binary import (
    BinaryRandomSlopeFit, TwoLevelBinaryOptions, _prepare_binary, impute_two_level_binary,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_binary_slopes"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
INTERCEPT_CASES = json.loads((REFERENCE / "intercept-cases.json").read_text())


def _prepare(reference):
    source = reference["input"]
    return (
        np.asarray(source["y"], dtype=float), np.asarray(source["predictors"]),
        np.asarray(source["types"]), np.asarray(source["where"]),
    )


def _assert_fit(reference, intercept=True):
    y, x, types, where = _prepare(reference)
    fit, _, _ = _prepare_binary(y, x, types, np.isfinite(y), where, TwoLevelBinaryOptions(intercept=intercept))
    assert isinstance(fit, BinaryRandomSlopeFit)
    for name, value in reference["fit"].items():
        np.testing.assert_allclose(getattr(fit, name), value, rtol=1e-4, atol=3e-5, err_msg=name)


def _assert_moments(case, reference, strategy):
    y, x, types, where = _prepare(reference)
    samples = impute_two_level_binary(y, x, types, where=where,
                                     options=TwoLevelBinaryOptions(strategy, intercept=case.get("intercept", True)),
                                     m=3000, seed=1909)
    assert samples.shape == (3000, int(where.sum()))
    assert np.isin(samples, (0., 1.)).all()
    moments = reference["distribution"][strategy]
    estimated_mean, known_mean = samples.mean(axis=0), np.asarray(moments["mean"])
    mean_error = np.sqrt(samples.var(axis=0, ddof=1) / len(samples) + known_mean * (1 - known_mean) / case["draws"])
    assert np.all(abs(estimated_mean - known_mean) <= 5 * mean_error + 1e-12)
    centered = samples - estimated_mean
    products = centered[:, :, None] * centered[:, None, :]
    covariance_error = np.hypot(products.std(axis=0, ddof=1) / np.sqrt(len(samples)), moments["covariance_se"])
    assert np.all(abs(np.cov(samples, rowvar=False) - moments["covariance"]) <= 5 * covariance_error + 1e-12)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_random_slope_fit_matches_glmer(case):
    _assert_fit(EXPECTED[case["id"]])


@pytest.mark.parametrize("strategy", ["laplace", "eb", "marginal"])
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_random_slope_imputation_moments_match_r(case, strategy):
    _assert_moments(case, EXPECTED[case["id"]], strategy)


@pytest.mark.parametrize("case", INTERCEPT_CASES, ids=lambda case: case["id"])
def test_random_slope_design_without_an_automatic_intercept(case):
    expected = json.loads((REFERENCE / "intercept-expected.json").read_text())["results"][case["id"]]
    _assert_fit(expected, intercept=False)
    _assert_moments(case, expected, "laplace")


def test_chain_passes_the_explicit_design_to_two_level_binary():
    reference = json.loads((REFERENCE / "intercept-expected.json").read_text())["results"]["no_intercept_two_slopes"]
    y, x, types, where = _prepare(reference)
    data = np.column_stack((x, y))
    predictors = np.zeros((data.shape[1], data.shape[1]), dtype=int)
    predictors[-1, :-1] = types
    requested = np.zeros(data.shape, dtype=bool)
    requested[:, -1] = where
    result = mice_impute(
        data, methods=[None] * x.shape[1] + ["2l.bin"], predictor_matrix=predictors, where=requested,
        two_level_options={x.shape[1]: TwoLevelBinaryOptions(intercept=False)}, m=2, iterations=2, seed=162,
    )
    assert np.isin(result.completed[:, where, -1], [0, 1]).all()
    np.testing.assert_array_equal(result.completed[:, np.isfinite(y), -1], np.tile(y[np.isfinite(y)], (2, 1)))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_random_slope_imputation_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        reference = live[case["id"]]
        _assert_fit(reference)
        _assert_moments(case, reference, "laplace")
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "intercept-cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(result.stdout)["results"]
    for case in INTERCEPT_CASES:
        reference = live[case["id"]]
        _assert_fit(reference, intercept=False)
        _assert_moments(case, reference, "laplace")


def test_laplace_joint_gradient_matches_centered_differences():
    rng = np.random.default_rng(724)
    n = 136
    x = np.column_stack((np.ones(n), rng.normal(size=(n, 3))))
    y = rng.integers(0, 2, n)
    model = _LaplaceMixedLogistic(x, x[:, :3], y, np.repeat(np.arange(17), 8), np.arange(0, n, 8))
    parameters = np.array([.2, -.3, .45, .52, 1.2, -.7, .9, .3, .4, .55])
    step = 1e-5
    numerical = [(model.objective(parameters + delta)[0] - model.objective(parameters - delta)[0]) / (2 * step)
                 for delta in np.eye(len(parameters)) * step]
    np.testing.assert_allclose(model.objective(parameters)[1], numerical, rtol=2e-7, atol=2e-8)


def test_variable_order_and_chain_integration_for_random_slope():
    y, x, types, where = _prepare(EXPECTED["correlated_slope"])
    order = [0, 2, 1, 3]
    observed = np.isfinite(y)
    fit, _, _ = _prepare_binary(y, x, types, observed, where, TwoLevelBinaryOptions())
    reordered, _, _ = _prepare_binary(y, x[:, order], types[order], observed, where, TwoLevelBinaryOptions())
    np.testing.assert_allclose(reordered.coefficients, fit.coefficients[order], rtol=1e-7, atol=3e-8)
    np.testing.assert_allclose(reordered.random_covariance, fit.random_covariance, rtol=1e-7, atol=3e-8)
    predictors = np.zeros((x.shape[1] + 1, x.shape[1] + 1), dtype=int)
    predictors[-1, :-1] = types[order]
    result = mice_impute(
        np.column_stack((x[:, order], y)), methods=[None] * x.shape[1] + ["2l.bin"],
        predictor_matrix=predictors, m=2, iterations=2, seed=971,
    )
    completed = result.completed[:, :, -1]
    np.testing.assert_array_equal(completed[:, observed], np.broadcast_to(y[observed], (2, observed.sum())))
    assert np.isin(completed[:, ~observed], (0., 1.)).all()
