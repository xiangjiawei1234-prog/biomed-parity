from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from biomed_parity.imputation import pool_models, pool_d1
from biomed_parity.rms_logistic import fit_penalized_logistic


HERE = Path(__file__).resolve().parents[1] / "validation" / "pooled_imputation"
DATA = json.loads((HERE / "models.json").read_text())


def _check(result, expected, tol=1e-8):
    assert result.complete_df == expected["pooled"][0]["dfcom"]
    np.testing.assert_allclose(result.estimates, expected["estimates"], atol=tol, rtol=0)
    np.testing.assert_allclose(result.covariances, expected["covariances"], atol=tol, rtol=0)
    for fit, row in zip(result.marginal, expected["summary"], strict=True):
        np.testing.assert_allclose(
            [fit.qbar, fit.standard_error, fit.df, fit.statistic, fit.pvalue, fit.lower, fit.upper],
            [row[key] for key in ("estimate", "std.error", "df", "statistic", "p.value", "conf.low", "conf.high")],
            atol=tol, rtol=tol,
        )
    ref = pool_d1(expected["estimates"], expected["covariances"], contrast=np.eye(len(result.terms))[-2:],
                  complete_df=result.complete_df)
    assert result.d1(["x", "z"]).statistic == pytest.approx(ref.statistic, rel=tol, abs=tol)


def _native(data):
    fits = [fit_penalized_logistic(np.column_stack((x, data["z"])), data["status"]) for x in data["x"]]
    result = pool_models(iter(fits), parameter_names=["(Intercept)", "x", "z"])
    _check(result, data["logistic"])
    return fits


def test_native_models():
    fits = _native(DATA)
    with pytest.raises(ValueError, match="parameter_names"):
        pool_models(fits)
    with pytest.raises(ValueError, match="unique"):
        pool_models(fits, parameter_names=["x", "x", "z"])
    with pytest.raises(ValueError, match="full covariance"):
        pool_models([fits[0], replace(fits[1], covariance=None)], parameter_names=["a", "x", "z"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_models():
    run = subprocess.run(["Rscript", "--vanilla", str(HERE / "models.R")], capture_output=True,
                         text=True, check=True, timeout=60)
    _native(json.loads(run.stdout))


def test_named_and_unequal_df():
    def fit(names, values, df):
        return SimpleNamespace(covariates=names, coefficients=values, covariance=np.diag(values), residual_df=df)
    a = fit(["x", "z"], [1, 2], 22)
    b = fit(["z", "x"], [4, 3], 21)
    with pytest.raises(ValueError, match="complete_df"):
        pool_models([a, b])
    model = pool_models([a, b], complete_df=20)
    np.testing.assert_array_equal(model.estimate, [2, 3])
    np.testing.assert_array_equal(model.within_covariance, np.diag([2, 3]))
    with pytest.raises(ValueError, match="same terms"):
        pool_models([a, fit(["x", "w"], [2, 3], 22)])
    with pytest.raises(ValueError, match="unknown term"):
        model.d1(["w"])


def test_statsmodels_order_and_covariance():
    sm = pytest.importorskip("statsmodels.api")
    pd = pytest.importorskip("pandas")
    linear, logistic, cox = [], [], []
    for i, x in enumerate(DATA["x"]):
        frame = pd.DataFrame({"const": 1., "x": x, "z": DATA["z"]})
        if i % 2:
            frame = frame[["z", "const", "x"]]
        cox.append(sm.PHReg(np.array(DATA["time"]), frame.drop(columns="const"), status=np.array(DATA["status"])).fit())
        linear.append(sm.OLS(DATA["y"], frame).fit())
        logistic.append(sm.GLM(DATA["status"], frame, family=sm.families.Binomial()).fit(tol=1e-13))
    _check(pool_models(cox), DATA["cox"])
    _check(pool_models(linear), DATA["linear"])
    _check(pool_models(logistic), DATA["logistic"], 1e-6)
    with pytest.raises(ValueError, match="model family"):
        pool_models([linear[0], logistic[1]])


def test_lifelines_cox_order_and_df():
    lifelines = pytest.importorskip("lifelines")
    pd = pytest.importorskip("pandas")
    models = []
    for i, x in enumerate(DATA["x"]):
        frame = pd.DataFrame({"time": DATA["time"], "status": DATA["status"], "x": x, "z": DATA["z"]})
        if i % 2:
            frame = frame[["time", "status", "z", "x"]]
        models.append(lifelines.CoxPHFitter().fit(frame, "time", "status", fit_options={"precision": 1e-12}))
    _check(pool_models(models), DATA["cox"], 1e-6)
    robust = lifelines.CoxPHFitter().fit(frame, "time", "status", robust=True)
    with pytest.raises(ValueError, match="robust"):
        pool_models([models[0], robust])


def test_named_fine_gray_models():
    from biomed_parity.fine_gray_formula import fine_gray_formula

    status = np.array(DATA["status"])
    status[(status == 0) & (np.arange(len(status)) % 2 == 0)] = 2
    fits = [fine_gray_formula("Hist(t, status) ~ " + ("z + x" if i % 2 else "x + z"),
                              dict(t=DATA["time"], x=x, z=DATA["z"], status=status))
            for i, x in enumerate(DATA["x"])]
    with pytest.raises(ValueError, match="complete_df"):
        pool_models(fits)
    pooled = pool_models(fits, complete_df=np.inf)
    assert pooled.terms == ("x", "z")
    np.testing.assert_array_equal(pooled.estimates[1], fits[1].fit.coefficients[::-1])
    np.testing.assert_array_equal(pooled.covariances[1], fits[1].fit.covariance[::-1, ::-1])


def test_fit_axes_are_aligned_independently():
    class Covariance(np.ndarray):
        index = ["z", "x"]
        columns = ["x", "z"]

    cov = np.array([[.25, 2.], [1., .25]]).view(Covariance)
    model = SimpleNamespace(exog_names=["x", "z"])
    fit = SimpleNamespace(model=model, params=np.array([1., 2.]), cov_params=lambda: cov, df_resid=15)
    second = SimpleNamespace(model=model, params=np.array([3., 5.]), cov_params=lambda: cov, df_resid=15)
    result = pool_models([fit, second], parameter_names=["z", "x"])
    np.testing.assert_array_equal(result.estimate, [3.5, 2.])
    np.testing.assert_array_equal(result.within_covariance, [[2., .25], [.25, 1.]])


def _mixed_inputs(ref):
    groups = np.repeat(np.arange(20), 5)

    def center(v):
        values = np.reshape(v, (20, 5))
        return (values - values.mean(axis=1, keepdims=True)).ravel()

    for x in DATA["x"]:
        yield np.column_stack((np.ones(100), center(x), center(DATA["z"]))), ref["y"], groups


def _mixed_check(result, ref):
    np.testing.assert_allclose(result.estimates, ref["estimates"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(result.covariances, ref["covariances"], rtol=1e-5, atol=1e-7)
    for scalar, row in zip(result.marginal, ref["pooled"], strict=True):
        np.testing.assert_allclose([scalar.qbar, scalar.standard_error, scalar.df],
                                   [row["estimate"], row["se"], row["df"]], atol=1e-6, rtol=1e-5)


def _native_mixed(ref):
    from biomed_parity.lmekin import lmekin

    fits = [lmekin(y, x, np.eye(20)[groups], [np.eye(20)], method="REML")
            for x, y, groups in _mixed_inputs(ref)]
    _mixed_check(pool_models(fits, parameter_names=["const", "x", "z"], complete_df=97), ref)


def test_mixed_kernel_models():
    _native_mixed(json.loads((HERE / "mixed.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_mixed_models():
    run = subprocess.run(["Rscript", "--vanilla", str(HERE / "mixed.R"), str(HERE / "models.json")],
                         capture_output=True, text=True, check=True, timeout=60)
    _native_mixed(json.loads(run.stdout))


def test_statsmodels_mixed_fixed_effects():
    sm = pytest.importorskip("statsmodels.api")
    pd = pytest.importorskip("pandas")
    ref = json.loads((HERE / "mixed.json").read_text())
    fits = []
    for i, (x, y, groups) in enumerate(_mixed_inputs(ref)):
        frame = pd.DataFrame(x, columns=["const", "x", "z"])
        if i % 2:
            frame = frame[["x", "z", "const"]]
        fits.append(sm.MixedLM(y, frame, groups=groups).fit(reml=True, method="bfgs", gtol=1e-8))
    with pytest.raises(ValueError, match="complete_df"):
        pool_models(fits)
    _mixed_check(pool_models(fits, complete_df=97), ref)
