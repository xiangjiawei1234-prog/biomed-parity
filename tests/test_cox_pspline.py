import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.cox_pspline import fit_cox_pspline, pspline_basis
from biomed_parity.cox_zph import cox_zph

REF = Path(__file__).resolve().parents[1] / "validation" / "cox_pspline"
CASES = json.loads((REF / "expected.json").read_text())


def _check(d):
    x = None if d["x"] is None else np.asarray(d["x"])[:, None]
    fit = fit_cox_pspline(d["time"], d["event"], d["z"], covariates=x, eps=1e-11,
                          df=d["target"] if d["theta"] is None else None, theta=d["theta"],
                          degree=d["degree"], nterm=d["nterm"], boundary=d["boundary"], ties=d["ties"])
    for output, key in [(fit.basis(d["z"]), "basis"), (fit.coefficients, "beta"),
                        (fit.effective_df, "df"), (fit.penalty.ravel(), "penalty")]:
        np.testing.assert_allclose(output, d[key], atol=1e-8, rtol=0)
    if d["history"]:
        np.testing.assert_allclose(fit.history, d["history"], atol=1e-9, rtol=0)
    else:
        assert fit.theta == d["theta"]
    newx = None if d["newx"] is None else np.asarray(d["newx"])[:, None]
    lp, se = fit.predict(d["grid"], covariates=newx)
    np.testing.assert_allclose(lp, d["pred"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(se, d["se"], atol=1e-8, rtol=0)
    p = len(fit.coefficients)
    terms = {"spline": list(range(p))} if x is None else {"x": [0], "spline": list(range(1, p))}
    test = cox_zph(d["time"], d["event"], fit.design, ties=d["ties"], terms=terms,
                   penalty=fit.penalty, coefficients=fit.coefficients)
    np.testing.assert_allclose(test.table, d["table"], atol=1e-8, rtol=0)


@pytest.mark.parametrize("case", CASES)
def test_pspline(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _check(d)


def test_linear_tail():
    basis = pspline_basis([-2, -1, 0, 1, 2, 3], boundary=(0, 1))
    np.testing.assert_allclose(np.diff(basis[:3], n=2, axis=0), 0, atol=1e-13)
    np.testing.assert_allclose(np.diff(basis[3:], n=2, axis=0), 0, atol=1e-13)


@pytest.mark.parametrize("kw", [dict(df=2, theta=.2), dict(theta=1), dict(nterm=2), dict(df=1),
                                dict(degree=0), dict(boundary=[1, 1]), dict(ties="bad"),
                                dict(covariates=[[1]]), dict(max_steps=0), dict(tolerance=0)])
def test_invalid(kw):
    d = CASES[0]
    with pytest.raises(ValueError):
        fit_cox_pspline(d["time"], d["event"], d["z"], **kw)


def _aic(d):
    fit = fit_cox_pspline(d["time"], d["event"], d["z"], covariates=np.asarray(d["x"])[:, None],
                          df=0, corrected=d["corrected"], eps=1e-11, max_steps=20)
    np.testing.assert_allclose(fit.history, d["history"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.coefficients, d["beta"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fit.effective_df, d["df"], atol=1e-8, rtol=0)
    assert fit.log_likelihood == pytest.approx(d["loglik"], abs=1e-8)
    assert fit.theta == fit.history[-1, 0]


@pytest.mark.parametrize("case", json.loads((REF / "aic.json").read_text()))
def test_information_criterion(case):
    _aic(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_aic_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "aic.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _aic(d)


def test_failed_search_and_mismatched_new_design():
    d = CASES[0]
    args = d["time"], d["event"], d["z"]
    with pytest.raises(ArithmeticError):
        fit_cox_pspline(*args, max_steps=1)
    with pytest.raises(ValueError):
        fit_cox_pspline(*args, df=3, corrected=True)
    fit = fit_cox_pspline(*args, theta=.5)
    with pytest.raises(ValueError):
        fit.predict([1, 2], covariates=[[1], [2]])


def _multiple(d):
    from biomed_parity.cox_pspline import PSplineTerm, fit_cox_psplines

    x = PSplineTerm(d["x"], theta=.6, nterm=8) if d["fixed"] else PSplineTerm(d["x"], df=3)
    terms = {"x": x, "z": PSplineTerm(d["z"])}
    fit = fit_cox_psplines(d["time"], d["event"], terms, covariates=np.asarray(d["w"])[:, None],
                            entry=d["entry"], weights=d["weights"], strata=d["strata"],
                            offset=d["offset"], eps=1e-11, max_steps=20)
    new = {"z": [2, -2, 1, 4], "x": [-4, -1, 1, 2]}
    pred, se = fit.predict(new, covariates=np.array([1, 2, 0, -1])[:, None], offset=d["newoff"])
    for v, key in [(fit.coefficients, "beta"), (fit.effective_df, "df"), (pred, "pred"),
                   (se, "se"), (fit.terms["z"].history, "second"), (fit.log_likelihood, "loglik")]:
        np.testing.assert_allclose(v, d[key], atol=1e-8, rtol=0)
    if d["first"]:
        np.testing.assert_allclose(fit.terms["x"].history, d["first"], atol=1e-8, rtol=0)
    else:
        assert fit.terms["x"].theta == .6
    with pytest.raises(ValueError):
        fit.predict({"x": [1]})
    with pytest.raises(ValueError):
        fit.predict(new, covariates=np.ones((4, 1)), offset=[0])


@pytest.mark.parametrize("case", json.loads((REF / "multiple.json").read_text()))
def test_multiple(case):
    _multiple(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_multiple_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "multiple.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _multiple(d)
