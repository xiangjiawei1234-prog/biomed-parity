import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.cox_frailty import fit_cox_frailty, cox_zph_frailty

REF = Path(__file__).resolve().parents[1] / "validation" / "cox_frailty"
CASES = json.loads((REF / "expected.json").read_text())


def _check(d):
    args = d["time"], d["event"], d["x"], d["group"]
    options = dict(weights=d["weights"], entry=d["entry"], strata=d["site"], ties=d["ties"])
    fit = fit_cox_frailty(*args, theta=d["theta"], family=d["family"], tdf=d["tdf"], sparse=d["sparse"], **options)
    tol = 3e-7 if d["sparse"] else 1e-9
    for value, key in [(fit.coefficients, "beta"), (fit.random_effects, "random"),
                       (fit.covariance, "covariance"), (fit.sampling_covariance, "sampling"),
                       (fit.random_variance, "fvar"), (fit.effective_df, "df"),
                       ([fit.null_log_likelihood, fit.log_likelihood], "loglik"),
                       (fit.penalty, "penalty")]:
        np.testing.assert_allclose(value, np.asarray(d[key], float), atol=tol, rtol=0)
    if fit.theta == 0:
        np.testing.assert_allclose(fit.predict(d["x"], d["group"]), fit.predict(d["x"]))
    if d["corrected"] is not None:
        assert fit.corrected_log_likelihood == pytest.approx(d["corrected"], abs=1e-9)
        assert np.exp(fit.random_effects).mean() == pytest.approx(1., abs=1e-12)
    elif d["family"] == "t":
        b = fit.random_effects
        assert abs(np.sum(b/(fit.theta*(d["tdf"]-2)+b*b))) < 1e-9
    elif fit.theta > 0:
        assert fit.random_effects.mean() == pytest.approx(0., abs=1e-12)
    if d["table"]:
        np.testing.assert_allclose(cox_zph_frailty(fit, *args, **options).table, d["table"], atol=tol, rtol=0)


@pytest.mark.parametrize("d", CASES)
def test_shared(d):
    _check(d)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _check(d)


@pytest.mark.parametrize("family", ["gamma", "gaussian"])
def test_modes_agree(family):
    d = CASES[0]
    args = d["time"], d["event"], d["x"], d["group"]
    a, b = (fit_cox_frailty(*args, theta=.45, family=family, sparse=s) for s in [False, True])
    np.testing.assert_allclose(a.predict(*args[2:]), b.predict(*args[2:]), rtol=0, atol=1e-9)
    assert not np.allclose(a.covariance, b.covariance)
    with pytest.raises(ValueError):
        a.predict([[1, 2]], [11])


@pytest.mark.parametrize("option", [dict(weights=[0]), dict(theta=-1), dict(theta=np.inf), dict(family="unknown"), dict(family="t", tdf=2),
                                    dict(entry=CASES[0]["time"]), dict(sparse=1), dict(ties="exact")])
def test_bad_input(option):
    d = CASES[0]
    with pytest.raises(ValueError):
        fit_cox_frailty(d["time"], d["event"], d["x"], d["group"], **(dict(theta=.4) | option))


def _search(d):
    fit = fit_cox_frailty(d["time"], d["event"], np.array(d["x"])[:, None], d["group"],
                          family=d["family"], sparse=d["sparse"])
    assert fit.theta == pytest.approx(d["history"][-1][0], abs=2e-7)
    tol = 4e-7 if d["sparse"] else 1e-9
    np.testing.assert_allclose(fit.coefficients, d["beta"], atol=tol, rtol=0)
    np.testing.assert_allclose(fit.random_effects, d["random"], atol=tol, rtol=0)
    np.testing.assert_allclose(fit.effective_df, d["df"], atol=tol, rtol=0)
    path_tol = 3e-6 if d["family"] == "gaussian" and d["sparse"] else 1e-8
    np.testing.assert_allclose(fit.history, d["history"], atol=path_tol, rtol=0)


@pytest.mark.parametrize("case", json.loads((REF / "search.json").read_text()))
def test_estimated_variance(case):
    _search(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_search_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "search.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _search(d)


def test_search_limit():
    d = CASES[0]
    with pytest.raises(ArithmeticError):
        fit_cox_frailty(d["time"], d["event"], d["x"], d["group"], max_steps=1)


def _criterion(d):
    criterion = None if d["target"] else ("aicc" if d["corrected"] else "aic")
    fit = fit_cox_frailty(d["time"], d["event"], np.array(d["x"])[:, None], d["group"],
                          family=d["family"], sparse=d["sparse"], df=d["target"], criterion=criterion, tdf=d["tdf"])
    tol = 1e-9 if not d["sparse"] else (2e-7 if d["target"] else 5e-6)
    # The sparse t AICc maximizer moves slightly on a flat part of the profile.
    # Check the criterion itself separately from the chosen variance.
    theta_tol = 1e-5 if d["family"] == "t" and d["corrected"] and d["sparse"] else tol
    expected = np.asarray(d["history"])
    np.testing.assert_allclose(fit.history[:, 0], expected[:, 0], atol=theta_tol, rtol=0)
    np.testing.assert_allclose(fit.history[:, 1:], expected[:, 1:], atol=tol, rtol=0)
    if theta_tol != tol:
        np.testing.assert_allclose(fit.history[:, -1], expected[:, -1], atol=1e-6, rtol=0)
    for output, key in [(fit.coefficients, "beta"),
                        (fit.random_effects, "random"), (fit.effective_df, "df")]:
        np.testing.assert_allclose(output, d[key], atol=tol, rtol=0)
    assert fit.history[-1, 0] == fit.theta
    if d["target"]:
        assert abs(fit.effective_df[-1]-d["target"]) < .1


@pytest.mark.parametrize("case", json.loads((REF / "criteria.json").read_text()))
def test_variance_criterion(case):
    _criterion(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_criteria_live():
    result = subprocess.run(["Rscript", "--vanilla", str(REF / "criteria.R")],
                            text=True, capture_output=True, check=True)
    for d in json.loads(result.stdout):
        _criterion(d)


@pytest.mark.parametrize("kw", [dict(df=0), dict(df=11), dict(theta=.5, df=3),
                                 dict(df=2, criterion="aicc"), dict(criterion="invalid")])
def test_invalid_criterion(kw):
    d = CASES[0]
    with pytest.raises(ValueError):
        fit_cox_frailty(d["time"], d["event"], d["x"], d["group"], **kw)


def test_heavy_tail_bracket():
    d = json.loads((REF / "criteria.json").read_text())[-1]
    args = d["time"], d["event"], np.array(d["x"])[:, None], d["group"]
    fit = fit_cox_frailty(*args, family="t", df=8)
    assert abs(fit.effective_df[-1]-8) < .1
    assert np.all(fit.random_variance > 0)
    if os.environ.get("BIOMED_R_PARITY") == "1":
        run = subprocess.run(["Rscript", "--vanilla", str(REF / "heavy_tail.R"), str(fit.theta)],
                             text=True, capture_output=True, check=True)
        ref = json.loads(run.stdout)
        assert not run.stderr.strip(), run.stderr
        np.testing.assert_allclose(fit.coefficients, ref["beta"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(fit.random_effects, ref["random"], atol=1e-5, rtol=0)
        np.testing.assert_allclose(fit.effective_df, ref["df"], atol=1e-4, rtol=0)
        assert fit.log_likelihood == pytest.approx(ref["loglik"], abs=1e-5)
