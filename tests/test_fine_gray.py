import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.fine_gray import fine_gray


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "fine_gray"
CASES = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _fit(case, **kwargs):
    return fine_gray(case["time"], case["status"], case["x"], cengroup=case["group"],
                     failcode=3, cencode=9, **kwargs)


def _check(case):
    fit = _fit(case)
    assert fit.converged
    for key in ("coefficients", "covariance", "information", "event_times", "residuals",
                "jumps", "score", "loglik", "null_loglik"):
        np.testing.assert_allclose(getattr(fit, key), case[key], atol=2e-11, rtol=0)
    np.testing.assert_allclose(fit.predict(case["x"][:4]), case["prediction"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(fit.score, fit.residuals.sum(axis=0))
    t = fit.event_times
    values = fit.predict(case["x"][:4], [t[-1] + 1, t[0], 0, t[0]])
    np.testing.assert_array_equal(values[:, 2], 0.)
    np.testing.assert_allclose(values[:, [0, 1, 3]], np.asarray(case["prediction"])[:, [-1, 0, 0]])


@pytest.mark.parametrize("case", CASES, ids=["pooled", "grouped", "ties", "no_censor", "near_ties"])
def test_fine_gray_matches_cmprsk(case):
    _check(case)


@pytest.mark.skipif(os.getenv("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_fine_gray_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True,
                            capture_output=True, text=True)
    for case in json.loads(result.stdout)["cases"]:
        _check(case)


def test_fine_gray_order_labels_and_translation():
    d = CASES[2]
    fit = _fit(d)
    x = np.asarray(d["x"])[::-1] + 10000
    status = np.array([{3: "target", 2: "other", 9: "censor"}[s] for s in d["status"]])[::-1]
    shifted = fine_gray(d["time"][::-1], status, x, cengroup=d["group"][::-1],
                        failcode="target", cencode="censor")
    np.testing.assert_allclose(shifted.predict(x), fit.predict(d["x"])[::-1], atol=2e-11, rtol=0)
    np.testing.assert_allclose(shifted.covariance, fit.covariance, atol=1e-12, rtol=0)


def test_fine_gray_iteration_controls():
    result = _fit(CASES[0], maxiter=0, variance=False)
    assert not result.converged and result.iterations == 0 and result.covariance is None
    assert result.loglik == result.null_loglik
    assert _fit(CASES[0], initial=_fit(CASES[0]).coefficients).iterations == 0
    with pytest.raises(ValueError, match="failcode"):
        fine_gray([1, 2], [0, 2], [1, 2])
    with pytest.raises(ValueError, match="gtol"):
        _fit(CASES[0], gtol=0)
    with pytest.raises(ValueError, match="aligned"):
        fine_gray([1, 2], [1, 2], [1])
    with pytest.raises(ValueError, match="covariates"):
        result.predict([[1, 2]])


def test_fine_gray_large_cohort():
    rng = np.random.default_rng(227)
    n = 20000
    x = rng.normal(size=n)
    target = rng.exponential(np.exp(-.6 * x))
    censor = rng.exponential(3, size=n)
    result = fine_gray(np.minimum(target, censor), (target < censor).astype(int), x)
    assert result.converged and abs(result.coefficients[0] - .6) < .03
    assert 0 < result.covariance[0, 0] < .001


def _check_formula(reference):
    from biomed_parity.fine_gray_formula import fine_gray_formula

    options = dict(subset=reference["selected"], factor_levels={"arm": reference["levels"]}, cause=2)
    data = reference["data"]
    result = fine_gray_formula("Hist(time, status) ~ age * arm + log1p(marker)", data, cengroup="site", **options)
    np.testing.assert_array_equal(result.included, reference["included"])
    np.testing.assert_allclose(result.fit.coefficients, reference["coefficients"], atol=2e-10, rtol=0)
    np.testing.assert_allclose(result.fit.covariance, reference["covariance"], atol=2e-10, rtol=0)
    np.testing.assert_allclose(result.predict(reference["new"]), reference["prediction"], atol=2e-10, rtol=0)
    direct = fine_gray_formula("Hist(time, status) ~ age + arm + marker", data, **options)
    np.testing.assert_allclose(direct.fit.coefficients, reference["direct"], atol=2e-10, rtol=0)
    varying = fine_gray_formula("Hist(time,status) ~ cov1(age) + arm + cov2(marker)", data, **options)
    assert varying.columns[-1] == "cov2(marker)"
    np.testing.assert_allclose(varying.fit.coefficients, reference["varying"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(varying.predict(reference["new"], [.2, .5, 1]), reference["varying_prediction"],
                               atol=1e-10, rtol=0)
    dot = fine_gray_formula("Hist(time,status) ~ .", data, cengroup="site", **options)
    assert dot.columns == direct.columns == ("age", "arm=low", "arm=high", "marker")
    with pytest.raises(ValueError, match="missing"):
        fine_gray_formula("Hist(time,status) ~ age", data, na_action="raise")
    with pytest.raises(ValueError, match="Hist"):
        fine_gray_formula("Hist(entry,time,status) ~ age", data)
    with pytest.raises(ValueError):
        result.predict({**reference["new"], "arm": ["unseen"] * 3})


def test_fine_gray_formula():
    _check_formula(json.loads((REFERENCE / "formula-expected.json").read_text()))


@pytest.mark.skipif(os.getenv("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_fine_gray_formula_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "formula.R")], check=True,
                            capture_output=True, text=True)
    _check_formula(json.loads(result.stdout))


def _piecewise(t):
    return np.column_stack((t >= .5, np.where((t < .25) | (t >= 1), -1, 1)))


def _check_varying(cases):
    for i, case in enumerate(cases):
        fit = fine_gray(case["time"], case["status"], case["x"], cengroup=case["group"],
                        cov2=case["z"], tf=_piecewise if i in (3, 4) else lambda t: np.column_stack((t, np.log1p(t))))
        assert fit.converged
        for name in ("coefficients", "covariance", "information", "residuals", "jumps", "loglik"):
            np.testing.assert_allclose(getattr(fit, name), case[name], atol=2e-11, rtol=0)
        x = None if case["x"] is None else case["x"][:3]
        np.testing.assert_allclose(fit.predict(x, cov2=case["z"][:3]), case["prediction"], atol=2e-12, rtol=0)


def test_time_varying_effects():
    _check_varying(json.loads((REFERENCE / "varying-expected.json").read_text()))


@pytest.mark.skipif(os.getenv("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_time_varying_effects_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "varying.R")], check=True,
                            capture_output=True, text=True)
    _check_varying(json.loads(result.stdout))


def test_constant_time_function_recovers_proportional_model():
    case = CASES[2]
    x = np.asarray(case["x"])
    args = (case["time"], case["status"], x[:, :2])
    options = dict(cengroup=case["group"], failcode=3, cencode=9, cov2=x[:, 2])
    fit = fine_gray(*args, **options, tf=np.ones_like)
    fixed = _fit(case)
    np.testing.assert_allclose(fit.covariance, fixed.covariance, atol=1e-12, rtol=0)
    times = [3., 0., 1., 3.]
    np.testing.assert_allclose(fit.predict(x[:, :2], times, cov2=x[:, 2]), fixed.predict(x, times), atol=1e-12)
    with pytest.raises(ValueError, match="tf"):
        fine_gray(*args, **options)
    with pytest.raises(ValueError, match="tf"):
        fine_gray(*args, **options, tf=lambda t: np.c_[t, t])
    with pytest.raises(ValueError, match="columns"):
        fit.predict(x)


def test_piecewise_sweep_matches_event_loop_with_many_predictors(monkeypatch):
    from biomed_parity.fine_gray import _VaryingRisk

    rng = np.random.default_rng(1023)
    n = 850
    x = rng.normal(size=(n, 12))
    t = np.round(rng.exponential(size=n), 2)
    event = rng.integers(0, 3, n)
    args = dict(cov2=x[:, -2:], tf=_piecewise, cengroup=rng.integers(0, 4, n))
    original_init = _VaryingRisk.__init__

    def event_loop(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        assert self.patterns is not None
        self.patterns = None

    accelerated = fine_gray(t, event, x, **args)
    monkeypatch.setattr(_VaryingRisk, "__init__", event_loop)
    reference = fine_gray(t, event, x, **args)
    assert accelerated.converged and reference.converged
    for name in ("coefficients", "covariance", "information", "residuals", "jumps", "loglik"):
        np.testing.assert_allclose(getattr(accelerated, name), getattr(reference, name), atol=1e-10, rtol=0)

    horizons = [1., -.1, .5, .25, .5, 999.]
    expected = reference.predict(x[:30], cov2=x[:30, -2:])
    positions = np.searchsorted(reference.event_times, horizons, side="right")
    actual = accelerated.predict(x[:30], horizons, cov2=x[:30, -2:])
    np.testing.assert_allclose(actual, np.c_[np.zeros(30), expected][:, positions], atol=1e-13, rtol=0)
