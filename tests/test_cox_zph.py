import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.cox_zph import cox_zph

REF = Path(__file__).resolve().parents[1] / "validation" / "cox_zph"
CASES = json.loads((REF / "expected.json").read_text())


def _check(d, fixed=False):
    terms = {"x": [0], "group": [1, 2]} if d["grouped"] else {"x": [0], "group2": [1], "group3": [2]}
    result = cox_zph(d["time"], d["event"], d["design"], entry=d["entry"], weights=d["weight"],
                     offset=d["offset"], strata=d["strata"], ties=d["ties"], eps=d["eps"],
                     transform=np.sqrt if d["transform"] == "sqrt" else d["transform"],
                     terms=terms, singledf=d["single"], global_test=d["global"],
                     coefficients=d["beta"] if fixed else None)
    assert result.labels == tuple(d["rows"])
    for actual, key in ((result.coefficients, "beta"), (result.table, "table"),
                        (result.transformed, "x"), (result.time, "times"),
                        (result.residuals, "y"), (result.variance, "var")):
        np.testing.assert_allclose(actual, np.asarray(d[key], dtype=float), atol=1e-9, rtol=0)
    np.testing.assert_array_equal(np.asarray(d["time"])[result.rows], result.time)
    for name, expected in zip(result.labels, d["curves"]):
        np.testing.assert_allclose(result.curve(name, df=d["df"], points=31), expected, atol=1e-9, rtol=0)
    if d["site"] is not None:
        np.testing.assert_array_equal(result.strata, d["site"])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("fixed", [True, False])
def test_cox_zph(case, fixed):
    _check(case, fixed)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                         text=True, capture_output=True, check=True)
    for case in json.loads(run.stdout):
        _check(case)


def test_one_slope_transform_invariance():
    d = CASES[0]
    x = np.asarray(d["design"])[:, :1]
    a = cox_zph(d["time"], d["event"], x, transform="identity")
    b = cox_zph(d["time"], d["event"], x, transform=lambda t: 3*t+4)
    np.testing.assert_allclose(a.table, b.table, atol=1e-12)
    np.testing.assert_array_equal(a.table[0], a.table[1])
    assert a.residuals.shape == (sum(d["event"]), 1)


@pytest.mark.parametrize("options", [dict(transform="bad"), dict(transform=lambda t: t*0),
                                      dict(terms={"a": [0, 0, 2]}), dict(terms={"a": [1]}),
                                      dict(terms={"GLOBAL": [0, 1, 2]}), dict(eps=0),
                                      dict(weights=[1, 0]), dict(ties="exact"), dict(offset=[1]),
                                      dict(coefficients=[1, 2]), dict(entry=CASES[0]["time"])])
def test_invalid(options):
    d = CASES[0]
    with pytest.raises(ValueError):
        cox_zph(d["time"], d["event"], d["design"], **options)


def test_plot_and_envelope():
    plt = pytest.importorskip("matplotlib.pyplot")
    d = CASES[2]
    result = cox_zph(d["time"], d["event"], d["design"], transform="log")
    ax = result.plot("x1", hr=True)
    expected = result.curve("x1")
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert len(ax.collections) == 1
    for i, line in enumerate(ax.lines, 1):
        np.testing.assert_allclose(line.get_ydata(), np.exp(expected[:, i]))
    assert len(ax.lines) == 3
    ax.figure.canvas.draw()
    plt.close(ax.figure)
    ax = result.plot("x1", residuals=False, se=False)
    assert len(ax.collections) == 0 and len(ax.lines) == 1
    plt.close(ax.figure)


def test_curve_invalid():
    d = CASES[0]
    result = cox_zph(d["time"], d["event"], d["design"])
    for kw in (dict(term="GLOBAL"), dict(term="x1", df=1), dict(term="x1", points=1),
               dict(term="x1", df=1000)):
        with pytest.raises(ValueError):
            result.curve(**kw)


def _aliases(d):
    terms = {k: np.atleast_1d(v)-1 for k, v in d["terms"].items()}
    for beta in (None, d["beta"]):
        fit = cox_zph(d["time"], d["event"], d["design"], terms=terms, coefficients=beta)
        assert fit.labels == tuple(d["names"])
        for output, key in [(fit.coefficients, "beta"), (fit.table, "table"),
                            (fit.residuals, "y"), (fit.variance, "variance")]:
            np.testing.assert_allclose(output, np.array(d[key], float), atol=1e-9, rtol=0)


@pytest.mark.parametrize("case", json.loads((REF / "aliases.json").read_text()))
def test_redundant_columns(case):
    _aliases(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_aliases_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "aliases.R")],
                         text=True, capture_output=True, check=True)
    for d in json.loads(run.stdout):
        _aliases(d)


def test_unidentifiable_design():
    with pytest.raises(ValueError, match="no estimable"):
        cox_zph([1, 2, 3], [1, 1, 1], np.ones((3, 1)))


def _penalized(d):
    terms = {k: np.atleast_1d(v)-1 for k, v in d["terms"].items()}
    penalty = np.array(d["penalty"])
    if penalty.size > len(d["beta"]):
        penalty = penalty.reshape(len(d["beta"]), -1, order="F")
    for beta in (None, d["beta"]):
        fit = cox_zph(d["time"], d["event"], d["design"], terms=terms, coefficients=beta,
                      penalty=penalty, singledf=d["single"], transform=d["transform"], eps=1e-11)
        assert fit.labels == tuple(d["names"])
        for output, key in [(fit.coefficients, "beta"), (fit.table, "table"),
                            (fit.residuals, "y"), (fit.variance, "variance")]:
            np.testing.assert_allclose(output, np.array(d[key], float), atol=1e-9, rtol=0)


@pytest.mark.parametrize("case", json.loads((REF / "penalty.json").read_text()))
def test_penalty(case):
    _penalized(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_penalty_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "penalty.R")],
                         text=True, capture_output=True, check=True)
    for d in json.loads(run.stdout):
        _penalized(d)


@pytest.mark.parametrize("penalty", [[1, 0, -1], [1, 1], [1, np.inf, 0], np.diag([1, 2, -1]),
                                     np.triu(np.ones((3, 3)))])
def test_invalid_penalty(penalty):
    d = CASES[0]
    with pytest.raises(ValueError):
        cox_zph(d["time"], d["event"], d["design"], penalty=penalty)


def _mixed(d):
    from biomed_parity.cox_zph import cox_zph_mixed
    from biomed_parity.coxme_covariance import coxme_covariance

    args = d["time"], d["event"], d["design"]
    fit = coxme_covariance(*args, d["group"], np.eye(15), kernel_scales=[d["theta"]], ties=d["ties"])
    result = cox_zph_mixed(fit, *args, ties=d["ties"])
    offset = d["lp"]-np.einsum("ij,j->i", d["design"], d["beta"])
    fixed = cox_zph(*args, offset=offset, coefficients=d["beta"], ties=d["ties"])
    raw = cox_zph(*args, offset=offset, coefficients=d["beta"], ties="efron")
    for key in ("table", "residuals", "variance"):
        np.testing.assert_allclose(getattr(result, key), d[key], atol=1e-7, rtol=0)
        np.testing.assert_allclose(getattr(fixed, key), d[key], atol=1e-10, rtol=0)
        np.testing.assert_allclose(getattr(raw, key), d["original"][key], atol=1e-10, rtol=0)


@pytest.mark.parametrize("case", json.loads((REF / "mixed.json").read_text()))
def test_coxme(case):
    _mixed(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_mixed_live():
    env = os.environ.copy()
    if "BIOMED_COXME_REFERENCE_LIB" in env:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (env["BIOMED_COXME_REFERENCE_LIB"],
                                                           env.get("R_LIBS_USER"))))
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "mixed.R")],
                         text=True, capture_output=True, check=True, env=env)
    for case in json.loads(run.stdout):
        _mixed(case)


def _crossed(d):
    from biomed_parity.cox_zph import cox_zph_mixed
    from biomed_parity.coxme_covariance import coxme_covariance_design

    site, unit = (np.eye(max(d[k]))[np.array(d[k])-1] for k in ("site", "unit"))
    random = np.column_stack((site, unit))
    kernel = np.diag(np.repeat([.3, .2], [site.shape[1], unit.shape[1]]))
    if d["slopes"]:
        x = np.asarray(d["design"])
        random = np.column_stack((site, site*x[:, :1], site*x[:, 1:], unit))
        kernel = np.eye(random.shape[1])*.2
        covariance = [[.3, .05, .02], [.05, .2, .03], [.02, .03, .15]]
        width = 3*site.shape[1]
        kernel[:width, :width] = np.kron(covariance, np.eye(site.shape[1]))
    args = d["time"], d["event"], d["design"]
    model = coxme_covariance_design(*args, random, kernel, kernel_scales=[1], start=d["entry"],
                                    ties=d["ties"], offset=d["offset"])
    np.testing.assert_allclose(model.coefficients, d["beta"], atol=1e-9, rtol=0)
    assert np.ptp(model.linear_predictor-d["lp"]) < 1e-9
    for options, expected in [({}, d), ({"include_offset": True}, d["included"])]:
        test = cox_zph_mixed(model, *args, entry=d["entry"], ties=d["ties"], transform="rank", **options)
        for key in ("table", "residuals", "variance"):
            np.testing.assert_allclose(getattr(test, key), expected[key], atol=1e-9, rtol=0)


@pytest.mark.parametrize("case", json.loads((REF / "crossed.json").read_text()))
def test_crossed_and_nested(case):
    _crossed(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_crossed_live():
    env = os.environ.copy()
    if "BIOMED_COXME_REFERENCE_LIB" in env:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (env["BIOMED_COXME_REFERENCE_LIB"],
                                                           env.get("R_LIBS_USER"))))
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "crossed.R")],
                         text=True, capture_output=True, check=True, env=env)
    for case in json.loads(run.stdout):
        _crossed(case)
