import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import logit

from biomed_parity.rms_ordinal import fit_ordinal


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal_censored"
OPTIONS = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _compare(case):
    options = OPTIONS[case["id"]]
    if options.get("categorical"):
        low, high = case["lower"], case["upper"]
    else:
        low, high = np.asarray(case["lower"], dtype=float), np.asarray(case["upper"], dtype=float)
    kw = dict(family=options["family"], levels=case["levels"], offset=case["offset"],
              weights=case["weights"], penalty=options.get("penalty", 0), upper=high)
    for name, convention in (("open", "open"), ("legacy", "rms_8.2-1")):
        expected = case["expected"][name]
        fit = fit_ordinal(case["x"], low, censoring_convention=convention, **kw)
        np.testing.assert_allclose(np.r_[fit.intercepts, fit.coefficients], expected["parameters"], atol=4e-8, rtol=0)
        np.testing.assert_allclose(fit.covariance, expected["covariance"], atol=5e-9, rtol=0)
        assert fit.log_likelihood == pytest.approx(expected["log_likelihood"], abs=3e-8, rel=0)
        assert fit.penalized_log_likelihood == pytest.approx(expected["penalized_log_likelihood"], abs=3e-8, rel=0)
        np.testing.assert_allclose(fit.predict_proba(case["x"][:5], offset=case["offset"][:5]), expected["probabilities"],
                                   atol=2e-8, rtol=0)
        reduced = fit_ordinal(case["x"], low, censoring_convention=convention, full_covariance=False, **kw)
        np.testing.assert_allclose(reduced.slope_covariance, fit.covariance[-2:, -2:])


@pytest.mark.parametrize("case", FIXTURE, ids=lambda case: case["id"])
def test_censored_ordinal_matches_r(case):
    _compare(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_censored_ordinal_matches_live_r():
    out = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                         text=True, capture_output=True, timeout=60, check=True)
    for case in json.loads(out.stdout)["cases"]:
        _compare(case)


def test_full_support_intervals_are_uninformative():
    result = fit_ordinal(None, [0, 1, 0], upper=[0, 1, 1], weights=[1, 3, 4])
    np.testing.assert_allclose(result.intercepts, [logit(.75)], atol=2e-10, rtol=0)
    with pytest.raises(ValueError, match="contain a supported level"):
        fit_ordinal(None, [0, 1, 1], upper=[0, 1, np.inf], levels=[0, 1])


def test_wide_censoring_intervals_allow_sparse_slope_inference():
    rng = np.random.default_rng(83)
    y = np.arange(512)
    x = (rng.normal(size=len(y)) + np.sin(y / 300))[:, None]
    indices = np.arange(22, len(y), 43)
    lo = np.r_[y, np.maximum(0, y[indices] - 50)]
    hi = np.r_[y, np.minimum(511, y[indices] + 150)]
    result = fit_ordinal(np.vstack((x, x[indices])), lo, upper=hi, full_covariance=False)
    assert result.covariance is None and len(result.intercepts) == 511
    assert result.slope_covariance[0, 0] > 0
