import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.hare import HazardTerm, fit_hare

REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal_calibration"
CASES = json.loads((REFERENCE / "hare.json").read_text())


def _check(case):
    fit = fit_hare(case["time"], case["event"], case["score"],
                   maxdim=case["maxdim"], penalty=case["penalty"])
    times, scores = case["knots"]
    assert len(fit.terms) == len(case["basis"])
    for axis, knot, second, other, beta, se in case["basis"]:
        time = times[knot] if axis == 0 and knot else None
        index = knot if axis else other
        term = HazardTerm(time, axis == 1 or second == 1, scores[index] if index else None)
        i = fit.terms.index(term)
        np.testing.assert_allclose([fit.coefficients[i], np.sqrt(fit.covariance[i, i])],
                                   [beta, se], atol=1e-9, rtol=0)
    assert fit.log_likelihood == pytest.approx(case["loglik"][len(fit.terms)-1], abs=1e-8)
    np.testing.assert_allclose(fit.survival(case["horizon"], case["grid"]), case["survival"],
                               atol=1e-10, rtol=0)


@pytest.mark.parametrize("case", CASES)
def test_hare(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_hare_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "hare.R")],
                         text=True, capture_output=True, check=True)
    for case in json.loads(run.stdout):
        _check(case)


def test_exponential_and_tied_times():
    for dim in [1, 5]:
        fit = fit_hare([2]*10, [1, 0]*5, [3]*10, maxdim=dim)
        assert fit.terms == (HazardTerm(),)
        np.testing.assert_allclose(fit.survival([4, 0, 2], 3), np.exp([[-1, 0, -.5]]))
        np.testing.assert_allclose(fit.covariance, [[.2]])
        with pytest.raises(ValueError):
            fit.survival(-1, 0)


def test_restrict_terms():
    c = CASES[2]
    model = fit_hare(c["time"], c["event"], c["score"], linear=True, proportional=True, penalty=0)
    assert all(t.score_knot is None and not (t.score and t.time_knot) for t in model.terms)
    assert np.all(np.diff(model.survival([0, .2, .5, 1, 5], [-1, 1])) <= 0)


@pytest.mark.parametrize("override", [dict(time=[0]), dict(event=[0]), dict(event=[2]),
                                      dict(score=[np.inf]), dict(score=[]), dict(maxdim=True),
                                      dict(maxdim=0), dict(penalty=-1), dict(penalty=np.nan)])
def test_invalid(override):
    with pytest.raises(ValueError):
        fit_hare(**(dict(time=[1], event=[1], score=[1]) | override))
