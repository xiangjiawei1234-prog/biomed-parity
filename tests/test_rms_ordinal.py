import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rms_logistic import fit_penalized_logistic
from biomed_parity.rms_ordinal import fit_ordinal


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal"
OPTIONS = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _compare(case):
    options = OPTIONS[case["id"]]
    kw = {k: options[k] for k in ("family", "levels", "penalty", "penalty_matrix", "categorical_blocks", "normwt")
          if k in options}
    fit = fit_ordinal(case["x"], case["y"], offset=case["offset"], weights=case["weights"], **kw)
    expected = case["expected"]
    assert fit.levels == tuple(options["levels"])
    assert (np.diff(fit.intercepts) < 0).all()
    np.testing.assert_allclose(np.r_[fit.intercepts, fit.coefficients], expected["parameters"], atol=2e-8, rtol=0)
    np.testing.assert_allclose(fit.covariance, expected["covariance"], atol=2e-9, rtol=0)
    if len(fit.coefficients):
        np.testing.assert_allclose(fit.penalty_matrix, expected["penalty_matrix"], atol=2e-14, rtol=0)
    assert fit.log_likelihood == pytest.approx(expected["log_likelihood"], abs=2e-8, rel=0)
    assert fit.penalized_log_likelihood == pytest.approx(expected["penalized_log_likelihood"], abs=2e-8, rel=0)
    prediction = (case["predicted_x"],)
    offset = case["predicted_offset"]
    np.testing.assert_allclose(fit.predict_exceedance(*prediction, offset=offset), expected["exceedance"], atol=1e-8, rtol=0)
    probabilities = fit.predict_proba(*prediction, offset=offset)
    np.testing.assert_allclose(probabilities, expected["probabilities"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1., atol=2e-15, rtol=0)
    np.testing.assert_allclose(fit.predict_mean(*prediction, offset=offset, scores=options.get("scores")),
                               expected["mean"], atol=5e-8, rtol=0)
    reduced = fit_ordinal(case["x"], case["y"], offset=case["offset"], weights=case["weights"], full_covariance=False, **kw)
    assert reduced.covariance is None
    np.testing.assert_allclose(reduced.slope_covariance, fit.covariance[len(fit.intercepts):, len(fit.intercepts):])
    if len(fit.levels) == 2:
        binary = fit_penalized_logistic(case["x"], case["y"], penalty=kw["penalty"], offset=case["offset"])
        np.testing.assert_allclose(np.r_[fit.intercepts, fit.coefficients], binary.coefficients, atol=2e-8, rtol=0)
        np.testing.assert_allclose(fit.covariance, binary.covariance, atol=2e-9, rtol=0)


@pytest.mark.parametrize("case", FIXTURE, ids=lambda case: case["id"])
def test_ordinal_matches_recorded_rms(case):
    _compare(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_ordinal_matches_live_rms():
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                         text=True, capture_output=True, timeout=60, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _compare(case)


def test_many_thresholds_without_full_covariance():
    rng = np.random.default_rng(83)
    y = np.arange(512)
    design = (rng.normal(size=len(y)) + np.sin(y / 300))[:, None]
    fit = fit_ordinal(design, y, full_covariance=False)
    assert len(fit.intercepts) == 511
    assert fit.covariance is None
    assert fit.slope_covariance[0, 0] > 0
    np.testing.assert_allclose(fit.predict_proba(design[:6]).sum(axis=1), 1, atol=1e-14, rtol=0)


@pytest.mark.parametrize("family", ["logistic", "probit", "loglog", "cloglog", "cauchit"])
def test_predicted_categories_stay_finite_in_link_tails(family):
    fit = fit_ordinal(None, [0, 1, 2, 3], family=family)
    probabilities = fit.predict_proba(offset=[-1000., 1000.])
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-14, rtol=0)


def test_each_level_requires_observed_weight_and_valid_penalty():
    with pytest.raises(ValueError, match="every outcome level"):
        fit_ordinal(None, [0, 1, 2], weights=[1, 0, 1])
    with pytest.raises(ValueError, match="positive semidefinite"):
        fit_ordinal([[1], [2], [3]], [0, 1, 2], penalty=1, penalty_matrix=[[-1]])
