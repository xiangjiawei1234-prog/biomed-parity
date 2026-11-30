import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._ordinal_mixed_likelihood import _ClusteredOrdinalLikelihood
from biomed_parity.ordinal_censoring import encode_censored_ordinal
from biomed_parity.rms_ordinal import fit_ordinal
from biomed_parity.rms_ordinal_mixed import fit_clustered_ordinal


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal_mixed"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _inputs(reference):
    values = dict(reference["input"])
    values["y"] = np.asarray(values["y"], dtype=float)
    if values["upper"] is not None:
        values["upper"] = np.asarray(values["upper"], dtype=float)
    return values


def _assert_reference(case, expected):
    fit = fit_clustered_ordinal(**_inputs(expected))
    parameters = np.r_[fit.intercepts, fit.coefficients, fit.random_scale,
                       [] if fit.second_random_scale is None else [fit.second_random_scale]]
    comparison = expected["fit"]
    np.testing.assert_allclose(parameters, comparison["parameters"], atol=2e-6, rtol=0, err_msg=case["id"])
    np.testing.assert_allclose(fit.covariance, comparison["covariance"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.latent_modes, comparison["latent_modes"], atol=2e-6, rtol=0)
    assert fit.log_likelihood == pytest.approx(comparison["log_likelihood"], abs=3e-6, rel=0)
    assert fit.penalized_log_likelihood == pytest.approx(comparison["penalized_log_likelihood"], abs=3e-6, rel=0)
    assert np.all(fit.latent_conditional_sd > 0)
    assert fit.quadrature_converged
    marginal = fit.predict_proba(**expected["profile"])
    conditional = fit.predict_proba(**expected["profile"], latent=[-.12, .3, .95])
    np.testing.assert_allclose(marginal, expected["marginal"], atol=3e-7, rtol=0)
    np.testing.assert_allclose(conditional, expected["conditional"], atol=3e-7, rtol=0)
    np.testing.assert_allclose(marginal.sum(axis=1), 1., atol=2e-13, rtol=0)
    if expected["rms"] is not None:
        np.testing.assert_allclose(parameters, expected["rms"]["parameters"], atol=7e-5, rtol=0)
        assert fit.log_likelihood == pytest.approx(expected["rms"]["log_likelihood"], abs=6e-6, rel=0)
    if case["id"] == "small_clusters":
        assert fit.quadrature_order >= 21 and fit.random_scale > 2
    if case["id"] == "signed_mixture":
        assert fit.random_scale > 0 and fit.second_random_scale < 0


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_clustered_ordinal_matches_r(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_clustered_ordinal_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, timeout=180, check=True)
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        _assert_reference(case, live[case["id"]])


@pytest.mark.parametrize("family", ["logistic", "probit", "loglog", "cloglog", "cauchit"])
@pytest.mark.parametrize("order", [1, 13])
def test_adaptive_quadrature_gradient_includes_moving_nodes(family, order):
    rng = np.random.default_rng(48)
    n = 42
    x = rng.normal(size=(n, 2))
    lower = rng.integers(0, 4, n)
    upper = np.minimum(3, lower + rng.integers(0, 2, n))
    model = _ClusteredOrdinalLikelihood(
        x, rng.normal(size=n) * .15, .8 + rng.random(n), np.maximum(0, lower - 1), np.minimum(upper, 2),
        lower > 0, upper < 3, np.repeat(np.arange(7), 6), np.arange(0, n, 6), 3, family,
        np.eye(2) * .1, np.linspace(0, 1, n), order,
    )
    parameters = np.array([.7, -.1, .25, .47, -.32, -.2, -.8])
    step = 1e-5
    numerical = [(model.objective(parameters + delta)[0] - model.objective(parameters - delta)[0]) / (2 * step)
                 for delta in np.eye(len(parameters)) * step]
    np.testing.assert_allclose(model.objective(parameters)[1], numerical, atol=3e-8, rtol=1e-7)


def test_unclustered_boundary_has_fixed_effect_covariance():
    y = np.tile([0, 1, 2, 3, 1, 2, 3, 3], 9)
    codes = np.repeat(np.arange(9), 8)
    base = fit_ordinal(None, y)
    result = fit_clustered_ordinal(None, y, codes)
    assert result.random_scale == 0
    assert result.log_likelihood == base.log_likelihood
    np.testing.assert_array_equal(result.intercepts, base.intercepts)
    np.testing.assert_array_equal(result.covariance[:-1, :-1], base.covariance)
    assert np.isnan(result.covariance[-1]).all()
    np.testing.assert_allclose(result.predict_proba(), base.predict_proba(), atol=1e-14, rtol=0)


def test_prediction_scales_and_covariance_can_be_selected():
    case = EXPECTED["signed_mixture"]
    args = _inputs(case)
    fitted = fit_clustered_ordinal(**args, compute_covariance=False, quadrature_orders=21)
    assert fitted.quadrature_order == 21 and fitted.covariance is None
    profile = case["profile"]
    expected = fitted.predict_proba(**profile)
    np.testing.assert_allclose(fitted.predict_exceedance(**profile), np.cumsum(expected[:, :0:-1], axis=1)[:, ::-1])
    np.testing.assert_allclose(fitted.predict_mean(**profile), expected @ np.arange(4))
    with pytest.raises(ValueError, match="requires mixture values"):
        fitted.predict_proba(profile["x"])
    with pytest.raises(ValueError, match="between zero and one"):
        fitted.predict_proba(profile["x"], mixture=-.2)


def test_clustered_fit_accepts_estimated_ordinal_support():
    reference = EXPECTED["weighted_probit"]
    args = _inputs(reference)
    encoding = encode_censored_ordinal(args["y"], args.pop("upper"))
    fit = fit_clustered_ordinal(**(args | {"y": encoding}), compute_covariance=False)
    assert fit.levels == tuple(encoding.support_lower)
    np.testing.assert_allclose(np.r_[fit.intercepts, fit.coefficients, fit.random_scale],
                               reference["fit"]["parameters"], atol=2e-6, rtol=0)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"quadrature_orders": [11, 7]}, "strictly increasing"),
        ({"quadrature_orders": 2.4}, "integer or sequence"),
        ({"quadrature_orders": 0}, "positive integer"),
        ({"quadrature_tolerance": -1}, "finite and positive"),
        ({"mixture": 1}, "more than one observed mixture"),
    ],
)
def test_invalid_quadrature_and_loading_options(options, message):
    y = [0, 1, 2, 0, 2, 1, 1, 0, 1]
    with pytest.raises(ValueError, match=message):
        fit_clustered_ordinal(None, y, [1, 1, 1, 2, 2, 2, 3, 3, 3], **options)
