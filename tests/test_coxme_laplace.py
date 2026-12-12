from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._cox import _RiskSets
from biomed_parity._coxme_survival import CoxCovarianceBaseline, _marginal_log_survival
from biomed_parity._coxme_uncertainty import _BaselineMoments, _event_moments
from biomed_parity.coxme_covariance import coxme_covariance, coxme_covariance_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "coxme_covariance"
EXPECTED = json.loads((REFERENCE / "laplace-expected.json").read_text())
CASES = EXPECTED["cases"]


def _fit(case, **kwargs):
    args = case["time"], case["event"], case["x"]
    options = dict(kernel_scales=[case["scale"]], ties=case["ties"], **kwargs)
    if case["id"] == "entry_weighted_efron":
        return coxme_covariance_design(*args, case["z"], case["covariance_kernel"], start=case["start"],
                                       strata=case["stratum"], weights=case["weight"], offset=case["offset"],
                                       **options)
    return coxme_covariance(*args, case["group"], case["covariance_kernel"], **options)


def _check(case):
    base = _fit(case)
    assert base.refinement is None
    np.testing.assert_allclose(np.r_[base.coefficients, base.random_effects], case["parameters"], atol=5e-8, rtol=0)
    assert base.integrated_log_likelihood == pytest.approx(case["laplace"], abs=3e-7, rel=0)
    exact = case["correction"] + case["laplace"] - base.integrated_log_likelihood
    estimates = {}
    for method in ("direct", "control"):
        fit = _fit(case, refine_samples=8192, refine_method=method, random_state=24)
        result = fit.refinement
        assert result.method == method
        assert result.samples == 8192
        assert 1 <= result.effective_sample_size <= result.samples
        assert result.integrated_log_likelihood == fit.integrated_log_likelihood + result.correction
        np.testing.assert_array_equal(np.r_[fit.coefficients, fit.random_effects],
                                      np.r_[base.coefficients, base.random_effects])
        assert fit.integrated_log_likelihood == base.integrated_log_likelihood
        assert abs(result.correction - exact) < 3.5 * result.standard_error
        if case["package"]:
            r_estimate, r_error = case["package"][method]
            assert abs(r_estimate - case["correction"]) < 3.5 * r_error
            assert abs(r_estimate - result.correction) < 3.5 * np.hypot(r_error, result.standard_error)
        estimates[method] = result
    assert estimates["control"].standard_error < estimates["direct"].standard_error / 30
    reproducible = _fit(case, refine_samples=8192, random_state=24)
    assert reproducible.refinement == estimates["control"]


def _check_survival(case):
    fit = _fit(case)
    reference = case["prediction"]
    profile = reference["profiles"]
    x = np.asarray(profile["x"])[:, None]
    options = dict(offset=profile["offset"], entry=profile["entry"])
    if case["id"] == "entry_weighted_efron":
        options.update(strata=profile["stratum"], random_design=reference["z"])
    else:
        options["cluster"] = profile["group"]
    predicted = fit.predict_survival(reference["times"], x, **options)
    for baseline, expected in zip(fit.baseline, reference["baseline"], strict=True):
        np.testing.assert_array_equal(baseline.times, expected["times"])
        np.testing.assert_allclose(baseline.cumulative_hazard, expected["hazard"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(predicted.linear_predictor, reference["eta"], atol=4e-8, rtol=0)
    np.testing.assert_allclose(predicted.cumulative_hazard, reference["cumulative"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(predicted.survival, reference["survival"], atol=5e-8, rtol=0)
    before_entry = predicted.times[None, :] <= np.asarray(profile["entry"])[:, None]
    np.testing.assert_array_equal(predicted.survival[before_entry], 1)
    reordered = fit.predict_survival(predicted.times[::-1], x, **options)
    np.testing.assert_array_equal(reordered.survival, predicted.survival[:, ::-1])
    if "cluster" in options:
        explicit = fit.predict_survival(predicted.times, x, random_design=reference["z"],
                                        offset=profile["offset"], entry=profile["entry"])
        np.testing.assert_array_equal(explicit.survival, predicted.survival)


def _check_marginal(case):
    fit = _fit(case)
    reference = case["prediction"]
    profile = reference["profiles"]
    x = np.asarray(profile["x"])[:, None]
    times = reference["times"]
    options = dict(offset=profile["offset"])
    if case["id"] == "entry_weighted_efron":
        options["strata"] = profile["stratum"]
        random = {"random_design": reference["z"]}
    else:
        random = {"cluster": profile["group"]}
    predicted = fit.predict_marginal_survival(times, x, entry=profile["entry"], confidence_level=.90,
                                              **options, **random)
    for name in ("hazard_se", "survival_se", "lower", "upper"):
        actual = getattr(predicted, "cumulative_hazard_se" if name == "hazard_se" else name)
        np.testing.assert_allclose(actual, [row[name] for row in reference["marginal_intervals"]],
                                   atol=1.5e-7 if name == "hazard_se" else 5e-8, rtol=0)
    np.testing.assert_allclose(predicted.survival, reference["marginal"], atol=5e-8, rtol=0)
    np.testing.assert_allclose(predicted.cumulative_hazard, -np.log(reference["marginal"]), atol=2e-7, rtol=0)
    np.testing.assert_allclose(predicted.survival, fit.predict_marginal_survival(
        times, x, entry=profile["entry"], random_variance=reference["variance"], **options).survival,
        atol=2e-15, rtol=0)
    absolute = fit.predict_marginal_survival(times, x, **options, **random).survival
    at_entry = fit.predict_marginal_survival(profile["entry"], x, **options, **random).survival.diagonal()
    np.testing.assert_allclose(predicted.survival, np.minimum(1, absolute / at_entry[:, None]),
                               atol=2e-15, rtol=0)
    options["confidence_level"] = .90
    absolute_ci = fit.predict_marginal_survival(times, x, **options, **random)
    np.testing.assert_allclose(absolute_ci.survival_se[0], predicted.survival_se[0])
    no_random = fit.predict_marginal_survival(times, x, random_variance=0, entry=profile["entry"], **options)
    fixed = fit.predict_survival(times, x, entry=profile["entry"], **options)
    for name in ("survival", "cumulative_hazard_se", "survival_se", "lower", "upper"):
        np.testing.assert_array_equal(getattr(no_random, name), getattr(fixed, name))


def _check_marginal_probes(probes):
    log_risk = np.asarray(probes["log_risk"])[:, None]
    variance = np.asarray(probes["variance"])
    np.testing.assert_allclose(_marginal_log_survival(log_risk, variance, 192)[:, 0],
                               probes["log_survival"], atol=2e-10, rtol=0)


def _check_intervals(case):
    fit = _fit(case)
    reference = case["prediction"]
    profile = reference["profiles"]
    x = np.asarray(profile["x"])[:, None]
    options = dict(offset=profile["offset"], entry=profile["entry"])
    if case["id"] == "entry_weighted_efron":
        options.update(strata=profile["stratum"], random_design=reference["z"])
    else:
        options["cluster"] = profile["group"]
    predicted = fit.predict_survival(reference["times"], x, confidence_level=.90, **options)
    np.testing.assert_allclose(fit.joint_covariance, reference["joint_covariance"], atol=3e-7, rtol=0)
    np.testing.assert_array_equal(fit.joint_covariance[:1, :1], fit.covariance)
    for feature, name, tolerance in (
        ("cumulative_hazard", "cumulative", 9e-8), ("cumulative_hazard_se", "hazard_se", 4e-8),
        ("survival_se", "survival_se", 7e-9), ("lower", "lower", 2e-8), ("upper", "upper", 2e-8),
    ):
        np.testing.assert_allclose(getattr(predicted, feature), [row[name] for row in reference["intervals"]],
                                   atol=tolerance, rtol=0)
    narrower = fit.predict_survival(reference["times"], x, confidence_level=.80, **options)
    assert np.all(predicted.lower <= narrower.lower)
    assert np.all(predicted.upper >= narrower.upper)
    assert fit.predict_survival(reference["times"], x, **options).survival_se is None


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_laplace_refinement_matches_r_quadrature(case):
    _check(case)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_external_mixed_cox_survival_matches_r_survfit(case):
    _check_survival(case)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_marginal_mixed_cox_survival_matches_r_normal_integral(case):
    _check_marginal(case)


def test_log_survival_stays_finite_when_probability_underflows():
    _check_marginal_probes(EXPECTED["marginal_probes"])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_conditional_survival_intervals_match_r_counting_process_curves(case):
    _check_intervals(case)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_batch_log_likelihood_matches_r_risk_sets(case):
    time, event, start, stratum, weight, offset = (
        np.asarray(case[name]) for name in ("time", "event", "start", "stratum", "weight", "offset")
    )
    design = np.column_stack((case["x"], case["z"]))
    draws = np.column_stack((np.full(len(case["probes"]), case["parameters"][0]), case["probes"]))
    sets = [_RiskSets.build(time, event, design, weight, np.flatnonzero(stratum == group),
                            entry=start if case["ties"] == "efron" else None, offset=offset)
            for group in np.unique(stratum)]
    actual = sum(risk.log_likelihood_many(draws, case["ties"]) for risk in sets)
    np.testing.assert_allclose(actual, case["probe_loglik"], atol=2e-13, rtol=0)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_laplace_refinement_matches_live_r():
    env = os.environ.copy()
    library = env.get("BIOMED_COXME_REFERENCE_LIB")
    if library:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (library, env.get("R_LIBS_USER"))))
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "laplace-refinement.R")],
                         capture_output=True, text=True, check=True, env=env, timeout=120)
    expected = json.loads(run.stdout)
    for case in expected["cases"]:
        _check(case)
        _check_survival(case)
        _check_marginal(case)
        _check_intervals(case)
    _check_marginal_probes(expected["marginal_probes"])


def test_laplace_refinement_requires_a_variance_estimable_number_of_draws():
    with pytest.raises(ValueError, match="at least two"):
        _fit(CASES[0], refine_samples=1)


def test_dominant_risk_is_excluded_until_its_open_entry():
    risks = _RiskSets.build(np.array([1., 2., 3.]), np.array([True, False, False]),
                            np.array([[0.], [0.], [1.]]), np.ones(3), np.arange(3), entry=np.array([0., 0., 1.]))
    np.testing.assert_allclose(risks.log_likelihood_many(np.array([[0.], [10000.]]), "efron"), -np.log(2))
    log_risk = np.array([[10000.], [0.], [0.]])
    _, log_jump, log_variance, mean = next(_event_moments(risks, log_risk, "efron"))
    np.testing.assert_allclose([log_jump, log_variance, *mean], [-np.log(2), -np.log(4), 0])


def test_conditional_interval_preserves_small_hazard_after_large_early_jump():
    fit = _fit(CASES[0])
    log_jumps = np.array([50., 0.])
    log_cumulative = np.logaddexp.accumulate(log_jumps)
    moments = _BaselineMoments.from_jumps(log_jumps, 2 * log_jumps,
                                          np.zeros((2, len(fit.joint_covariance))), log_cumulative)
    fit = replace(fit, baseline=(CoxCovarianceBaseline(0, np.array([1., 2.]), log_cumulative, moments),))
    result = fit.predict_survival([1, 2, 3], [[0]], entry=1, confidence_level=.95)
    np.testing.assert_array_equal(result.cumulative_hazard, [[0, 1, 1]])
    np.testing.assert_array_equal(result.cumulative_hazard_se, [[0, 1, 1]])
    np.testing.assert_allclose(result.survival_se, np.exp(-1) * np.array([[0, 1, 1]]))

    marginal = fit.predict_marginal_survival([1, 2, 3], [[0]], entry=1, random_variance=1, confidence_level=.95)
    assert 0 < marginal.cumulative_hazard[0, 1] < 1e-18
    assert 1.3 < marginal.cumulative_hazard_se[0, 1] / marginal.cumulative_hazard[0, 1] < 1.42
    np.testing.assert_array_equal(marginal.survival, [[1, 1, 1]])


def test_censor_only_stratum_predicts_survival_one():
    case = CASES[1]
    groups = np.asarray(case["stratum"])
    fit = _fit({**case, "event": np.asarray(case["event"]) & (groups == 1)})
    assert not len(fit.baseline[1].times)
    with pytest.raises(ValueError, match="strata are required"):
        fit.predict_survival([0, 1, 4], [[.3]])
    result = fit.predict_survival([0, 1, 4], [[.3]], strata=2, offset=80)
    np.testing.assert_array_equal(result.survival, np.ones((1, 3)))
