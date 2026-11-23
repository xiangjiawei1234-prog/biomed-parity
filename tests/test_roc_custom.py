import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import gamma, logistic, norm, weibull_min

from biomed_parity.roc_parametric import ParametricDensityModel, smooth_parametric_roc
from biomed_parity.roc_point_test import ROCPointSmoothing, bootstrap_roc_point_test
from biomed_parity.roc_smooth_bootstrap import (
    bootstrap_smooth_auc_ci,
    bootstrap_smooth_paired_test,
    bootstrap_smooth_sensitivity_ci,
    bootstrap_smooth_unpaired_test,
)
from biomed_parity.roc_smoothing import smooth_roc


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "roc_custom"
INPUT = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
MAIN = INPUT["datasets"]["main"]
OTHER = INPUT["datasets"]["independent"]


def gaussian_density(x, *, n, lower, upper, bw, kernel):
    return norm.pdf(np.linspace(lower, upper, n)[:, None], loc=x, scale=0.82 * bw).mean(axis=1)


def shifted_density(x, *, n, lower, upper, bw, kernel):
    grid = np.linspace(lower, upper, n)[:, None]
    return {"y": logistic.pdf(grid, loc=x + 0.07, scale=0.63 * bw).mean(axis=1)}


def gamma_logpdf(x, *, rate, shape):
    return gamma.logpdf(x, shape, scale=1 / rate)


CALLBACKS = {
    "gaussian": gaussian_density, "shifted": shifted_density, "default": None,
    "numeric": [1, 3, 4, 4, 3, 2, 2, 1, 0.4],
}
MODELS = {
    "logistic": ParametricDensityModel(
        "logistic", lambda x, *, location, scale: logistic.logpdf(x, loc=location, scale=scale),
        {"location": 1.25, "scale": 0.6}, bounds={"scale": (1e-4, None)},
    ),
    "weibull": ParametricDensityModel(
        "weibull", lambda x, *, shape, scale: weibull_min.logpdf(x, shape, scale=scale),
        {"shape": 1.9, "scale": 1.5}, bounds={"shape": (1e-4, None), "scale": (1e-4, None)},
    ),
    "gamma_fixed": ParametricDensityModel(
        "gamma_fixed", gamma_logpdf, {"rate": 1.6}, {"shape": 2.4}, {"rate": (1e-4, None)},
    ),
    "normal": "normal",
}


def _options(case):
    if case["method"] == "density":
        return dict(density_controls=CALLBACKS[case["control"]], density_cases=CALLBACKS[case["case"]],
                    bw=case.get("bw", "nrd0"), kernel=case.get("kernel", "gaussian"),
                    adjust=case.get("adjust", 1.0), cut=case.get("cut", 3.0))
    return dict(control_distribution=MODELS[case["control"]], case_distribution=MODELS[case["case"]])


def _curve(case, expected):
    method = case["method"]
    settings = dict(
        n=case["n"], direction=case.get("direction", "<"), percent=case.get("percent", False),
        partial_auc=case.get("partial_auc"), focus=case.get("focus", "specificity"),
        standardize=case.get("standardize", False), allow_below_chance=True, **_options(case),
    )
    if method == "fitdistr":
        fit = smooth_parametric_roc(MAIN["labels"], MAIN["first"], **settings)
        for result, reference in ((fit.control_fit, expected["control"]), (fit.case_fit, expected["case"])):
            assert result.distribution == reference["distribution"]
            assert result.parameter_names == tuple(reference["names"])
            np.testing.assert_allclose(result.estimates, reference["estimates"], rtol=2e-6, atol=3e-7)
            np.testing.assert_allclose(result.covariance, reference["observed_covariance"], rtol=5e-5, atol=2e-7)
            np.testing.assert_allclose(result.standard_errors, np.sqrt(np.diag(result.covariance)), atol=1e-14)
            assert result.log_likelihood == pytest.approx(reference["log_likelihood"], abs=2e-9)
    else:
        fit = smooth_roc(MAIN["labels"], MAIN["first"], method=method, **settings)
    assert fit.direction == expected["direction"]
    tolerance = 6e-5 if method == "fitdistr" and settings["percent"] else 6e-7 if method == "fitdistr" else 1e-12
    np.testing.assert_allclose(fit.specificity, expected["specificity"], atol=tolerance, rtol=0)
    np.testing.assert_allclose(fit.sensitivity, expected["sensitivity"], atol=tolerance, rtol=0)
    assert fit.auc == pytest.approx(expected["auc"], abs=tolerance)


def _bootstrap(case, expected):
    kind = case["kind"]
    options = _options(case)
    labels, scores = MAIN["labels"], MAIN["first"]
    settings = dict(method=case["method"], n=case["n"], **options)
    first_indices = expected["indices_first"]
    if kind == "auc":
        fit = bootstrap_smooth_auc_ci(
            labels, scores, bootstrap_indices=first_indices, confidence_level=case["confidence"],
            percent=case["percent"], partial_auc=case["partial_auc"], standardize=case["standardize"], **settings,
        )
        assert fit.auc == pytest.approx(expected["observed"][0], abs=1e-11)
        np.testing.assert_allclose(
            [fit.confidence_interval[0], fit.median, fit.confidence_interval[1]],
            expected["intervals"][0], rtol=0, atol=1e-11,
        )
    elif kind == "sensitivity":
        fit = bootstrap_smooth_sensitivity_ci(
            labels, scores, case["targets"], bootstrap_indices=first_indices,
            confidence_level=case["confidence"], **settings,
        )
        np.testing.assert_allclose(fit.sensitivity, expected["observed"], rtol=0, atol=7e-7)
        np.testing.assert_allclose(fit.intervals, expected["intervals"], rtol=0, atol=7e-7)
    elif kind == "paired":
        fit = bootstrap_smooth_paired_test(
            labels, scores, MAIN["second"], alternative=case["alternative"],
            bootstrap_indices=first_indices, **settings,
        )
        assert fit.auc_1 == pytest.approx(expected["observed"][0], abs=1e-12)
        assert fit.auc_2 == pytest.approx(expected["second"], abs=1e-12)
    elif kind == "unpaired":
        fit = bootstrap_smooth_unpaired_test(
            labels, scores, OTHER["labels"], OTHER["first"], alternative=case["alternative"],
            bootstrap_indices_1=first_indices, bootstrap_indices_2=expected["indices_second"], **settings,
        )
        assert fit.auc_1 == pytest.approx(expected["observed"][0], abs=7e-7)
        assert fit.auc_2 == pytest.approx(expected["second"], abs=7e-7)
    else:
        first = ROCPointSmoothing(case["method"], case["n"], **options)
        second = ROCPointSmoothing("fitdistr", case["n"], control_distribution=MODELS["gamma_fixed"],
                                   case_distribution=MODELS["gamma_fixed"])
        fit = bootstrap_roc_point_test(
            labels, scores, MAIN["second"], specificity=case["target"], bootstrap_indices_1=first_indices,
            alternative=case["alternative"], smoothing_1=first, smoothing_2=second,
        )
        assert fit.estimate_1 == pytest.approx(expected["observed"][0], abs=1e-12)
        assert fit.estimate_2 == pytest.approx(expected["second"], abs=7e-7)
    if kind in ("paired", "unpaired", "point"):
        tolerance = 1e-12 if kind == "paired" else 8e-6
        for name in ("standard_error", "statistic", "p_value"):
            assert getattr(fit, name) == pytest.approx(expected[name], abs=tolerance)
    assert fit.omitted_resamples == 0
    assert fit.n_resamples == case["n_draws"]


@pytest.mark.parametrize("case", INPUT["curves"], ids=lambda spec: spec["id"])
def test_custom_curves_against_proc(case):
    _curve(case, EXPECTED["curves"][case["id"]])


@pytest.mark.parametrize("case", INPUT["bootstrap"], ids=lambda spec: spec["id"])
def test_custom_bootstrap_against_proc(case):
    _bootstrap(case, EXPECTED["bootstrap"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_roc_custom():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120,
    )
    actual = json.loads(run.stdout)
    for case in INPUT["curves"]:
        _curve(case, actual["curves"][case["id"]])
    for case in INPUT["bootstrap"]:
        _bootstrap(case, actual["bootstrap"][case["id"]])


def test_gamma_fixed_shape_closed_form_and_active_bound():
    labels, scores = [0, 0, 0, 1, 1, 1], np.array([0.6, .8, 1.2, -1.4, .9, 1.7])
    interior = smooth_parametric_roc(labels, scores, control_distribution=MODELS["gamma_fixed"])
    rate = 2.4 / scores[:3].mean()
    assert interior.control_fit.estimates[0] == pytest.approx(rate, rel=1e-8)
    np.testing.assert_allclose(interior.control_fit.covariance, [[rate**2 / (3 * 2.4)]], rtol=1e-6)
    np.testing.assert_equal(interior.specificity[0], 0)
    bound = ParametricDensityModel("bounded_gamma", gamma_logpdf, {"rate": 1.6}, {"shape": 2.4},
                                  {"rate": (0.1, 2.0)})
    constrained = smooth_parametric_roc(labels, scores, control_distribution=bound)
    assert constrained.control_fit.estimates[0] == 2.0
    assert constrained.control_fit.covariance is None
    assert constrained.control_fit.standard_errors is None


def test_density_bootstrap_rejects_nonrefittable_grid_vector():
    with pytest.raises(ValueError, match="callable densities"):
        bootstrap_smooth_auc_ci(MAIN["labels"], MAIN["first"], method="density",
                                density_controls=[1, 2, 3], n_resamples=2)


def test_callback_contract_validation():
    with pytest.raises(ValueError, match="numeric 'y' entry"):
        smooth_roc(MAIN["labels"], MAIN["first"], method="density", density_controls=lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="same length"):
        smooth_roc(MAIN["labels"], MAIN["first"], method="density", n=8,
                   density_cases=lambda *args, **kwargs: np.ones(6))


def test_custom_model_requires_vectorized_valid_start():
    wrong_shape = ParametricDensityModel("wrong_shape", lambda x, rate: -1.0, {"rate": 1.0})
    with pytest.raises(ValueError, match="one real value per score"):
        smooth_parametric_roc(MAIN["labels"], MAIN["first"], case_distribution=wrong_shape)
    wrong_start = ParametricDensityModel("wrong_start", gamma_logpdf, {"rate": 2.0}, {"shape": 2.4},
                                        {"rate": (0.1, 0.8)})
    with pytest.raises(ValueError, match="must lie within"):
        smooth_parametric_roc(MAIN["labels"], MAIN["first"], case_distribution=wrong_start)


def test_custom_grid_rejects_an_infinite_density_at_an_observed_endpoint():
    model = ParametricDensityModel(
        "singular_gamma", gamma_logpdf, {"rate": 1.}, {"shape": 0.5}, {"rate": (1e-4, None)},
    )
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.5, 0.8, 0., 1., 2.]
    with pytest.raises(ValueError, match="finite values or negative infinity"):
        smooth_parametric_roc(labels, scores, control_distribution=model)


def test_density_callbacks_are_refitted_on_each_pooled_grid():
    seen = []
    def audit(x, **settings):
        seen.append((x.copy(), settings))
        return gaussian_density(x, **settings)

    indices = np.array([[0, 1, 2, 4, 4, 4], [0, 0, 1, 3, 4, 5]])
    bootstrap_smooth_auc_ci(
        [0, 0, 0, 1, 1, 1], [1., 2., 3., 4., 5., 10.], method="density",
        density_controls=audit, density_cases=audit, n=16, bw=.4, adjust=.5, cut=2,
        bootstrap_indices=indices,
    )
    assert len(seen) == 6
    np.testing.assert_array_equal(seen[2][0], [1., 2., 3.])
    np.testing.assert_array_equal(seen[3][0], [5., 5., 5.])
    assert seen[2][1] == seen[3][1] == dict(n=16, lower=.6, upper=5.4, bw=.2, kernel="gaussian")
