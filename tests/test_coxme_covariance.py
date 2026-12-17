import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.cox_zph import cox_zph_mixed
from biomed_parity._coxme_profile import _profile_intervals
from biomed_parity.coxme_covariance import coxme_covariance, coxme_covariance_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "coxme_covariance"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
RANDOM_DESIGN = json.loads((REFERENCE / "expected-random-design.json").read_text())
CASES = ("kernel", "fixed_kernel", "efron_kernel", "multiple_kernels", "stratified_weighted", "offset_weighted")


def _fit(reference, case, *, hold_scales=False):
    data = reference["data"]
    kernel = np.asarray(reference["kernel"])
    x = np.column_stack((data["x"], data["z"]))
    weighted = case in ("stratified_weighted", "offset_weighted")
    delayed = case == "efron_kernel" or weighted
    kernel_scales = None
    if hold_scales or case == "fixed_kernel":
        kernel_scales = np.atleast_1d(reference["cases"][case]["variance"]["center"])
    if case == "multiple_kernels":
        kernel = np.stack((kernel, np.eye(len(kernel))))
    return coxme_covariance(data["stop"] if delayed else data["time"], data["event"], x, data["center"], kernel,
                            kernel_scales=kernel_scales, start=data["start"] if delayed else None,
                            strata=data["cohort"] if weighted else None, weights=data["case_weight"] if weighted else None,
                            offset=data["known_offset"] if case == "offset_weighted" else None,
                            ties="efron" if delayed else "breslow")


def _check(result, expected, fixed_scale_fit):
    assert result.event_count == expected["counts"][0]
    assert result.integrated_df == expected["df"][0]
    assert fixed_scale_fit.effective_df == pytest.approx(expected["df"][1], abs=1e-8, rel=0)
    for index, kind in enumerate(("integrated", "penalized")):
        test = result.likelihood_test(kind)
        actual = [test.statistic, test.df, test.pvalue, test.aic_gain, test.bic_gain]
        np.testing.assert_allclose(actual, expected["chi"][index], atol=.0055, rtol=0)
    contrast = fixed_scale_fit.contrast([[1, 0], [0, 1], [1, -1]], confidence_level=.90)
    actual = np.column_stack((contrast.log_hazard_ratio, contrast.hazard_ratio, contrast.standard_error,
                              contrast.z, contrast.pvalue, contrast.lower, contrast.upper))
    np.testing.assert_allclose(actual, expected["tests"], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.coefficients, expected["beta"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(result.covariance, expected["fixed_covariance"], atol=3e-8, rtol=0)
    np.testing.assert_allclose(result.kernel_scales, np.atleast_1d(expected["variance"]["center"]), rtol=4e-4)
    mode = result if result.offset is None else fixed_scale_fit
    np.testing.assert_allclose(mode.random_effects, expected["random"]["center"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(mode.linear_predictor, expected["linear"], atol=3e-5, rtol=0)
    np.testing.assert_allclose(result.integrated_log_likelihood, expected["loglik"][0], atol=5e-8, rtol=0)
    np.testing.assert_allclose(fixed_scale_fit.partial_log_likelihood, expected["loglik"][1], atol=1e-7, rtol=0)
    np.testing.assert_allclose(fixed_scale_fit.penalized_log_likelihood, expected["raw_loglik"][2], atol=1e-7, rtol=0)
    np.testing.assert_allclose(result.null_log_likelihood, expected["raw_loglik"][0], atol=1e-9, rtol=0)


@pytest.fixture(scope="module")
def fits():
    return {case: _fit(EXPECTED, case) for case in CASES}


@pytest.mark.parametrize("case", CASES)
def test_cluster_kernel_cox_matches_saved_coxme(fits, case):
    _check(fits[case], EXPECTED["cases"][case], _fit(EXPECTED, case, hold_scales=True))


def test_offset_constant_shift_preserves_cox_fit():
    data = EXPECTED["data"]
    x = np.column_stack((data["x"], data["z"]))
    known = np.asarray(data["known_offset"])
    fit = _fit(EXPECTED, "offset_weighted", hold_scales=True)
    np.testing.assert_allclose(fit.risk_linear_predictor, EXPECTED["cases"]["offset_weighted"]["linear"] + known,
                               atol=3e-5, rtol=0)
    shifted = coxme_covariance(data["stop"], data["event"], x, data["center"], EXPECTED["kernel"], start=data["start"],
                               strata=data["cohort"], weights=data["case_weight"], offset=known + 50,
                               kernel_scales=fit.kernel_scales)
    np.testing.assert_allclose(shifted.coefficients, fit.coefficients, atol=1e-10, rtol=0)
    np.testing.assert_allclose(shifted.risk_linear_predictor, fit.risk_linear_predictor + 50, atol=1e-9, rtol=0)
    np.testing.assert_allclose(shifted.null_log_likelihood, fit.null_log_likelihood, atol=1e-10, rtol=0)


def test_explicit_covariance_order_and_time_origin(fits):
    data = EXPECTED["data"]
    x, kernel = np.column_stack((data["x"], data["z"])), np.asarray(EXPECTED["kernel"])
    reference = fits["fixed_kernel"]
    result = coxme_covariance(np.asarray(data["time"]) - 20, data["event"], x, data["center"], kernel[::-1, ::-1],
                              cluster_order=reference.cluster_ids[::-1], kernel_scales=[.48], ties="breslow")
    np.testing.assert_allclose(result.coefficients, reference.coefficients, atol=1e-12)
    np.testing.assert_allclose(result.random_effects, reference.random_effects[::-1], atol=1e-12)
    np.testing.assert_allclose(result.linear_predictor, reference.linear_predictor, atol=1e-12)


def test_kernel_scales_must_be_identifiable():
    data = EXPECTED["data"]
    x, kernel = np.column_stack((data["x"], data["z"])), np.asarray(EXPECTED["kernel"])
    with pytest.raises(ValueError, match="linearly independent"):
        coxme_covariance(data["time"], data["event"], x, data["center"], np.stack((kernel, 2 * kernel)))


def _live_reference(script, *args):
    library = os.environ.get("BIOMED_COXME_REFERENCE_LIB")
    if not library:
        pytest.skip("set BIOMED_COXME_REFERENCE_LIB to the coxme R library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / script), *args], check=True, capture_output=True,
                            text=True, env=dict(os.environ, R_LIBS_USER=paths))
    return json.loads(result.stdout)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_cluster_kernel_cox_matches_live_coxme(fits):
    reference = _live_reference("oracle.R")
    for case in CASES:
        _check(fits[case], reference["cases"][case], _fit(reference, case, hold_scales=True))


def _fit_random_design(reference, *, hold_scales=False, reverse=False):
    data = reference["data"]
    x = np.column_stack((data["x"], data["z"]))
    site, site_code = np.unique(data["site"], return_inverse=True)
    lab, lab_code = np.unique(data["lab"], return_inverse=True)
    site_design = np.eye(len(site))[site_code]
    z = np.column_stack((site_design, site_design * x[:, :1], np.eye(len(lab))[lab_code]))
    kernels = np.asarray(reference["kernels"])
    labels = reference["labels"]
    if reverse:
        z, kernels, labels = z[:, ::-1], kernels[:, ::-1, ::-1], labels[::-1]
    scales = reference["fit"]["variance"] if hold_scales else None
    return coxme_covariance_design(data["time"], data["event"], x, z, kernels, random_effect_ids=labels,
                                   kernel_scales=scales, start=data["entry"], offset=data["known_offset"], ties="breslow")


@pytest.fixture(scope="module")
def random_design_fit():
    return _fit_random_design(RANDOM_DESIGN)


def _check_random_design(fit, reference):
    expected = reference["fit"]
    fixed = _fit_random_design(reference, hold_scales=True)
    assert fit.random_effect_ids == tuple(reference["labels"])
    np.testing.assert_allclose(fit.kernel_scales, expected["variance"], rtol=4e-4, atol=0)
    np.testing.assert_allclose(fit.integrated_log_likelihood, expected["integrated"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(fixed.coefficients, expected["beta"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.covariance, expected["fixed_covariance"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.random_effects, expected["random"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.linear_predictor, expected["linear"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.partial_log_likelihood, expected["partial"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.penalized_log_likelihood, expected["raw_loglik"][2], atol=1e-8, rtol=0)
    np.testing.assert_allclose(fixed.null_log_likelihood, expected["raw_loglik"][0], atol=1e-8, rtol=0)

    data = reference["data"]
    design = np.column_stack((data["x"], data["z"]))
    for model, tolerance in ((fixed, 1e-9), (fit, 6e-5)):
        for include, expected_diag in zip((False, True), expected["diagnostics"], strict=True):
            result = cox_zph_mixed(model, data["time"], data["event"], design, entry=data["entry"],
                                   ties="breslow", include_offset=include)
            np.testing.assert_allclose(result.time, expected_diag["time"], atol=1e-13, rtol=0)
            np.testing.assert_allclose(result.transformed, expected_diag["x"], atol=1e-13, rtol=0)
            for field in ("table", "residuals", "variance"):
                np.testing.assert_allclose(getattr(result, field), expected_diag[field], atol=tolerance, rtol=0)



def test_crossed_random_design_matches_saved_coxme(random_design_fit):
    _check_random_design(random_design_fit, RANDOM_DESIGN)


def test_random_covariance_design_preserves_effect_order():
    regular = _fit_random_design(RANDOM_DESIGN, hold_scales=True)
    reversed_fit = _fit_random_design(RANDOM_DESIGN, hold_scales=True, reverse=True)
    assert reversed_fit.random_effect_ids == regular.random_effect_ids[::-1]
    np.testing.assert_allclose(reversed_fit.coefficients, regular.coefficients, atol=1e-10, rtol=0)
    np.testing.assert_allclose(reversed_fit.random_effects, regular.random_effects[::-1], atol=1e-10, rtol=0)
    np.testing.assert_allclose(reversed_fit.random_covariance, regular.random_covariance[::-1, ::-1], atol=1e-12, rtol=0)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_crossed_random_design_matches_live_coxme(random_design_fit):
    _check_random_design(random_design_fit, _live_reference("random-design.R", str(REFERENCE / "expected.json")))


@pytest.fixture(scope="module")
def scale_profiles():
    data = EXPECTED["data"]
    kernel = np.asarray(EXPECTED["kernel"])
    design = np.column_stack((data["x"], data["z"]))
    args = (data["time"], data["event"], design, data["center"])
    return {
        "single": coxme_covariance(*args, kernel, ties="breslow", profile_level=.90),
        "multiple": coxme_covariance(*args, [kernel, np.eye(len(kernel))], ties="breslow", profile_level=.90),
    }


def _check_profiles(scale_profiles, reference):
    for name, fit in scale_profiles.items():
        profile = fit.kernel_profile
        np.testing.assert_array_equal(profile.indices, np.arange(len(fit.kernel_scales)))
        assert profile.confidence_level == .90
        np.testing.assert_allclose(np.column_stack((profile.lower, profile.upper)), reference[name],
                                   atol=1e-5, rtol=0)


def test_kernel_profile_matches_coxme_refits(scale_profiles):
    _check_profiles(scale_profiles, json.loads((REFERENCE / "profile-expected.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_kernel_profile_matches_live_coxme(scale_profiles):
    _check_profiles(scale_profiles, _live_reference("profile.R", str(REFERENCE / "expected.json")))


def test_profile_preserves_units_and_skips_fixed_scales(scale_profiles):
    data = EXPECTED["data"]
    kernel = np.asarray(EXPECTED["kernel"])
    design = np.column_stack((data["x"], data["z"]))
    _, group = np.unique(data["center"], return_inverse=True)
    args = (data["time"], data["event"], design, np.eye(len(kernel))[group], [np.eye(len(kernel)), 5 * kernel])
    fit = coxme_covariance_design(*args, kernel_scales=[0, None], profile_level=.9, ties="breslow")
    np.testing.assert_array_equal(fit.kernel_profile.indices, [1])
    for endpoint in ("lower", "upper"):
        np.testing.assert_allclose(getattr(fit.kernel_profile, endpoint) * 5,
                                   getattr(scale_profiles["single"].kernel_profile, endpoint), atol=1e-6)
    with pytest.raises(ValueError, match="profile_level"):
        coxme_covariance_design(*args, profile_level=1.)
    with pytest.raises(ValueError, match="estimated"):
        coxme_covariance_design(*args, kernel_scales=[1, 0], profile_level=.90)


def test_profile_correlated_nuisance_and_flat_limits():
    covariance = np.array([[1., .2, .5], [.2, 2., -.1], [.5, -.1, 3.]])
    precision = np.linalg.inv(covariance)
    center = np.array([-.1, .7, -.9])

    def loss(scales):
        return .5 * np.einsum("i,ij,j", scales - center, precision, scales - center) + 12.

    result = _profile_intervals(loss, center, -12., np.ones(3), np.ones(3, dtype=bool), .95)
    radius = 1.95996398454 * np.sqrt(covariance.diagonal())
    np.testing.assert_allclose(np.log(result.lower), center - radius, atol=1e-7)
    np.testing.assert_allclose(np.log(result.upper), center + radius, atol=1e-7)
    flat = _profile_intervals(lambda x: 0., np.zeros(1), 0., np.ones(1), np.array([True]), .95)
    np.testing.assert_array_equal(flat.lower, [0.])
    np.testing.assert_array_equal(flat.upper, [np.inf])


SLOPES = json.loads((REFERENCE / "slopes.json").read_text())


@pytest.fixture(scope="module")
def slope_models():
    from biomed_parity.coxme_covariance import coxme_random_slopes

    models = []
    for d in SLOPES:
        x = np.array(d["design"])
        z = x[:, 0] if len(d["covariance"]) == 2 else x
        models.append(coxme_random_slopes(d["time"], d["event"], x, d["group"], z, ties=d["ties"]))
    return models


def _check_slopes(models, cases):
    for fit, case in zip(models, cases, strict=True):
        p = len(case["covariance"])
        assert fit.integrated_df == 2+p*(p+1)//2
        assert np.min(np.linalg.eigvalsh(fit.slope_covariance)) > 0
        np.testing.assert_allclose(fit.slope_covariance, case["covariance"], atol=1e-5, rtol=0)
        np.testing.assert_allclose(fit.coefficients, case["beta"], atol=1e-6, rtol=0)
        np.testing.assert_allclose(fit.random_effects.reshape(p, -1).T, case["random"], atol=2e-5, rtol=0)
        assert fit.integrated_log_likelihood == pytest.approx(case["integrated"], abs=1e-7)
        diag = cox_zph_mixed(fit, case["time"], case["event"], case["design"], ties=case["ties"])
        np.testing.assert_allclose(diag.table, case["table"], atol=2e-5, rtol=0)
        np.testing.assert_allclose(diag.residuals, case["residuals"], atol=2e-5, rtol=0)


def test_unstructured_slopes(slope_models):
    _check_slopes(slope_models, SLOPES)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_unstructured_slopes_live(slope_models):
    _check_slopes(slope_models, _live_reference("slopes.R"))


@pytest.mark.parametrize("slopes", [np.ones(6), np.arange(5), np.full(6, np.nan),
                                    np.column_stack((np.arange(6), np.arange(6)))])
def test_invalid_random_slopes(slopes):
    from biomed_parity.coxme_covariance import coxme_random_slopes

    with pytest.raises(ValueError):
        coxme_random_slopes(np.arange(6), np.ones(6), np.arange(6)[:, None], [1, 2, 3]*2, slopes)


@pytest.mark.parametrize("factor", [.001, 1000.])
def test_random_slopes_change_units(slope_models, factor):
    from biomed_parity.coxme_covariance import coxme_random_slopes

    d = SLOPES[1]
    design = np.asarray(d["design"])
    model = coxme_random_slopes(d["time"], d["event"], design, d["group"],
                                factor*design[:, 0], ties=d["ties"])
    restored = model.slope_covariance*np.outer([1, factor], [1, factor])
    np.testing.assert_allclose(restored, slope_models[1].slope_covariance, atol=2e-6, rtol=0)
    np.testing.assert_allclose(model.linear_predictor, slope_models[1].linear_predictor, atol=5e-6, rtol=0)
    assert model.integrated_log_likelihood == pytest.approx(slope_models[1].integrated_log_likelihood, abs=1e-8)
