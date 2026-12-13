import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multilevel import meta_multilevel
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "meta_random_slopes"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
INFLUENCE_TARGETS = REFERENCE / "influence-targets.json"
INFLUENCE_EXPECTED = json.loads((REFERENCE / "influence-expected.json").read_text())["results"]
PROFILE_TARGETS = REFERENCE / "profile-targets.json"
PROFILE_CASES = json.loads(PROFILE_TARGETS.read_text())
PROFILE_EXPECTED = json.loads((REFERENCE / "profile-expected.json").read_text())["results"]


def _inputs():
    study = np.repeat(np.arange(1, 15), 5)
    slot = np.tile(np.arange(1, 6), 14)
    i = np.arange(1, len(study) + 1)
    time = (slot - 3) / 2 + .08 * (study % 3 - 1)
    dose = (i * 9 % 19 - 9) / 6
    centre = (3 * study + slot) % 9 + 1
    site = study % 4 + 1
    between = np.sin(study * .41)
    a = .48 * np.sin(study * .93) + .23 * np.cos(study * .59)
    b = .42 * np.sin(study * .93) + .33 * np.cos(study * 1.42)
    y = (.24 + .19 * time - .13 * dose + .17 * between + a + b * time
         + .21 * np.sin(centre * 1.1) + .33 * np.cos(centre * 1.3) * dose
         + .14 * np.cos(site * 1.7) + .15 * np.cos(i * 1.81))
    v = np.diag(.026 + (i * 5 % 17) / 260) + .015 * (study[:, None] == study)
    v += .002 * np.outer(np.cos(i * .63), np.cos(i * .63))
    return y, v, study, centre, site, np.column_stack((time, dose, between))


def _fit(case, *, constraints=None, profile=False, sparse=False):
    y, v, study, centre, site, x = _inputs()
    terms = {"study": MetaRandomSlopeTerm(study, x[:, 0])}
    scalar, fixed = None, None
    if case["id"] == "gen_with_scalar":
        scalar = {"centre": centre}
    elif case["id"] == "gdiag_no_intercept":
        terms["study"] = MetaRandomSlopeTerm(study, x[:, :2], "GDIAG", intercept=False)
    else:
        terms["centre"] = MetaRandomSlopeTerm(centre, x[:, 1], "GDIAG")
        scalar, fixed = {"site": site}, {"site": .023}
        if case["id"] == "fixed_study":
            terms["study"] = MetaRandomSlopeTerm(study, x[:, 0], covariance=[[.08, -.0192], [-.0192, .045]])
    if constraints is not None:
        terms["study"] = replace(terms["study"], variances=constraints.get("tau2"), correlations=constraints.get("rho"))
        if "centre" in terms:
            terms["centre"] = replace(terms["centre"], variances=constraints.get("gamma2"),
                                      correlations=constraints.get("phi"))
    return meta_random_slopes(
        y, v, terms, moderators=x, random_intercepts=scalar, fixed_variances=fixed,
        method=case["method"], test=case["test"], dfs=case["dfs"],
        confidence_level=.9 if constraints is not None else .95, profile=profile, sparse=sparse,
    )


def _check(case, expected, *, sparse=False):
    from scipy.sparse import issparse

    result = _fit(case, sparse=sparse)
    assert issparse(result.fit.marginal_covariance) == sparse
    assert result.random_covariances.keys() == expected["covariances"].keys()
    for name, covariance in result.random_covariances.items():
        reference = expected["covariances"][name]
        np.testing.assert_allclose(covariance, reference, atol=3e-6, rtol=0)
        sd = np.sqrt(np.diag(reference))
        np.testing.assert_allclose(result.random_correlations[name], np.array(reference) / np.outer(sd, sd), atol=3e-5)
    fit = result.fit
    target = expected["variances"] or {}
    assert fit.variance_components.keys() == target.keys()
    for name in target:
        assert fit.variance_components[name] == pytest.approx(target[name], abs=3e-6)
    comparisons = dict(
        coefficients=fit.coefficients, coefficient_covariance=fit.inference.covariance,
        se=fit.inference.standard_errors, p=fit.inference.p_values, confidence_intervals=fit.inference.confidence_intervals,
        marginal_diag=fit.marginal_covariance.diagonal(), omnibus=fit.omnibus.statistic, omnibus_p=fit.omnibus.p_value,
        heterogeneity=fit.heterogeneity.statistic,
    )
    for name, observed in comparisons.items():
        np.testing.assert_allclose(observed, expected[name], atol=6e-6, rtol=3e-5, err_msg=name)
    assert fit.log_likelihood == pytest.approx(expected["likelihood"], abs=5e-8, rel=0)
    if case["test"] == "t":
        np.testing.assert_array_equal(fit.inference.degrees_of_freedom, expected["df"])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("sparse", [False, True])
def test_random_slopes_match_r_snapshot(case, sparse):
    _check(case, EXPECTED[case["id"]], sparse=sparse)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_random_slopes_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        check=True, capture_output=True, text=True, timeout=80,
    )
    expected = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, expected[case["id"]])
        _check(case, expected[case["id"]], sparse=True)


def _check_profiles(case, reference, sparse=False):
    constraints = PROFILE_CASES[case["id"]]
    parameters = {
        "tau2": ("study", "variance"), "rho": ("study", "correlation"),
        "gamma2": ("centre", "variance"), "phi": ("centre", "correlation"),
    }
    targets, intervals = {}, {}
    for entry in reference["intervals"]:
        parameter, index = entry["parameter"].split(".")
        name, kind = parameters[parameter]
        key = kind, int(index) - 1
        targets.setdefault(name, []).append(key)
        intervals[name, key] = entry
    result = _fit(case, constraints=constraints, profile=targets, sparse=sparse)
    for field, name in (("first", "study"), ("second", "centre")):
        if name in result.random_covariances:
            np.testing.assert_allclose(result.random_covariances[name], reference[field], atol=2e-6, rtol=0)
    for (name, key), entry in intervals.items():
        observed = result.parameter_intervals[name][key]
        assert not entry["lower_sign"] and not entry["upper_sign"]
        assert observed.estimate == pytest.approx(entry["estimate"], abs=2e-6)
        np.testing.assert_allclose([observed.lower, observed.upper], entry["endpoints"], atol=2e-6, rtol=0)


@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in PROFILE_CASES],
                         ids=lambda case: case["id"])
def test_partial_slope_constraints_and_profiles_match_r_snapshot(case):
    _check_profiles(case, PROFILE_EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_partial_slope_constraints_and_profiles_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json"),
         str(PROFILE_TARGETS), "--profiles"],
        check=True, capture_output=True, text=True, timeout=120,
    )
    expected = json.loads(run.stdout)["results"]
    for case in CASES:
        if case["id"] in expected:
            _check_profiles(case, expected[case["id"]])


def _check_influence(case, reference, sparse=False):
    _, _, _, _, site, _ = _inputs()
    result = meta_influence(_fit(case, sparse=sparse).fit, cluster=site)
    assert result.labels == tuple(reference["labels"])
    assert not result.failed_cases
    checks = {
        "cook": result.cooks_distance, "dfbetas": result.dfbetas, "studentized": result.studentized_residuals,
        "se": result.residual_standard_errors, "chi_squared": result.cluster_chi_squared,
    }
    for name, values in checks.items():
        np.testing.assert_allclose(values, reference[name], atol=2e-6, rtol=3e-6)
    for name, covariance in result.deleted_parameters.items():
        expected = [case["covariances"][name] for case in reference["deleted"]]
        np.testing.assert_allclose(covariance, expected, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        result.deleted_coefficients, [case["coefficients"] for case in reference["deleted"]], atol=2e-6,
    )
    np.testing.assert_allclose(
        result.deleted_variances, [case["sigma2"] for case in reference["deleted"]], atol=2e-6,
    )


@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in INFLUENCE_EXPECTED],
                         ids=lambda case: case["id"])
def test_random_slope_deletions_match_r_snapshot(case):
    _check_influence(case, INFLUENCE_EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_random_slope_deletions_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json"), str(INFLUENCE_TARGETS)],
        check=True, capture_output=True, text=True, timeout=120,
    )
    expected = json.loads(run.stdout)["results"]
    for case in CASES:
        if case["id"] in expected:
            _check_influence(case, expected[case["id"]])


def test_scaling_the_random_design_does_not_change_marginal_covariance():
    y, v, study, _, _, x = _inputs()
    base = meta_random_slopes(y, v, {"study": MetaRandomSlopeTerm(study, x[:, 0])}, moderators=x)
    transformed = meta_random_slopes(y, v, {"study": MetaRandomSlopeTerm(study, x[:, 0] * 250)}, moderators=x)
    np.testing.assert_allclose(transformed.fit.marginal_covariance, base.fit.marginal_covariance, atol=4e-8, rtol=0)
    np.testing.assert_allclose(transformed.random_covariances["study"] * [1, 250] * np.array([[1], [250]]),
                               base.random_covariances["study"], atol=4e-8, rtol=0)
    site = study % 4
    diagnostics = meta_influence(base.fit, cluster=site)
    rescaled = meta_influence(transformed.fit, cluster=site)
    assert not diagnostics.failed_cases and not rescaled.failed_cases
    np.testing.assert_allclose(diagnostics.cooks_distance, rescaled.cooks_distance, atol=1e-7)
    np.testing.assert_allclose(
        rescaled.deleted_parameters["study"] * np.outer([1, 250], [1, 250]),
        diagnostics.deleted_parameters["study"], atol=4e-8, rtol=0,
    )


def test_partial_slope_constraints_keep_original_units_in_profiles_and_refits():
    y, v, study, _, site, x = _inputs()
    factors = np.array([8., 25.])
    target = ("variance", 1)
    design = x[:, :2]
    term = MetaRandomSlopeTerm(study, design, "GDIAG", intercept=False, variances=[.11, None])
    base = meta_random_slopes(y, v, {"study": term}, moderators=x, method="ML", profile={"study": [target]})
    rescaled = meta_random_slopes(y, v, {"study": replace(term, predictors=design * factors,
        variances=[.11 / factors[0]**2, None])}, moderators=x, method="ML", profile={"study": [target]})
    a, b = base.parameter_intervals["study"][target], rescaled.parameter_intervals["study"][target]
    np.testing.assert_allclose([a.estimate, a.lower, a.upper],
                               np.array([b.estimate, b.lower, b.upper]) * factors[1]**2, atol=8e-8)
    first, second = (meta_influence(fit.fit, cluster=site) for fit in (base, rescaled))
    assert not first.failed_cases and not second.failed_cases
    np.testing.assert_allclose(first.deleted_parameters["study"][:, 0, 0], .11)
    np.testing.assert_allclose(first.deleted_parameters["study"],
                               second.deleted_parameters["study"] * np.outer(factors, factors), atol=8e-8)
    np.testing.assert_allclose(first.cooks_distance, second.cooks_distance, atol=8e-8)


def test_profiling_an_extra_variance_preserves_reestimation_with_known_slopes():
    y, v, study, centre, site, x = _inputs()
    slopes = {"study": MetaRandomSlopeTerm(study, x[:, 0], covariance=[[.08, -.0192], [-.0192, .045]])}
    options = dict(moderators=x, random_intercepts={"centre": centre})
    plain = meta_random_slopes(y, v, slopes, **options)
    profiled = meta_random_slopes(y, v, slopes, **options, profile=True)
    assert profiled.parameter_intervals == {} and "centre" in profiled.fit.variance_intervals
    ordinary, with_profile = (meta_influence(model.fit, cluster=site) for model in (plain, profiled))
    assert not ordinary.failed_cases and not with_profile.failed_cases
    np.testing.assert_allclose(with_profile.deleted_variances, ordinary.deleted_variances, atol=1e-7)
    np.testing.assert_allclose(with_profile.cooks_distance, ordinary.cooks_distance, atol=1e-7)


def test_random_intercept_special_case_and_aliased_terms():
    y, v, study, _, _, x = _inputs()
    fit = meta_random_slopes(y, v, {"study": MetaRandomSlopeTerm(study)}, moderators=x)
    ordinary = meta_multilevel(y, v, moderators=x, random_intercepts={"study": study})
    assert fit.fit.log_likelihood == pytest.approx(ordinary.log_likelihood, abs=1e-10, rel=0)
    np.testing.assert_allclose(fit.random_covariances["study"], [[ordinary.variance_components["study"]]], atol=1e-7)
    with pytest.raises(ValueError, match="not identifiable"):
        meta_random_slopes(
            y, v, {"a": MetaRandomSlopeTerm(study, x[:, 0]), "b": MetaRandomSlopeTerm(study, x[:, 0])}, moderators=x,
        )
    with pytest.raises(ValueError, match="must be diagonal"):
        meta_random_slopes(
            y, v, {"a": MetaRandomSlopeTerm(study, x[:, 0], "GDIAG", covariance=[[.2, .1], [.1, .2]])}, moderators=x,
        )


def test_fixed_random_slope_covariance_allows_estimation_of_scalar_terms():
    y, v, study, centre, _, x = _inputs()
    g = np.array([[.15, -.03], [-.03, .08]])
    terms = {"study": MetaRandomSlopeTerm(study, x[:, 0], covariance=g)}
    fit = meta_random_slopes(y, v, terms, moderators=x, random_intercepts={"centre": centre})
    z = np.column_stack((np.ones(len(y)), x[:, 0]))
    kernel = (study[:, None] == study) * np.einsum("ij,jk,lk->il", z, g, z)
    ordinary = meta_multilevel(y, v + kernel, moderators=x, random_intercepts={"centre": centre})
    np.testing.assert_array_equal(fit.random_covariances["study"], g)
    np.testing.assert_allclose(fit.fit.coefficients, ordinary.coefficients, atol=1e-11)
    np.testing.assert_allclose(fit.fit.marginal_covariance, ordinary.marginal_covariance, atol=1e-11)

@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in PROFILE_CASES],
                         ids=lambda case: case["id"])
def test_sparse_slope_profiles_match_recorded_r(case):
    _check_profiles(case, PROFILE_EXPECTED[case["id"]], sparse=True)


@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in INFLUENCE_EXPECTED],
                         ids=lambda case: case["id"])
def test_sparse_slope_deletions_match_recorded_r(case):
    _check_influence(case, INFLUENCE_EXPECTED[case["id"]], sparse=True)
