import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import chi2

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multilevel import meta_multilevel
from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate, meta_multivariate_terms


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_multivariate_terms"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))
PROFILE_TARGETS = FIXTURES / "profile-targets.json"
PROFILE_EXPECTED = json.loads((FIXTURES / "profile-expected.json").read_text(encoding="utf-8"))
INFLUENCE_TARGETS = json.loads((FIXTURES / "influence-targets.json").read_text(encoding="utf-8"))
INFLUENCE_EXPECTED = json.loads((FIXTURES / "influence-expected.json").read_text(encoding="utf-8"))


def _inputs(case):
    study = np.repeat(np.arange(1, 25), 6)
    position = np.tile(np.arange(6), 24)
    endpoint = np.array([2, 1, 3, 1, 3, 2])[position]
    center = (2 * study + position) % 19
    visit = (study + 2 * position + study // 3) % 3 + 1
    levels = (1, 2, 3)
    second_levels = (0, .7, 2.3) if case["structures"][1] == "CAR" else levels
    occasion = np.asarray(second_levels)[visit - 1]
    index = np.arange(1, len(study) + 1)
    moderators = np.column_stack(((study % 5) / 4, (index * 11 % 17) / 13))
    v = .055 + (index * 9 % 17) / 350
    sampling = .15 * np.outer(np.sqrt(v), np.sqrt(v)) * (study[:, None] == study)
    np.fill_diagonal(sampling, v)
    terms = {
        "endpoint": MetaOutcomeTerm(study, endpoint, case["structures"][0], levels, case.get("tau2"), case.get("rho")),
        "visit": MetaOutcomeTerm(center, occasion, case["structures"][1], second_levels, case.get("gamma2"), case.get("phi")),
    }
    region = center % 4
    return sampling, moderators, terms, endpoint, visit, region


def _fit_case(case, reference, *, profile=False, sparse=False):
    sampling, moderators, terms, _, _, region = _inputs(case)
    return meta_multivariate_terms(
        reference["effects"], sampling, terms, moderators=moderators, method=case["method"],
        test="t", dfs="contain", confidence_level=.9, profile=profile, sparse=sparse,
        random_intercepts={"region": region} if case.get("extra") else None,
        fixed_variances={"region": .27} if case.get("extra") else None,
    )


def _check(case, reference, sparse=False):
    result = _fit_case(case, reference, sparse=sparse)
    sampling, _, terms, endpoint, visit, region = _inputs(case)
    fit = result.fit
    marginal = fit.marginal_covariance.toarray() if sparse else fit.marginal_covariance
    covariances = result.random_covariances
    assert result.structures == dict(zip(terms, case["structures"], strict=True))
    assert result.outcome_levels == {name: term.outcome_levels for name, term in terms.items()}
    rows, cols = np.array([(1, 1), (1, 2), (1, 4), (1, 14), (5, 6), (11, 34), (14, 70)]).T - 1
    checks = {
        "first": covariances["endpoint"], "second": covariances["visit"],
        "coefficients": fit.coefficients, "covariance": fit.inference.covariance,
        "confidence_intervals": fit.inference.confidence_intervals,
        "dfs": fit.inference.degrees_of_freedom, "likelihood": fit.log_likelihood,
        "omnibus": fit.omnibus.statistic, "qe": fit.heterogeneity.statistic,
        "marginal_entries": marginal[rows, cols],
    }
    for key, actual in checks.items():
        np.testing.assert_allclose(actual, reference[key], rtol=8e-6, atol=7e-7, err_msg=key)
    for name, codes in (("endpoint", endpoint - 1), ("visit", visit - 1)):
        group = np.asarray(terms[name].studies)
        sampling += covariances[name][codes[:, None], codes] * (group[:, None] == group)
    if case.get("extra"):
        assert fit.variance_components == {"region": .27}
        sampling += .27 * (region[:, None] == region)
    np.testing.assert_allclose(marginal, sampling, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_joint_outcome_covariances_match_r_snapshots(case):
    _check(case, EXPECTED["results"][case["id"]])
    _check(case, EXPECTED["results"][case["id"]], sparse=True)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_joint_outcome_covariances_match_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    results = json.loads(result.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])


def _check_profile(case, reference, sparse=False):
    parameters = {
        "tau2": ("endpoint", "variance"), "rho": ("endpoint", "correlation"),
        "gamma2": ("visit", "variance"), "phi": ("visit", "correlation"),
    }
    comparisons, selected = [], {}
    for item in reference["intervals"]:
        component, index = item["parameter"].split(".")
        name, kind = parameters[component]
        target = kind, int(index) - 1
        selected.setdefault(name, []).append(target)
        comparisons.append((name, target, item))
    result = _fit_case(case, EXPECTED["results"][case["id"]], profile=selected, sparse=sparse)
    assert result.fit.variance_intervals == {}
    assert {name: set(entries) for name, entries in result.parameter_intervals.items()} == {
        name: set(entries) for name, entries in selected.items()
    }
    for name, target, item in comparisons:
        assert not item["lower_sign"] and not item["upper_sign"]
        interval = result.parameter_intervals[name][target]
        np.testing.assert_allclose(interval.estimate, item["estimate"], rtol=8e-6, atol=6e-7)
        np.testing.assert_allclose([interval.lower, interval.upper], item["bounds"], atol=8e-7, rtol=0)


@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in PROFILE_EXPECTED["results"]],
                         ids=lambda case: case["id"])
def test_joint_outcome_profile_intervals_match_r_snapshots(case):
    _check_profile(case, PROFILE_EXPECTED["results"][case["id"]])
    _check_profile(case, PROFILE_EXPECTED["results"][case["id"]], sparse=True)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_joint_outcome_profile_intervals_match_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json"), str(PROFILE_TARGETS)],
        capture_output=True, text=True, check=True, timeout=180,
    )
    results = json.loads(result.stdout)["results"]
    for case in CASES:
        if case["id"] in results:
            _check_profile(case, results[case["id"]])


def test_profiles_reestimate_nuisance_scales_and_keep_the_zero_boundary():
    studies = np.repeat(np.arange(9), 2)
    regions = np.tile([0, 1], 9)
    outcomes = np.repeat("effect", 18)
    effects = .15 + .08 * np.sin(np.arange(18))
    sampling = np.repeat(.2, 18)
    ref = meta_multilevel(effects, sampling, random_intercepts={"study": studies, "region": regions}, profile=True)
    fit = meta_multivariate(effects, sampling, studies, outcomes,
                            random_intercepts={"region": regions}, structure="ID", profile=True)
    interval = fit.parameter_intervals[("variance", 0)]
    assert interval.estimate == interval.lower == 0
    np.testing.assert_allclose([interval.lower, interval.upper], ref.variance_intervals["study"], atol=1e-8)
    np.testing.assert_allclose(fit.fit.variance_intervals["region"], ref.variance_intervals["region"], atol=1e-8)
    with pytest.raises(ValueError, match="is fixed"):
        meta_multivariate(effects, sampling, studies, outcomes, variances=.25, profile=[("variance", 0)])
    with pytest.raises(ValueError, match="invalid profile parameter"):
        meta_multivariate(effects, sampling, studies, outcomes, profile=[("correlation", 0)])


def test_correlation_profile_stops_at_the_local_crossing():
    count, sigma2, variance = 16, .1, .7
    studies = np.repeat(np.arange(count), 2)
    outcomes = np.tile([0, 1], count)
    fit = meta_multivariate(np.full(len(studies), .15), np.full(len(studies), sigma2), studies, outcomes,
                            structure="CS", variances=variance, method="ML", profile=True)
    interval = fit.parameter_intervals[("correlation", 0)]
    # With a constant response the fitted residual is zero. The LR is set
    # by the determinant of each two-outcome marginal covariance block.
    total = sigma2 + variance
    threshold = np.sqrt((total**2 - (total**2 - variance**2) * np.exp(chi2.isf(.05, 1) / count)) / variance**2)
    assert abs(interval.estimate) == pytest.approx(1)
    sign = np.sign(interval.estimate)
    assert (interval.lower, interval.upper) == pytest.approx(sorted((sign, sign * threshold)), abs=2e-9)


def _influence_case(case, sparse=False):
    case_id = case["id"]
    _, _, terms, endpoint, visit, _ = _inputs(case)
    groups = {
        "fold": terms["endpoint"].studies % 4, "endpoint": endpoint, "visit": visit,
    }[INFLUENCE_TARGETS[case_id]]
    return meta_influence(_fit_case(case, EXPECTED["results"][case_id], sparse=sparse).fit, cluster=groups)


def _check_influence(case, reference, sparse=False):
    result = _influence_case(case, sparse=sparse)
    assert not result.failed_cases
    assert result.labels == tuple(reference["labels"])
    comparison = {
        "cook": result.cooks_distance, "dfbetas": result.dfbetas,
        "studentized": result.studentized_residuals, "residuals": result.deleted_residuals,
        "residual_se": result.residual_standard_errors, "cluster_chi_squared": result.cluster_chi_squared,
    }
    for key, value in comparison.items():
        np.testing.assert_allclose(value, reference[key], rtol=2e-5, atol=8e-6, err_msg=key)
    for key, value in {
        "coefficients": result.deleted_coefficients,
        "first": result.deleted_parameters["endpoint"], "second": result.deleted_parameters["visit"],
    }.items():
        np.testing.assert_allclose(value, [row[key] for row in reference["deleted"]], rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("case", [case for case in CASES if case["id"] in INFLUENCE_TARGETS],
                         ids=lambda case: case["id"])
def test_joint_outcome_deletions_match_r_snapshots(case):
    _check_influence(case, INFLUENCE_EXPECTED["results"][case["id"]])
    _check_influence(case, INFLUENCE_EXPECTED["results"][case["id"]], sparse=True)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_joint_outcome_deletions_match_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json"),
         str(FIXTURES / "influence-targets.json"), "--influence"],
        capture_output=True, text=True, check=True, timeout=120,
    )
    results = json.loads(result.stdout)["results"]
    for case in CASES:
        if case["id"] in results:
            _check_influence(case, results[case["id"]])


def test_deleting_middle_level_preserves_discrete_lag_and_original_sign():
    count, rho, tau2, sampling = 36, -.68, .65, .06
    levels = np.arange(3)
    covariance = tau2 * rho ** np.abs(levels[:, None] - levels) + np.eye(3) * sampling
    effects = .2 + np.random.default_rng(515).multivariate_normal(np.zeros(3), covariance, size=count).ravel()
    study, outcome = np.repeat(np.arange(count), 3), np.tile(levels, count)
    fit = meta_multivariate(effects, np.full(len(effects), sampling), study, outcome, structure="AR")
    result = meta_influence(fit.fit, cluster=outcome)
    assert not result.failed_cases
    middle_removed = result.deleted_parameters["outcomes"][1]
    assert middle_removed[0, 1] < 0
    assert middle_removed[0, 2] == pytest.approx(middle_removed[0, 1]**2 / middle_removed[0, 0])


def test_overlapping_random_terms_must_be_identifiable():
    term = MetaOutcomeTerm(np.repeat(np.arange(4), 2), np.tile([1, 2], 4), "CS")
    with pytest.raises(ValueError, match="not identifiable"):
        meta_multivariate_terms(np.arange(8), np.ones(8), {"term_a": term, "term_b": term})
    with pytest.raises(ValueError, match="unique"):
        meta_multivariate_terms(
            np.arange(8), np.ones(8), {"study": term}, random_intercepts={"study": term.studies},
        )


def test_un_uses_columnwise_pair_order_and_accepts_fixed_singular_covariance():
    outcome = np.tile(np.arange(4), 3)
    groups = np.repeat(np.arange(3), 4)
    pairs = (.12, .25, -.1, .33, -.24, .09)
    expected = [[1, .12, .25, -.1], [.12, 1, .33, -.24], [.25, .33, 1, .09], [-.1, -.24, .09, 1]]
    fit = meta_multivariate(np.sin(np.arange(12)), np.ones(12), groups, outcome,
                           variances=[1, 1, 1, 1], correlations=pairs)
    np.testing.assert_allclose(fit.random_covariance, expected, atol=2e-15, rtol=0)
    assert fit.fit._estimated_variances == 0

    result = meta_multivariate(np.sin(np.arange(12)), np.ones(12), groups, outcome,
                              variances=[1, 1, 1, 0], correlations=[-1, .3, None, None, None, None])
    np.testing.assert_allclose(result.random_covariance[:3, :3], [[1, -1, .3], [-1, 1, -.3], [.3, -.3, 1]])
    assert np.isnan(result.random_correlation[3]).all()
    assert result.fit._estimated_variances == 0


def test_partial_un_correlations_require_joint_feasibility():
    groups = np.repeat(np.arange(8), 3)
    outcome = np.tile(np.arange(3), 8)
    effects = np.sin(np.arange(24))
    with pytest.raises(ValueError, match="positive semidefinite completion"):
        meta_multivariate(effects, np.ones(24), groups, outcome, correlations=[.95, .95, -.9])
    fit = meta_multivariate(effects, np.ones(24), groups, outcome,
                           variances=[1, 1, 1], correlations=[.95, .95, None])
    corr = fit.random_correlation
    np.testing.assert_allclose(corr[0, 1:], [.95, .95])
    assert np.linalg.eigvalsh(corr)[0] >= -5e-11
    assert corr[1, 2] >= 2 * .95**2 - 1 - 5e-11


def test_un_completes_singular_blocks_and_angular_cycles():
    groups = np.repeat(np.arange(10), 4)
    outcomes = np.tile(np.arange(4), 10)
    effects = np.sin(np.arange(40))
    args = (effects, np.ones(40), groups, outcomes)
    block = meta_multivariate(*args, variances=[1]*4,
                              correlations=[-.5, -.5, .8, -.5, None, None])
    np.testing.assert_allclose(block.random_correlation[:3, 3].sum(), 0, atol=2e-12)
    assert block.random_correlation[0, 3] == pytest.approx(.8)
    assert np.linalg.eigvalsh(block.random_correlation)[0] >= -5e-11

    angle = .1
    edge = np.cos(angle)
    cycle = meta_multivariate(*args, variances=[1]*4,
                              correlations=[edge, None, np.cos(3*angle), edge, None, edge])
    expected = np.cos(np.arange(4)[:, None] * angle - np.arange(4) * angle)
    np.testing.assert_allclose(cycle.random_correlation, expected, rtol=0, atol=2e-12)
    assert cycle.fit._estimated_variances == 0
