import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate, meta_multivariate_terms


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_multivariate_terms"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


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


def _fit_case(case, reference):
    sampling, moderators, terms, _, _, region = _inputs(case)
    return meta_multivariate_terms(
        reference["effects"], sampling, terms, moderators=moderators, method=case["method"],
        test="t", dfs="contain", confidence_level=.9,
        random_intercepts={"region": region} if case.get("extra") else None,
        fixed_variances={"region": .27} if case.get("extra") else None,
    )


def _check(case, reference):
    result = _fit_case(case, reference)
    sampling, _, terms, endpoint, visit, region = _inputs(case)
    fit = result.fit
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
        "marginal_entries": fit.marginal_covariance[rows, cols],
    }
    for key, actual in checks.items():
        np.testing.assert_allclose(actual, reference[key], rtol=8e-6, atol=7e-7, err_msg=key)
    for name, codes in (("endpoint", endpoint - 1), ("visit", visit - 1)):
        group = np.asarray(terms[name].studies)
        sampling += covariances[name][codes[:, None], codes] * (group[:, None] == group)
    if case.get("extra"):
        assert fit.variance_components == {"region": .27}
        sampling += .27 * (region[:, None] == region)
    np.testing.assert_allclose(fit.marginal_covariance, sampling, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_joint_outcome_covariances_match_r_snapshots(case):
    _check(case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_joint_outcome_covariances_match_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    results = json.loads(result.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])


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
