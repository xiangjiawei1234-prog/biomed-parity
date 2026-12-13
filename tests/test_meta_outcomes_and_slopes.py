import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate_terms
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_outcomes_and_slopes"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _inputs():
    study = np.repeat(np.arange(1, 25), 6)
    position = np.tile(np.arange(6), 24)
    index = np.arange(1, len(study) + 1)
    endpoint = np.array([2, 1, 3, 1, 3, 2])[position]
    centre = (2 * study + position) % 19
    dose = np.sin(index * .7)
    x = np.column_stack(((study % 5) / 4, dose))
    v = .08 + ((index * 9) % 17) / 350
    sampling = .13 * np.outer(np.sqrt(v), np.sqrt(v)) * (study[:, None] == study)
    np.fill_diagonal(sampling, v)
    return study, endpoint, centre, dose, x, sampling


def _check(case, expected, sparse=False):
    study, endpoint, centre, dose, x, sampling = _inputs()
    known = [[.58, .21], [.21, .37]] if case.get("known") else None
    outcome = MetaOutcomeTerm(study, endpoint, case["outcomes"], (1, 2, 3),
                              variances=[None, .72, None] if case.get("partial") else None)
    slope = MetaRandomSlopeTerm(
        centre, dose, case["slopes"], covariance=known, correlations=-.2 if case.get("partial") else None,
    )
    fit = meta_multivariate_terms(
        expected["effects"], sampling, {"endpoint": outcome}, sparse=sparse, random_slopes={"centre": slope},
        moderators=x, method=case["method"], test="t", dfs="contain", confidence_level=.9,
        profile={"centre": [("variance", 1)]} if case.get("profile") else False,
    )
    assert fit.structures == {"endpoint": case["outcomes"], "centre": case["slopes"]}
    assert fit.outcome_levels == {"endpoint": (1, 2, 3)}
    left, right = (fit.random_covariances[name] for name in fit.structures)
    checks = {
        "first": left, "second": right, "coefficients": fit.fit.coefficients,
        "covariance": fit.fit.inference.covariance, "likelihood": fit.fit.log_likelihood,
        "df": fit.fit.inference.degrees_of_freedom,
    }
    for key, value in checks.items():
        tolerance = 6e-6 if key in ("first", "second") else 6e-7
        np.testing.assert_allclose(value, expected[key], rtol=8e-6, atol=tolerance, err_msg=key)
    assert fit.fit.log_likelihood == pytest.approx(expected["likelihood"], rel=0, abs=5e-8)
    rows = endpoint - 1
    z = np.column_stack((np.ones(len(dose)), dose))
    reconstructed = (
        sampling + left[rows[:, None], rows] * (study[:, None] == study)
        + np.einsum("ij,jk,lk->il", z, right, z) * (centre[:, None] == centre)
    )
    marginal = fit.fit.marginal_covariance.toarray() if sparse else fit.fit.marginal_covariance
    np.testing.assert_allclose(marginal, reconstructed, atol=5e-14, rtol=5e-14)
    if case.get("profile"):
        interval = fit.parameter_intervals["centre"]["variance", 1]
        np.testing.assert_allclose([interval.estimate, interval.lower, interval.upper],
                                   expected["interval"], atol=3e-6, rtol=0)
    if case.get("influence"):
        diag = meta_influence(fit.fit, cluster=study % 4)
        ref = expected["influence"]
        assert diag.labels == tuple(ref["labels"])
        assert not diag.failed_cases
        for name, values in {
            "first": diag.deleted_parameters["endpoint"], "second": diag.deleted_parameters["centre"],
            "coefficients": diag.deleted_coefficients,
        }.items():
            np.testing.assert_allclose(values, [entry[name] for entry in ref["deleted"]], atol=8e-6, rtol=2e-5)
        for name, values in {
            "cook": diag.cooks_distance, "dfbetas": diag.dfbetas, "studentized": diag.studentized_residuals,
        }.items():
            np.testing.assert_allclose(values, ref[name], atol=8e-6, rtol=2e-5)
    elif case.get("known") or case.get("partial"):
        diag = meta_influence(fit.fit, cluster=study % 4)
        assert not diag.failed_cases
        matrices = diag.deleted_parameters["centre"]
        if case.get("known"):
            np.testing.assert_allclose(matrices, np.broadcast_to(known, matrices.shape), atol=1e-14)
        else:
            remaining_corr = matrices[:, 0, 1] / np.sqrt(matrices[:, 0, 0] * matrices[:, 1, 1])
            np.testing.assert_allclose(remaining_corr, -.2, atol=1e-12)
            np.testing.assert_allclose(diag.deleted_parameters["endpoint"][:, 1, 1], .72, atol=1e-12)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("sparse", [True, False])
def test_outcomes_and_slopes_match_r_snapshots(case, sparse):
    _check(case, EXPECTED[case["id"]], sparse=sparse)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_outcomes_and_slopes_match_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, timeout=150,
    )
    results = json.loads(result.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])
