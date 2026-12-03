import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multivariate import meta_multivariate


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_outcome_variance_groups"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, reference):
    study = np.repeat(np.arange(1, 31), 3)
    outcome = np.tile(np.arange(1, 4), 30)
    index = np.arange(1, len(study) + 1)
    centre = (study + outcome) % 17
    design = np.column_stack((np.sin(index * .41), (study % 7) / 6))
    sampling = .08 + ((index * 9) % 13) / 170
    tied = case in ("tied_correlations", "anchored_correlations")
    profiles = {
        "unstructured": [("variance", 0), ("variance", 1)],
        "tied_correlations": [("correlation", 0), ("correlation", 1)],
    }
    fit = meta_multivariate(
        reference["effects"], sampling, study, outcome, outcome_levels=[1, 2, 3], moderators=design,
        random_intercepts={"centre": centre}, structure="DIAG" if case == "diagonal" else "UN",
        variances=[None, .57, None] if case == "anchored" else None, outcome_variance_labels=["tied", "tied", None],
        outcome_correlation_labels=["same", "same", None] if tied else None,
        correlations=[.27, None, None] if case == "anchored_correlations" else None,
        confidence_level=.9, profile=profiles.get(case, False),
    )
    ref = reference["results"][case]
    covariance = fit.random_covariance
    assert covariance[0, 0] == covariance[1, 1]
    np.testing.assert_allclose(covariance, ref["G"], atol=4e-6, rtol=0)
    np.testing.assert_allclose(fit.fit.coefficients, ref["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.fit.inference.covariance, ref["covariance"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(list(fit.fit.variance_components.values()), ref["variance"], atol=2e-6, rtol=0)
    assert fit.fit.log_likelihood == pytest.approx(ref["likelihood"], abs=2e-8, rel=0)
    if case in profiles:
        first, second = profiles[case]
        interval = fit.parameter_intervals[first]
        other = fit.parameter_intervals[second]
        np.testing.assert_allclose([interval.lower, interval.upper], ref["interval"], atol=2e-7, rtol=0)
        np.testing.assert_allclose([interval.estimate, interval.lower, interval.upper],
                                   [other.estimate, other.lower, other.upper], atol=2e-12, rtol=0)
    if case == "tied_correlations":
        diag = meta_influence(fit.fit, cluster=study % 4)
        assert not diag.failed_cases
        np.testing.assert_allclose(diag.deleted_parameters["outcomes"], [x["G"] for x in ref["deletions"]], atol=6e-6)
        np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=2e-6)
    elif case == "diagonal":
        diag = meta_influence(fit.fit, cluster=outcome)
        assert not diag.failed_cases
        deleted = np.diagonal(diag.deleted_parameters["outcomes"], axis1=1, axis2=2)
        np.testing.assert_allclose(deleted, [x["variances"] for x in ref["deletions"]], atol=3e-6)
        np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=2e-6)
    if case == "anchored":
        assert covariance[0, 0] == pytest.approx(.57, abs=1e-15, rel=0)
    if tied:
        np.testing.assert_allclose(fit.random_correlation[0, 1:3], [fit.random_correlation[0, 1]] * 2, atol=1e-14)
    if case == "anchored_correlations":
        np.testing.assert_allclose(fit.random_correlation[0, 1:3], [.27, .27], atol=1e-14)
    parameter_count = fit.fit._estimated_variances + len(fit.fit.coefficients)
    assert parameter_count == (ref["parameters"] + int(case.startswith("anchored")))


@pytest.mark.parametrize("case", tuple(EXPECTED["results"]))
def test_outcome_variance_groups_match_r_snapshot(case):
    _check(case, EXPECTED)


def test_singular_un_correlations_are_infeasible_with_equal_positive_edges():
    with pytest.raises(ValueError, match="positive semidefinite"):
        meta_multivariate(
            [.2, .8, -.2, -.4, .7, .31], [.2] * 6, [0, 0, 0, 1, 1, 1], [1, 2, 3, 1, 2, 3],
            variances=[.5, .5, .5], correlations=[-1, .4, None], outcome_correlation_labels=[None, "same", "same"],
        )


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_outcome_variance_groups_match_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    reference = json.loads(output)
    for case in reference["results"]:
        _check(case, reference)
