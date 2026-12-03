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
    fit = meta_multivariate(
        reference["effects"], sampling, study, outcome, outcome_levels=[1, 2, 3], moderators=design,
        random_intercepts={"centre": centre}, structure="DIAG" if case == "diagonal" else "UN",
        variances=[None, .57, None] if case == "anchored" else None, outcome_variance_labels=["tied", "tied", None],
        confidence_level=.9, profile=[("variance", 0), ("variance", 1)] if case == "unstructured" else False,
    )
    ref = reference["results"][case]
    covariance = fit.random_covariance
    assert covariance[0, 0] == covariance[1, 1]
    np.testing.assert_allclose(covariance, ref["G"], atol=4e-6, rtol=0)
    np.testing.assert_allclose(fit.fit.coefficients, ref["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.fit.inference.covariance, ref["covariance"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(list(fit.fit.variance_components.values()), ref["variance"], atol=2e-6, rtol=0)
    assert fit.fit.log_likelihood == pytest.approx(ref["likelihood"], abs=2e-8, rel=0)
    if case == "unstructured":
        interval = fit.parameter_intervals["variance", 0]
        np.testing.assert_allclose([interval.lower, interval.upper], ref["interval"], atol=2e-7, rtol=0)
        assert interval == fit.parameter_intervals["variance", 1]
    elif case == "diagonal":
        diag = meta_influence(fit.fit, cluster=outcome)
        assert not diag.failed_cases
        deleted = np.diagonal(diag.deleted_parameters["outcomes"], axis1=1, axis2=2)
        np.testing.assert_allclose(deleted, [x["variances"] for x in ref["deletions"]], atol=3e-6)
        np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=2e-6)
    else:
        assert covariance[0, 0] == pytest.approx(.57, abs=1e-15, rel=0)
    parameter_count = fit.fit._estimated_variances + len(fit.fit.coefficients)
    assert parameter_count == (8 if case == "anchored" else ref["parameters"])


@pytest.mark.parametrize("case", ["diagonal", "unstructured", "anchored"])
def test_outcome_variance_groups_match_r_snapshot(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_outcome_variance_groups_match_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    reference = json.loads(output)
    for case in reference["results"]:
        _check(case, reference)
