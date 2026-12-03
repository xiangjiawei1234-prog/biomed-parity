import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multivariate import meta_multivariate_terms
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm, meta_random_slopes


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_slope_parameter_groups"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _inputs():
    study = np.repeat(np.arange(1, 31), 6)
    position = np.tile(np.arange(6), 30)
    index = np.arange(1, len(study) + 1)
    predictors = np.column_stack((2.3 * np.sin(index * .61), .54 * np.cos(index * .81 + position * .36)))
    design = np.column_stack((predictors, np.sin(study * .23)))
    sampling = .014 * (study[:, None] == study) + np.diag(.12 + ((index * 9) % 17) / 140)
    return study, predictors, design, sampling


def _check(case, reference):
    study, predictors, design, sampling = _inputs()
    diagonal = case == "diagonal"
    anchored = case == "anchored"
    term = MetaRandomSlopeTerm(
        study, predictors, "GDIAG" if diagonal else "GEN",
        variances=[None, None, .29] if anchored else None,
        correlations=[.17, None, None] if anchored else None,
        variance_groups=[None, "both", "both"], correlation_groups=None if diagonal else ["both", "both", None],
    )
    profile = {"study": [("variance", 1), ("variance", 2)]} if case == "unstructured" else False
    result = meta_random_slopes(
        reference["effects"], sampling, {"study": term}, moderators=design, confidence_level=.9, profile=profile,
    )
    fit = result.fit
    ref = reference["results"][case]
    covariance = result.random_covariances["study"]
    np.testing.assert_allclose(covariance, ref["G"], atol=6e-6, rtol=0)
    np.testing.assert_allclose(covariance[1, 1], covariance[2, 2], atol=1e-14, rtol=0)
    np.testing.assert_allclose(fit.coefficients, ref["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.inference.covariance, ref["covariance"], atol=2e-6, rtol=0)
    assert fit.log_likelihood == pytest.approx(ref["likelihood"], abs=4e-8, rel=0)
    if profile:
        intervals = result.parameter_intervals["study"]
        for index in (1, 2):
            interval = intervals["variance", index]
            assert interval.estimate == pytest.approx(covariance[index, index], abs=1e-14)
            np.testing.assert_allclose([interval.lower, interval.upper], ref["interval"], atol=5e-7, rtol=0)
        diag = meta_influence(fit, cluster=study % 4)
        assert not diag.failed_cases
        np.testing.assert_allclose(diag.deleted_parameters["study"], [x["G"] for x in ref["deletions"]], atol=1e-5, rtol=0)
        np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=3e-6)
        mixed = meta_multivariate_terms(
            reference["effects"], sampling, {}, random_slopes={"study": term}, moderators=design, confidence_level=.9,
            profile={"study": [("variance", 2)]},
        )
        np.testing.assert_allclose(mixed.random_covariances["study"], covariance, atol=1e-12)
        mixed_interval = mixed.parameter_intervals["study"]["variance", 2]
        np.testing.assert_allclose([mixed_interval.lower, mixed_interval.upper], ref["interval"], atol=5e-7, rtol=0)
    elif anchored:
        np.testing.assert_allclose(covariance.diagonal()[1:], [.29, .29], atol=1e-15, rtol=0)
        np.testing.assert_allclose(result.random_correlations["study"][0, 1:], [.17, .17], atol=1e-14, rtol=0)
    assert fit._estimated_variances + len(fit.coefficients) == (6 if anchored else ref["parameters"])


@pytest.mark.parametrize("case", ["diagonal", "unstructured", "anchored"])
def test_random_slope_groups_match_r_snapshot(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_random_slope_groups_match_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    reference = json.loads(output)
    for case in reference["results"]:
        _check(case, reference)
