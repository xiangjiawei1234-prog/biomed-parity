import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multilevel import meta_multilevel
from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate_terms


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_variance_groups"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _inputs():
    study = np.repeat(np.arange(1, 31), 3)
    position = np.tile(np.arange(1, 4), 30)
    index = np.arange(1, len(study) + 1)
    centre = (study + position) % 17
    batch = (3 * study + 2 * position) % 13
    design = np.column_stack((np.sin(index * .41), (study % 7) / 6))
    sampling = .08 + ((index * 9) % 13) / 170
    return {"study": study, "centre": centre, "batch": batch}, design, sampling


def _check(case, reference):
    groups, design, sampling = _inputs()
    fixed = {"free": None, "anchored": {"centre": .36}, "averaged": {"study": .27, "centre": .45}}
    fit = meta_multilevel(
        reference["effects"], sampling, moderators=design, random_intercepts=groups,
        variance_groups={"study": "paired", "centre": "paired"}, fixed_variances=fixed[case],
        method="ML" if case == "anchored" else "REML", test="t", dfs="contain", confidence_level=.9,
        profile=True,
    )
    ref = reference["results"][case]
    fitted_variances = fit.variance_components
    assert fitted_variances["study"] == fitted_variances["centre"]
    np.testing.assert_allclose(list(fitted_variances.values()), ref["variance"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.coefficients, ref["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.inference.covariance, ref["covariance"], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(fit.inference.degrees_of_freedom, ref["df"])
    assert fit.log_likelihood == pytest.approx(ref["likelihood"], rel=0, abs=2e-8)
    if case == "free":
        assert fit._estimated_variances + len(fit.coefficients) == ref["parameters"]
        np.testing.assert_allclose(fit.variance_intervals["study"], ref["interval"], atol=3e-8, rtol=0)
        assert fit.variance_intervals["study"] == fit.variance_intervals["centre"]
        diag = meta_influence(fit, cluster=groups["study"] % 4)
        assert not diag.failed_cases
        np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=2e-6)
        np.testing.assert_allclose(diag.deleted_variances, [x["variance"] for x in ref["deletions"]], atol=2e-6)
        np.testing.assert_array_equal(diag.deleted_variances[:, 0], diag.deleted_variances[:, 1])
    else:
        assert fit._estimated_variances == 1
        assert set(fit.variance_intervals) == {"batch"}
        assert fitted_variances["study"] == pytest.approx(.36, rel=0, abs=1e-15)


@pytest.mark.parametrize("case", ["free", "anchored", "averaged"])
def test_variance_groups_match_r_snapshot(case):
    _check(case, EXPECTED)


def _check_joint(reference):
    groups, design, sampling = _inputs()
    outcome = np.tile(np.arange(1, 4), 30)
    result = meta_multivariate_terms(
        reference["joint_effects"], sampling, {"outcomes": MetaOutcomeTerm(groups["study"], outcome, "HCS")},
        moderators=design, random_intercepts=groups, variance_groups={"study": "paired", "centre": "paired"},
        test="t", dfs="contain", confidence_level=.9, profile={"study": [("variance", 0)], "centre": [("variance", 0)]},
    )
    fit = result.fit
    ref = reference["joint"]
    assert fit._estimated_variances + len(fit.coefficients) == ref["parameters"]
    np.testing.assert_allclose(result.random_covariances["outcomes"], ref["outcome_covariance"], atol=6e-6, rtol=0)
    np.testing.assert_allclose(list(fit.variance_components.values()), ref["variance"], atol=6e-6, rtol=0)
    np.testing.assert_allclose(fit.coefficients, ref["coefficients"], atol=6e-6, rtol=0)
    np.testing.assert_allclose(fit.inference.covariance, ref["covariance"], atol=6e-6, rtol=0)
    assert fit.log_likelihood == pytest.approx(ref["likelihood"], rel=0, abs=2e-8)
    np.testing.assert_allclose(fit.variance_intervals["study"], ref["interval"], atol=4e-7, rtol=0)
    assert fit.variance_intervals["study"] == fit.variance_intervals["centre"]
    diag = meta_influence(fit, cluster=groups["study"] % 4)
    assert not diag.failed_cases
    np.testing.assert_allclose(diag.deleted_coefficients, [x["coefficients"] for x in ref["deletions"]], atol=6e-6)
    np.testing.assert_allclose(diag.deleted_variances, [x["variance"] for x in ref["deletions"]], atol=6e-6)
    np.testing.assert_array_equal(diag.deleted_variances[:, 0], diag.deleted_variances[:, 1])


def test_variance_groups_share_parameters_with_outcome_terms():
    _check_joint(EXPECTED)


def test_variance_groups_allow_identical_covariance_components():
    effects = [-.8, .4, .9, -1.2, .4, 1.7]
    sampling = [.15] * len(effects)
    groups = [1, 1, 2, 2, 3, 3]
    labels = np.array(groups)
    kernel = (labels[:, None] == labels).astype(float)
    grouped = meta_multilevel(
        effects, sampling, random_intercepts={"study": groups}, covariance_components={"known": kernel},
        variance_groups={"study": "combined", "known": "combined"},
    )
    direct = meta_multilevel(effects, sampling, covariance_components={"known": 2 * kernel})
    np.testing.assert_allclose(grouped.marginal_covariance, direct.marginal_covariance, atol=1e-12)
    assert grouped.variance_components["study"] == grouped.variance_components["known"]
    with pytest.raises(ValueError, match="specified variance component"):
        meta_multilevel(effects, sampling, random_intercepts={"study": groups}, variance_groups={"missing": "combined"})


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_variance_groups_match_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    reference = json.loads(output)
    for case in reference["results"]:
        _check(case, reference)
    _check_joint(reference)
