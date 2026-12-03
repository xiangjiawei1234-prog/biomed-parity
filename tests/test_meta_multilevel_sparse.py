import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.sparse import csc_matrix, diags, issparse

from biomed_parity.meta_influence import meta_hatvalues, meta_influence
from biomed_parity.meta_multilevel import meta_cluster_robust, meta_multilevel


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_multilevel_sparse"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _inputs(cross):
    study = np.repeat(np.arange(1, 25), 4)
    position = np.tile(np.arange(4), 24)
    n = len(study)
    index = np.arange(1, n + 1)
    subplot = 2 * study + position // 2
    design = np.column_stack((np.sin(index * .63), (study % 7) / 6))
    sampling = diags(.1 + ((index * 11) % 17) / 110, format="csc")
    if cross:
        sampling += diags([.018, .018], [-1, 1], shape=(n, n), format="csc")
    else:
        sampling += csc_matrix(.021 * (subplot[:, None] == subplot))
    order = np.argsort(index * 17 % n)
    return study[order], subplot[order], design[order], sampling[np.ix_(order, order)]


def _check(case, ref):
    cross = case == "banded"
    study, subplot, design, sampling = _inputs(cross)
    settings = dict(moderators=design, random_intercepts={"study": study, "subplot": subplot},
                    method="ML" if cross else "REML", test="t", dfs="contain", confidence_level=.9, profile=True)
    fit = meta_multilevel(ref["effects"], sampling, **settings)
    dense = meta_multilevel(ref["effects"], sampling.toarray(), **settings)
    assert issparse(fit.marginal_covariance)
    assert fit.log_likelihood == pytest.approx(ref["likelihood"], abs=1e-8, rel=0)
    assert fit.heterogeneity.statistic == pytest.approx(ref["qe"], abs=1e-8, rel=0)
    np.testing.assert_allclose(list(fit.variance_components.values()), ref["variance"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.coefficients, ref["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(fit.inference.covariance, ref["covariance"], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(fit.inference.degrees_of_freedom, ref["df"])
    np.testing.assert_allclose(fit.variance_intervals["study"], ref["interval"][1:], atol=2e-7, rtol=0)
    np.testing.assert_allclose(fit.marginal_covariance.toarray(), dense.marginal_covariance, atol=3e-8, rtol=0)
    np.testing.assert_allclose(meta_hatvalues(fit), meta_hatvalues(dense), atol=3e-8, rtol=0)
    np.testing.assert_allclose(meta_hatvalues(fit, matrix=True), meta_hatvalues(dense, matrix=True), atol=3e-8, rtol=0)
    for correction in (["CR0", "CR1"] if cross else ["CR0", "CR1", "CR2"]):
        left = meta_cluster_robust(fit, study, correction=correction)
        right = meta_cluster_robust(dense, study, correction=correction)
        np.testing.assert_allclose(left.inference.covariance, right.inference.covariance, atol=3e-8, rtol=0)
    if cross:
        with pytest.raises(ValueError, match="block-diagonal"):
            meta_cluster_robust(fit, study, correction="CR2")
    for reestimate in (False, True):
        left = meta_influence(fit, cluster=study % 4, reestimate=reestimate)
        right = meta_influence(dense, cluster=study % 4, reestimate=reestimate)
        assert not left.failed_cases
        np.testing.assert_allclose(left.deleted_variances, right.deleted_variances, atol=1e-7, rtol=0)
        np.testing.assert_allclose(left.cooks_distance, right.cooks_distance, atol=1e-7, rtol=0)
        np.testing.assert_allclose(left.dfbetas, right.dfbetas, atol=1e-7, rtol=0)
        np.testing.assert_allclose(left.studentized_residuals, right.studentized_residuals, atol=1e-7, rtol=0)


@pytest.mark.parametrize("case", ["block", "banded"])
def test_sparse_multilevel_matches_r_snapshot(case):
    _check(case, EXPECTED[case])


def test_sparse_multilevel_recovers_balanced_variance_at_12000_rows():
    count = 3000
    study = np.repeat(np.arange(count), 4)
    means = .85 * np.sin(.173 * np.arange(count))
    effects = .7 + means[study] + np.tile([-.25, .12, .11, .02], count)
    fit = meta_multilevel(effects, np.full(len(study), .2), random_intercepts={"study": study}, sparse=True)
    assert fit.marginal_covariance.nnz == len(study) * 4
    assert fit.variance_components["study"] == pytest.approx(means.var(ddof=1) - .05, rel=0, abs=1e-8)
    assert fit.coefficients[0] == pytest.approx(.7 + means.mean(), abs=1e-10)


def test_sparse_terms_keep_known_kernels_and_shared_parameters():
    effects = [-.8, .4, .9, -1.2, .4, 1.7]
    sampling = np.full(6, .15)
    groups = np.array([1, 1, 2, 2, 3, 3])
    kernel = (groups[:, None] == groups).astype(float)
    combined = {"study": "paired", "known": "paired"}
    fit = meta_multilevel(effects, sampling, random_intercepts={"study": groups},
                          covariance_components={"known": csc_matrix(kernel)}, variance_groups=combined)
    direct = meta_multilevel(effects, sampling, covariance_components={"known": 2 * kernel})
    np.testing.assert_allclose(fit.marginal_covariance.toarray(), direct.marginal_covariance, atol=1e-9)
    assert fit.variance_components["study"] == fit.variance_components["known"]
    with pytest.raises(ValueError, match="not identifiable"):
        meta_multilevel(effects, sampling, random_intercepts={"intercept": np.zeros(6)}, sparse=True)
    with pytest.raises(ValueError, match="positive semidefinite"):
        meta_multilevel(effects, diags([.1, .1, -.1, .1, .1, .1]))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_sparse_multilevel_matches_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True)
    for case, reference in json.loads(output)["results"].items():
        _check(case, reference)
