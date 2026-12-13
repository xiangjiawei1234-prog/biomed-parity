import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multilevel import meta_multilevel
from biomed_parity.meta_prediction import predict_multilevel_meta
from biomed_parity.meta_spatial import meta_spatial


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_spatial"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def _inputs(case):
    block = np.repeat(np.arange(1, 13), 7)
    index = np.arange(1, len(block) + 1)
    x = np.tile([0, 0.42, 0.95, 1.4, 1.85, 2.4, 3.3], 12)
    z = np.tile([0, 0.2, 0.35, -0.15, 0.55, 0.1, -0.35], 12)
    if case.get("colocation"):
        x[index % 7 == 2] = 0
        z[index % 7 == 2] = 0
    coordinates = x if case["dimensions"] == 1 else np.column_stack((x, z))
    variance = 0.05 + (13 * index % 23) / 500
    within = block[:, None] == block
    sampling = 0.17 * np.outer(np.sqrt(variance), np.sqrt(variance)) * within
    np.fill_diagonal(sampling, variance)
    return sampling, coordinates, block, (11 * index % 17) / 13


def _check(case, reference, sparse=False):
    sampling, coordinates, block, moderator = _inputs(case)
    site = (block - 1) % 4
    result = meta_spatial(
        reference["effects"], sampling, coordinates, sparse=sparse,
        groups=block, moderators=moderator, random_intercepts={"site": site} if case.get("extra") else None,
        structure=case["structure"], method=case["method"], tau2=case.get("tau2"), rho=case.get("rho"),
        test="t", dfs=case.get("dfs", "residual"), confidence_level=0.9,
    )
    fit = result.fit
    marginal = fit.marginal_covariance.toarray() if sparse else fit.marginal_covariance
    random = result.random_covariance.toarray() if sparse else result.random_covariance
    assert result.structure == case["structure"]
    locations = (np.array([0, 0, 0, 0, 0, 11]), np.array([0, 1, 4, 6, 7, 13]))
    checks = {
        "tau2": result.tau2,
        "rho": result.rho,
        "coefficients": fit.coefficients,
        "covariance": fit.inference.covariance,
        "confint": fit.inference.confidence_intervals,
        "dfs": fit.inference.degrees_of_freedom,
        "likelihood": fit.log_likelihood,
        "qe": fit.heterogeneity.statistic,
        "qm": fit.omnibus.statistic,
        "random_entries": random[locations],
        "marginal_entries": marginal[locations],
    }
    if case.get("extra"):
        checks["extra"] = fit.variance_components["site"]
        sampling += checks["extra"] * (site[:, None] == site)
    for name, actual in checks.items():
        np.testing.assert_allclose(actual, reference[name], rtol=5e-6, atol=5e-7, err_msg=name)
    np.testing.assert_allclose(marginal, sampling + random)
    np.testing.assert_allclose(result.random_correlation.diagonal(), 1)
    assert not np.any(random[block[:, None] != block])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("sparse", [False, True])
def test_spatial_models_match_r_snapshot(case, sparse):
    _check(case, EXPECTED["results"][case["id"]], sparse)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_spatial_models_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    references = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, references[case["id"]])


def test_range_limits_preserve_grouping_and_colocation():
    effects = [-0.8, -0.7, 0.2, 0.25, 1.05, 1.15, 0.7, 0.85, -0.6, -0.55]
    groups = np.repeat(np.arange(5), 2)
    sampling = np.repeat(0.07, len(effects))
    coordinates = np.tile([0, 1], len(effects) // 2)
    coordinates[1] = 0
    infinite = meta_spatial(effects, sampling, coordinates, groups=groups, rho=np.inf)
    ref = meta_multilevel(effects, sampling, random_intercepts={"group": groups})
    np.testing.assert_allclose(infinite.tau2, ref.variance_components["group"])
    np.testing.assert_allclose(infinite.fit.marginal_covariance, ref.marginal_covariance)
    zero = meta_spatial(effects, sampling, coordinates, groups=groups, rho=0, tau2=0.5)
    assert zero.rho == 0
    assert zero.random_covariance[0, 1] == 0.5
    assert zero.random_covariance[2, 3] == 0
    assert zero.random_covariance[0, 2] == 0


def test_zero_spatial_variance_has_undefined_estimated_range():
    fit = meta_spatial([0.15, 0.15, 0.15, 0.15], [0.1] * 4, [0, 1, 2, 3])
    assert fit.tau2 == 0
    assert np.isnan(fit.rho)
    assert not fit.random_covariance.any()
    assert np.isnan(fit.random_correlation).all()


def test_range_requires_information_in_covariance_profile():
    with pytest.raises(ValueError, match="positive within-group distances"):
        meta_spatial([0.1, 0.3, 0.5, 0.7], [0.1] * 4, [0, 0, 1, 1], groups=[1, 1, 2, 2])
    with pytest.raises(ValueError, match="not identifiable in the profiled likelihood"):
        meta_spatial([-0.5, 0.7], [0.1, 0.2], [0, 1])


def test_two_dimensional_linear_kernel_rejects_indefinite_covariance():
    coordinates = np.indices((8, 8)).reshape(2, -1).T
    with pytest.raises(ValueError, match="positive semidefinite"):
        meta_spatial(np.arange(len(coordinates)), np.ones(len(coordinates)), coordinates,
                     structure="SPLIN", tau2=0.5, rho=2)


def test_spatial_fit_retains_inference_and_conditional_deletion():
    case = CASES[0]
    reference = EXPECTED["results"][case["id"]]
    sampling, coordinates, block, moderator = _inputs(case)
    result = meta_spatial(reference["effects"], sampling, coordinates, groups=block, moderators=moderator)
    prediction = predict_multilevel_meta(result.fit, [[1, 0.2]])
    np.testing.assert_allclose(
        prediction.prediction_standard_errors**2, prediction.standard_errors**2 + result.tau2,
    )
    diagnostics = meta_influence(result.fit, cluster=block, reestimate=False)
    assert diagnostics.labels == tuple(range(1, 13))
    assert not diagnostics.failed_cases
    assert not diagnostics.deleted_parameters


def test_sparse_spatial_kernel_ignores_between_group_pairs_at_scale():
    from scipy.sparse import diags, issparse

    count = 3000
    group = np.repeat(np.arange(count), 4)
    coordinates = np.tile([0., 1., 1., 3.], count)
    effects = np.random.default_rng(553).normal(size=len(group))
    fit = meta_spatial(effects, diags(np.full(len(group), .2)), coordinates, groups=group,
                       structure="SPEXP", tau2=.3, rho=2.)
    assert issparse(fit.random_covariance) and issparse(fit.random_correlation)
    assert fit.fit.marginal_covariance.nnz == count * 16
    assert fit.random_correlation[1, 2] == 1.
    assert fit.random_correlation[1, 5] == 0.
    assert fit.random_correlation[0, 3] == pytest.approx(np.exp(-1.5))


def test_sparse_spatial_zero_variance_has_undefined_correlation():
    result = meta_spatial([1, 3, 2, 4], [.1] * 4, [0, 1, 2, 3], tau2=0., sparse=True)
    assert result.random_correlation is None
    assert result.random_covariance.count_nonzero() == 0
    assert np.isnan(result.rho)
