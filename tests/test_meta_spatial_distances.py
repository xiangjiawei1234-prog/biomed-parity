import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.spatial.distance import cdist

from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_spatial import meta_spatial


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_spatial_distances"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def _weighted_distance(coordinates):
    return cdist(coordinates, coordinates, metric="minkowski", p=3, w=np.array([1, 2, .4])**3)


def _fit_case(case, reference, sparse=False):
    groups = np.repeat(np.arange(1, 11), 6)
    position = np.tile([0, 1, 2, 0, 3, 4], 10)
    index = np.arange(1, len(groups) + 1)
    v = 0.07 + ((index * 7) % 19) / 400
    sampling = 0.12 * np.outer(np.sqrt(v), np.sqrt(v)) * (groups[:, None] == groups)
    np.fill_diagonal(sampling, v)
    coordinates = np.array([[0, .1, .3], [.45, -.2, .4], [1.1, .55, .9],
                            [1.75, .25, .1], [2.9, -.25, .55]])[position]
    mode = case["distance"]
    if mode == "matrix":
        options = {
            "distance_matrix": reference["distance_matrix"],
            "distance_levels": reference["distance_levels"],
            "location_ids": np.array(["delta", "sierra", "beta", "zeta", "echo"])[position],
        }
    else:
        if mode == "gcd":
            coordinates = np.array([[179.4, 47], [-179.95, 47.1], [-179.3, 47.2],
                                    [179.1, 46.6], [-177.7, 47.6]])[position]
        options = {"coordinates": coordinates, "distance": _weighted_distance if mode == "callback" else mode}
    return meta_spatial(
        reference["effects"], sampling, groups=groups,
        moderators=np.column_stack(((groups % 4) / 3, (position + 1) / 5)),
        random_intercepts={"region": (groups + position) % 5} if case.get("extra") else None,
        method=case["method"], structure=case["structure"], tau2=case.get("tau2"), rho=case.get("rho"),
        test="t", dfs="contain", confidence_level=.9, profile=case.get("profile", False), sparse=sparse, **options,
    )


def _check(case, reference, sparse=False):
    result = _fit_case(case, reference, sparse=sparse)
    fit = result.fit
    checks = {
        "tau2": result.tau2,
        "rho": result.rho,
        "coefficients": fit.coefficients,
        "covariance": fit.inference.covariance,
        "confint": fit.inference.confidence_intervals,
        "dfs": fit.inference.degrees_of_freedom,
        "likelihood": fit.log_likelihood,
        "random_covariance": result.random_covariance[:7, :7].toarray() if sparse else result.random_covariance[:7, :7],
    }
    if case.get("extra"):
        checks["sigma2"] = fit.variance_components["region"]
    for key, actual in checks.items():
        np.testing.assert_allclose(actual, reference[key], rtol=4e-6, atol=2e-7, err_msg=key)
    correlation = result.random_correlation[:6, :6]
    if sparse:
        correlation = correlation.toarray()
    if result.structure == "SPEXP":
        scaled_distances = -np.log(correlation)
    elif result.structure == "SPGAU":
        scaled_distances = np.sqrt(-np.log(correlation))
    else:
        scaled_distances = np.sqrt(1 / correlation - 1)
    expected_distances = np.asarray(reference["within_distances"])[:6, :6]
    np.testing.assert_allclose(result.rho * scaled_distances, expected_distances, rtol=5e-12, atol=5e-12)
    interval = reference.get("intervals") or {}
    fitted_intervals = {"tau2": result.tau2_interval, "rho": result.rho_interval}
    if case.get("extra"):
        fitted_intervals["sigma2"] = fit.variance_intervals["region"]
    for parameter, actual in fitted_intervals.items():
        estimate = interval.get(parameter)
        if not estimate:
            assert actual is None
            continue
        lower, upper = estimate["bounds"]
        assert estimate["upper_sign"] == ""
        if estimate["lower_sign"] == "<":
            assert actual[0] == 0
            assert 0 < lower
            lower = 0
        np.testing.assert_allclose(actual, [lower, upper], rtol=2e-6, atol=5e-8)
    if case.get("influence"):
        _check_influence(result.fit, reference["influence"], case.get("extra", False))


def _check_influence(fit, reference, extra):
    groups = np.repeat(np.arange(1, 11), 6)
    result = meta_influence(fit, cluster=groups)
    assert result.labels == tuple(range(1, 11))
    assert not result.failed_cases
    update = np.asarray(reference["deleted"])
    updated = {
        "coefficients": (result.deleted_coefficients, update[:, :3]),
        "tau2": (result.deleted_variances[:, result.variance_names.index("spatial")], update[:, 3]),
        "rho": (result.deleted_parameters["rho"], update[:, 4]),
    }
    if extra:
        updated["sigma2"] = (result.deleted_variances[:, result.variance_names.index("region")], update[:, 5])
    for key, (actual, expected) in updated.items():
        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-7, err_msg=key)
    for key, actual in {
        "cook": result.cooks_distance, "dfbetas": result.dfbetas,
        "studentized": result.studentized_residuals, "standard_errors": result.residual_standard_errors,
        "cluster_chi_squared": result.cluster_chi_squared,
    }.items():
        np.testing.assert_allclose(actual, reference[key], rtol=4e-6, atol=4e-7, err_msg=key)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("sparse", [False, True])
def test_spatial_distance_methods_match_snapshots(case, sparse):
    _check(case, EXPECTED["results"][case["id"]], sparse)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_spatial_distance_methods_match_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    references = json.loads(run.stdout)["results"]
    for case in CASES:
        _check(case, references[case["id"]])


def test_row_aligned_matrix_preserves_repeated_sites_and_block_order():
    sites = [2., 0., 1., 2., 0., 1., 0., 1.]
    groups = ["a", "b", "a", "a", "b", "b", "a", "b"]
    args = np.linspace(-1, 1, len(sites)), [0.4] * len(sites)
    options = dict(tau2=.7, rho=1.5, groups=groups, moderators=sites, test="t", dfs="contain")
    matrix = cdist(np.array(sites)[:, None], np.array(sites)[:, None])
    expected = meta_spatial(*args, sites, **options)
    actual = meta_spatial(*args, distance_matrix=matrix, **options)
    np.testing.assert_allclose(actual.random_covariance, expected.random_covariance)
    np.testing.assert_array_equal(actual.fit.inference.degrees_of_freedom, expected.fit.inference.degrees_of_freedom)


def test_longitude_wrap_and_poles_preserve_colocation():
    locations = [[180, 0], [-180, 0], [-179.9, 0], [121, 90], [-79, 90], [0, -90]]
    fit = meta_spatial(np.arange(6), np.ones(6), locations, distance="gcd", tau2=.4, rho=6000)
    correlation = fit.random_correlation
    assert correlation[0, 1] == correlation[3, 4] == 1
    np.testing.assert_allclose(correlation[0], correlation[1])
    np.testing.assert_allclose(correlation[3], correlation[4])
    equatorial_distance = 6378.137 * np.deg2rad(.1)
    np.testing.assert_allclose(correlation[1, 2], np.exp(-equatorial_distance / 6000), rtol=1e-14)
    assert 0 < correlation[3, 5] < 1


def test_profiled_range_can_reach_psd_boundary_of_gaussian_manhattan_kernel():
    coordinates = np.tile([[0, 0], [1, 0], [0, 1], [1, 1]], (4, 1))
    groups = np.repeat(np.arange(4), 4)
    effects = np.random.default_rng(0).normal(size=len(coordinates))
    fit = meta_spatial(effects, np.repeat(.3, len(effects)), coordinates, groups=groups,
                       structure="SPGAU", distance="manhattan", tau2=.7, profile=True)
    # On a unit square, the checkerboard contrast has this eigenvalue.
    boundary = brentq(lambda rho: 1 - 2 * np.exp(-1 / rho**2) + np.exp(-4 / rho**2), .75, 2)
    assert fit.rho == pytest.approx(boundary, abs=1e-7)
    assert fit.rho_interval == pytest.approx((0, boundary), abs=1e-7)
    assert np.linalg.eigvalsh(fit.random_correlation).min() >= -1e-10


def test_profile_intervals_handle_unbounded_limits_and_unidentified_range():
    homogeneous = meta_spatial([.15] * 4, [.1] * 4, np.arange(4), profile=True)
    assert homogeneous.tau2 == 0
    assert homogeneous.tau2_interval == (0, np.inf)
    assert homogeneous.rho_interval is None

    effects = [-.79, -.81, .25, .24, 1.05, 1.04, .77, .775, -.6, -.58]
    grouped = meta_spatial(effects, [.07] * 10, [0, 1] * 5,
                           groups=np.repeat(np.arange(5), 2), profile=True)
    assert grouped.rho == np.inf
    lower, upper = grouped.rho_interval
    assert 0 < lower < 10
    assert upper == np.inf


def test_deletion_recomputes_callable_distances_and_preserves_inestimable_cases():
    groups = np.repeat(np.arange(4), 4)
    sites = np.tile(np.arange(4), 4)
    cluster = np.tile([5, 1, 1, 1], 4)
    effects = np.random.default_rng(99).normal(size=16)
    row_counts = []

    def distance(x):
        row_counts.append(len(x))
        return np.abs(x - x.T)

    callback = meta_spatial(effects, [.3] * 16, sites, groups=groups, distance=distance, tau2=.7)
    levels = np.array([3, 0, 2, 1])
    named = meta_spatial(effects, [.3] * 16, groups=groups, tau2=.7,
                         distance_matrix=np.abs(levels[:, None] - levels),
                         location_ids=sites, distance_levels=levels)
    first = meta_influence(callback.fit, cluster=cluster)
    second = meta_influence(named.fit, cluster=cluster)
    assert row_counts == [16, 12, 4]
    assert first.labels == second.labels == (5, 1)
    assert first.failed_cases == second.failed_cases == (1,)
    assert np.isnan(first.deleted_parameters["rho"][1])
    np.testing.assert_array_equal(first.deleted_parameters["rho"], second.deleted_parameters["rho"])
    np.testing.assert_allclose(first.cooks_distance, second.cooks_distance, equal_nan=True)


@pytest.mark.parametrize(("options", "message"), [
    ({"coordinates": [0, 1, 2], "distance": "gcd"}, "longitude and latitude"),
    ({"coordinates": [[0, 0], [1, 91], [2, 1]], "distance": "gcd"}, "longitude and latitude"),
    ({"coordinates": [0, 1, 2], "distance_matrix": np.zeros((3, 3))}, "either distance_matrix or coordinates"),
    ({"distance_matrix": np.zeros((3, 3)), "distance": "manhattan"}, "either distance_matrix or coordinates"),
    ({"distance_matrix": np.zeros((2, 3))}, "square"),
    ({"distance_matrix": np.eye(3)}, "zero diagonal"),
    ({"distance_matrix": [[0, -1, 0], [-1, 0, 0], [0, 0, 0]]}, "nonnegative"),
    ({"distance_matrix": [[0, 2, 0], [1, 0, 0], [0, 0, 0]]}, "symmetric"),
    ({"distance_matrix": np.zeros((2, 2))}, "one row per effect"),
    ({"distance_matrix": np.zeros((2, 2)), "distance_levels": ["a", "b"]}, "supplied together"),
    ({"distance_matrix": np.zeros((2, 2)), "distance_levels": ["a", "a"],
      "location_ids": ["a", "a", "a"]}, "must be unique"),
    ({"distance_matrix": np.zeros((2, 2)), "distance_levels": ["a", "b"],
      "location_ids": ["a", "b", "c"]}, "must appear"),
    ({"coordinates": [0, 1, 2], "distance": lambda _: np.zeros((2, 2))}, "one row per effect"),
    ({"distance_matrix": [[0, 0, 2], [0, 0, 1], [2, 1, 0]]}, "positive semidefinite"),
])
def test_invalid_spatial_distance_inputs_raise(options, message):
    with pytest.raises(ValueError, match=message):
        meta_spatial([0.1, 0.2, 0.5], [0.1] * 3, tau2=.5, rho=1, **options)
