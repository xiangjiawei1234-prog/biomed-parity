import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity._meta_spatial_joint import _JointSpatial
from biomed_parity.meta_influence import meta_influence
from biomed_parity.meta_multivariate import MetaOutcomeTerm, meta_multivariate_terms
from biomed_parity.meta_random_slopes import MetaRandomSlopeTerm
from biomed_parity.meta_spatial import MetaSpatialTerm


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "meta_mixed_spatial"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _inputs():
    study = np.repeat(np.arange(1, 25), 6)
    position = np.tile(np.arange(6), 24)
    index = np.arange(1, len(study) + 1)
    endpoint = np.array([2, 1, 3, 1, 3, 2])[position]
    centre = (2 * study + position) % 19
    dose = np.sin(index * .7)
    east = (position - 2.5) / 2 + .06 * (study % 3) + .17 * np.cos(index * .41)
    north = .13 * np.sin(study * 1.27 + position * .5)
    coordinates = np.column_stack((east, north))
    design = np.column_stack(((study % 5) / 4, dose))
    v = .08 + ((index * 9) % 17) / 350
    sampling = .13 * np.outer(np.sqrt(v), np.sqrt(v)) * (study[:, None] == study)
    np.fill_diagonal(sampling, v)
    return study, endpoint, centre, dose, coordinates, design, sampling


def _check_fit(case, expected, sparse=False):
    study, endpoint, centre, dose, coordinates, design, sampling = _inputs()
    left = case["pair"][0]
    outcomes = {"left": MetaOutcomeTerm(study, endpoint, "UN", (1, 2, 3))} if left == "UN" else {}
    slopes = {"left": MetaRandomSlopeTerm(study, dose, "GEN")} if left == "GEN" else {}
    spatial = {"left": MetaSpatialTerm(coordinates, study, "SPGAU")} if left == "SPGAU" else {}
    city_distance = np.abs(coordinates[:, None, :] - coordinates[None, :, :]).sum(axis=-1)
    if case.get("rho") is None:
        spatial["right"] = MetaSpatialTerm(coordinates, centre, distance="manhattan", tau2=case.get("tau2"))
    else:
        reverse = np.arange(len(study))[::-1]
        spatial["right"] = MetaSpatialTerm(
            groups=centre, distance_matrix=city_distance[np.ix_(reverse, reverse)],
            location_ids=np.arange(len(study)), distance_levels=reverse, rho=case["rho"],
        )
    result = meta_multivariate_terms(
        expected["effects"], sampling, outcomes, sparse=sparse, random_slopes=slopes, spatial_terms=spatial, moderators=design,
        method=case["method"], test="t", dfs="contain", confidence_level=.9,
        profile={"right": [(case["profile"], 0)]} if case.get("profile") else False,
    )
    assert result.structures == dict(zip(("left", "right"), case["pair"], strict=True))
    def array(value):
        return value.toarray() if hasattr(value, "toarray") else value

    left_covariance = array(result.random_covariances["left"])
    if left == "SPGAU":
        p = result.spatial_parameters["left"]
        np.testing.assert_allclose([p.tau2, p.rho], expected["first_variance"] + expected["first_range"], atol=3e-6)
        distances = np.hypot.reduce(coordinates[:, None, :] - coordinates[None, :, :], axis=-1)
        left_kernel = p.tau2 * np.exp(-(distances / p.rho)**2) * (study[:, None] == study)
        np.testing.assert_allclose(left_covariance, left_kernel, atol=1e-14)
    else:
        np.testing.assert_allclose(left_covariance, expected["first"], atol=5e-6, rtol=0)
        if left == "UN":
            left_kernel = left_covariance[endpoint[:, None] - 1, endpoint - 1]
        else:
            z = np.column_stack((np.ones(len(dose)), dose))
            left_kernel = np.einsum("ij,jk,lk->il", z, left_covariance, z)
        left_kernel *= study[:, None] == study
    p = result.spatial_parameters["right"]
    np.testing.assert_allclose([p.tau2, p.rho], [expected["second_variance"], expected["second_range"]], atol=3e-6)
    right_kernel = p.tau2 * np.exp(-city_distance / p.rho) * (centre[:, None] == centre)
    np.testing.assert_allclose(array(result.random_covariances["right"]), right_kernel, atol=1e-14)
    np.testing.assert_allclose(array(result.random_correlations["right"]), right_kernel / p.tau2, atol=1e-14)
    np.testing.assert_allclose(array(result.fit.marginal_covariance), sampling + left_kernel + right_kernel, atol=1e-14)
    np.testing.assert_allclose(result.fit.coefficients, expected["coefficients"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(result.fit.inference.covariance, expected["coefficient_covariance"], atol=2e-6, rtol=0)
    np.testing.assert_array_equal(result.fit.inference.degrees_of_freedom, expected["df"])
    assert result.fit.log_likelihood == pytest.approx(expected["log_likelihood"], rel=0, abs=5e-8)
    if case.get("profile"):
        interval = result.parameter_intervals["right"][case["profile"], 0]
        np.testing.assert_allclose([interval.estimate, interval.lower, interval.upper], expected["interval"], atol=3e-6)
    if case.get("tau2") is not None:
        assert p.tau2 == case["tau2"]
    if case.get("rho") is not None:
        assert p.rho == case["rho"]
    if case.get("influence"):
        diag = meta_influence(result.fit, cluster=study % 4)
        ref = expected["influence"]
        assert diag.labels == tuple(ref["labels"])
        assert not diag.failed_cases
        np.testing.assert_allclose(diag.deleted_parameters["left"], [row["first"] for row in ref["deleted"]], atol=2e-5)
        np.testing.assert_allclose(diag.deleted_parameters["right"],
                                   [[row["tau2"], row["rho"]] for row in ref["deleted"]], atol=2e-5)
        np.testing.assert_allclose(diag.deleted_coefficients, [row["coefficients"] for row in ref["deleted"]], atol=2e-5)
        np.testing.assert_allclose(diag.cooks_distance, ref["cook"], atol=2e-5)
        np.testing.assert_allclose(diag.dfbetas, ref["dfbetas"], atol=2e-5)
        np.testing.assert_allclose(diag.studentized_residuals, ref["studentized"], atol=2e-5)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
@pytest.mark.parametrize("sparse", [False, True])
def test_mixed_spatial_fit_matches_r_snapshot(case, sparse):
    _check_fit(case, EXPECTED[case["id"]], sparse)


@pytest.mark.parametrize("structure", ["SPEXP", "SPGAU", "SPLIN", "SPRAT", "SPSPH"])
def test_joint_spatial_kernel_derivatives_use_distance_units(structure):
    term = MetaSpatialTerm([0, .12, .7, 2, 0, .13], [1, 1, 1, 1, 2, 2], structure)
    position = np.array([.4, .72])
    component = _JointSpatial(term, 6, .17)
    _, derivatives = component.evaluate(position, gradient=True)
    for index, step in enumerate(np.eye(2) * 1e-6):
        high, _ = component.evaluate(position + step, gradient=False)
        low, _ = component.evaluate(position - step, gradient=False)
        np.testing.assert_allclose(derivatives[index], (high - low) / 2e-6, atol=2e-8)


def test_joint_spatial_fixed_boundaries_and_zero_variance():
    groups = [1, 1, 1, 2, 2, 2]
    coordinates = [0, 0, 1, 0, 0, 1]
    result = meta_multivariate_terms(
        [.3, .31, .1, .2, .21, -.4], [.1] * 6, {},
        spatial_terms={
            "coincident": MetaSpatialTerm(coordinates, groups, tau2=.17, rho=0),
            "intercept": MetaSpatialTerm(coordinates, groups, tau2=.24, rho=np.inf),
            "absent": MetaSpatialTerm(coordinates, groups, tau2=0),
        },
    )
    labels = np.asarray(groups)
    same_group = labels[:, None] == labels
    points = np.asarray(coordinates)
    same_site = points[:, None] == points
    np.testing.assert_allclose(result.fit.marginal_covariance, .1 * np.eye(6) + .24 * same_group + .17 * (same_group & same_site))
    assert result.spatial_parameters["coincident"].rho == 0
    assert result.spatial_parameters["intercept"].rho == np.inf
    assert np.isnan(result.spatial_parameters["absent"].rho)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_mixed_spatial_fit_matches_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")], text=True)
    reference = json.loads(output)["results"]
    for case in CASES:
        _check_fit(case, reference[case["id"]])
