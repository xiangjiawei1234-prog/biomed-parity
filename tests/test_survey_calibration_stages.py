from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_calibration_stages import (
    calibrate_cluster_constant, calibrate_cluster_replicates, calibrate_within_stage, calibrated_stage_total,
)
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_calibration_stages"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=2e-11)


def _assert_constant(factors, group, active=None):
    group = np.asarray(group)
    active = np.ones(len(group), dtype=bool) if active is None else active
    for unit in np.unique(group[active]):
        selected = factors[(group == unit) & active]
        np.testing.assert_allclose(selected, selected[0], atol=1e-14, rtol=0)


def _check_case(case, reference):
    data = reference["data"]
    result = reference["results"][case["id"]]
    weights, design, outcomes = (np.asarray(data[key]) for key in ("weights", "variables", "outcomes"))
    variance = data["variance"] if case.get("variance") else None
    if case["mode"] == "within":
        stage = case["stage"]
        convert = (lambda key: key) if stage == 1 else (lambda key: tuple(key.split("/")))
        known = {convert(k): v for k, v in result["known"].items()}
        geometry = dict(stage=stage, strata=data["strata"], fpc=None if case.get("ultimate") else data["fpc"])
        actual = calibrated_stage_total(
            outcomes, weights, design, known, data["clusters"], data["stage_probs"],
            variance=variance, epsilon=1e-11, **geometry,
        )
        target = result["expected"]
        fit = actual.calibration
        assert actual.design_df == target["df"]
        assert fit.stage == stage
        _assert_close(actual.estimate, target["totals"])
        _assert_close(actual.covariance, target["covariance"])
        _assert_close(actual.standard_errors, np.sqrt(np.diag(target["covariance"])))
        _assert_close(fit.weights, target["weights"])
        _assert_close(fit.multipliers, target["multipliers"])
        _assert_close(fit.prefix_weights, result["prefix_weights"])
        for key, conditional in result["conditional"].items():
            _assert_close(fit.cluster_fits[convert(key)].control_totals, conditional)
            _assert_close(fit.cluster_fits[convert(key)].control_totals, known[convert(key)])
        return

    options = dict(calfun=case["calfun"], bounds=case.get("bounds"), variance=variance, epsilon=1e-11)
    expected_survey = result["survey"]
    index, population = result["index"], result["population"]
    if case["mode"] == "aggregate":
        for convention, expected in (("standard", result["standard_weights"]), ("survey", expected_survey["weights"])):
            actual = calibrate_cluster_constant(weights, design, population, index, convention=convention, **options)
            _assert_close(actual.weights, expected)
            _assert_constant(actual.multipliers, index)
            assert actual.cluster_fit.converged
            assert actual.matched == (convention == "standard")
            _assert_close(actual.control_totals, population if actual.matched else expected_survey["controls"])
        return

    replica = svrepdesign(
        result["replicate_input"], weights, type="other", combined_weights=case["combined"], mse=True, scale=0.25,
    )
    for convention, expected_sampling, expected_analysis in (
        ("standard", result["standard_weights"], result["standard_analysis"]),
        ("survey", expected_survey["weights"], result["survey_analysis"]),
    ):
        warning = (
            pytest.warns(RuntimeWarning, match="not constant within aggregate_index")
            if convention == "survey" else nullcontext()
        )
        with warning:
            actual = calibrate_cluster_replicates(replica, design, population, index, convention=convention, **options)
        assert actual.combined_weights
        _assert_close(actual.sampling_weights, expected_sampling)
        _assert_close(actual.analysis_weights, expected_analysis)
        original = replica.analysis_weights
        np.testing.assert_array_equal(actual.analysis_weights[original == 0], 0.)
        for j in range(original.shape[1]):
            active = original[:, j] > 0
            factor = np.divide(actual.analysis_weights[:, j], original[:, j], where=active,
                               out=np.zeros(len(weights)))
            _assert_constant(factor, index, active=active)
        totals = actual.total(outcomes)
        if convention == "survey":
            assert actual.design_df == expected_survey["df"]
            _assert_close(totals.estimate, expected_survey["totals"])
            _assert_close(totals.covariance, expected_survey["covariance"])
        else:
            attained = np.einsum("ij,ir->jr", design, actual.analysis_weights)
            _assert_close(attained, np.broadcast_to(np.asarray(population)[:, None], attained.shape))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_matches_recorded_r(case):
    _check_case(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_matches_live_r():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        check=True, text=True, capture_output=True, timeout=60,
    )
    reference = json.loads(output.stdout)
    for case in CASES:
        _check_case(case, reference)


def test_physical_row_bounds_share_one_multiplier_and_leave_zeros_unchanged():
    fit = calibrate_cluster_constant(
        [1., 2., 3., 4., 0.], np.ones(5), 11.2, ["a", "a", "b", "b", "b"],
        bounds=([.8, 1.8, 2., 3., 1.], [1.1, 2.8, 4., 5., 1.1]), bounds_const=True,
    )
    _assert_close(fit.multipliers, [1.1, 1.1, 7.9 / 7, 7.9 / 7, 7.9 / 7])
    assert fit.weights[-1] == 0
    _assert_close(fit.control_totals, [11.2])


def test_cluster_bounds_with_empty_intersection_are_rejected():
    with pytest.raises(ValueError, match="no common calibration multiplier"):
        calibrate_cluster_constant(
            [1., 2., 3.], [1, 1, 1], 7, ["a", "a", "b"], bounds=(1, 1.1), bounds_const=True,
        )


def test_equal_weights_within_units_match_both_conventions():
    weights, groups = [2, 2, 3, 3, 1, 1], [1, 1, 2, 2, 3, 3]
    control = [[1, 0], [1, 0.5], [1, 1], [1, 2], [1, 1], [1, 3]]
    args = weights, control, [13., 15.5], groups
    standard = calibrate_cluster_constant(*args)
    legacy = calibrate_cluster_constant(*args, convention="survey")
    assert standard.matched and legacy.matched
    _assert_close(standard.weights, legacy.weights)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"stage": 0}, "positive integer"),
        ({"stage": 2}, "greater than"),
        ({"population": {"a": [4, 1]}}, "every sampled stage cluster"),
        ({"stage_probabilities": [.4, .5, .6, .6]}, "constant within each sampling unit"),
        ({"stage_probabilities": [0, 0, .6, .6]}, "probabilities"),
        ({"variables": [[1, 0], [1, 0], [1, 0], [1, 1]]}, "cluster 'a': linear calibration"),
    ],
)
def test_within_stage_diagnoses_infeasible_cohorts(changes, message):
    inputs = dict(
        weights=[2, 2, 3, 3], variables=[[1, 0], [1, 1], [1, 0], [1, 1]],
        population={"a": [2, 1], "b": [4, 2]}, clusters=["a", "a", "b", "b"],
        stage_probabilities=[.4, .4, .6, .6],
    )
    inputs.update(changes)
    with pytest.raises(ValueError, match=message):
        calibrate_within_stage(**inputs)
