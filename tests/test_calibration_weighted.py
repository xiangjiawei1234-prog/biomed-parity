from dataclasses import fields
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.calibration import validate_logistic


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "calibration_weighted"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["cases"]
COLUMNS = ("original", "training", "test", "optimism", "corrected", "lower", "upper")


def _arguments(case):
    return {key: value for key, value in case.items() if key != "id"}


def _assert_case(case, expected):
    result = validate_logistic(**_arguments(case))
    assert result.metric_names == tuple(expected["metric_names"])
    assert result.failed_replicates == tuple(expected["failed_replicates"])
    np.testing.assert_array_equal(result.counts, expected["counts"])
    for column in COLUMNS:
        np.testing.assert_allclose(getattr(result, column), expected[column], atol=5e-9,
                                   rtol=1e-8, err_msg=column)


@pytest.mark.parametrize("case,expected", list(zip(CASES, EXPECTED, strict=True)),
                         ids=[case["id"] for case in CASES])
def test_fixed_weighted_resamples_match_r_glm(case, expected):
    _assert_case(case, expected)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_fixed_weighted_resamples_match_live_r():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=60,
    )
    reference = json.loads(output.stdout)
    for case, expected in zip(CASES, reference["cases"], strict=True):
        _assert_case(case, expected)
    upstream = reference["upstream_audit"]
    assert upstream["fit_warns_weights_ignored"]
    assert abs(upstream["original_brier_difference"]) > .01
    assert upstream["maximum_training_test_difference"] == 0


def test_unit_case_weights_agree_with_the_original_unweighted_path():
    args = _arguments(CASES[1])
    args.pop("weights")
    ordinary = validate_logistic(**args)
    weighted = validate_logistic(weights=np.ones(len(args["y"])), **args)
    assert weighted.failed_replicates == ordinary.failed_replicates
    np.testing.assert_array_equal(weighted.counts, ordinary.counts)
    for column in COLUMNS:
        np.testing.assert_allclose(getattr(weighted, column), getattr(ordinary, column), atol=5e-10)


def test_zero_weight_rows_have_no_influence_when_indices_are_fixed():
    args = _arguments(CASES[0])
    original = validate_logistic(**args)
    excluded = np.asarray(args["weights"]) == 0
    x = np.asarray(args["x"], dtype=float)
    y = np.asarray(args["y"])
    x[excluded] = 500
    y[excluded] = 1 - y[excluded]
    modified = validate_logistic(**(args | {"x": x, "y": y}))
    for field in fields(original):
        np.testing.assert_array_equal(getattr(modified, field.name), getattr(original, field.name))


def test_weight_units_affect_only_likelihood_index_corrections():
    args = _arguments(CASES[1])
    weights = np.asarray(args["weights"])
    baseline = validate_logistic(**args)
    scaled = validate_logistic(**(args | {"weights": 4 * weights}))
    discrepancy = np.zeros(len(baseline.metric_names))
    per_case = .75 / weights.sum()
    for name, correction in (("D", 1), ("U", 2), ("Q", -1)):
        discrepancy[baseline.metric_names.index(name)] = per_case * correction
    np.testing.assert_allclose(scaled.original - baseline.original, discrepancy, atol=1e-12)
    np.testing.assert_allclose(scaled.test - baseline.test, discrepancy, atol=1e-12)


@pytest.mark.parametrize(("weights", "message"), [
    ([1, 2, 3], "one nonnegative"),
    ([-1, 2, 3, 4], "one nonnegative"),
    ([1, 2, np.inf, 4], "finite"),
    ([1, 0, 1, 0], "both outcome classes must have positive total weight"),
])
def test_invalid_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        validate_logistic([[0], [0], [1], [1]], [0, 1, 0, 1], weights=weights)
