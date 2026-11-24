import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.risk_resampled_roc import roc_resampled_competing_risks


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "risk_resampled_roc"
CASES = json.loads((FIXTURES / "cases.json").read_text())
REFERENCE = json.loads((FIXTURES / "expected.json").read_text())
METHODS = ("vertical", "horizontal")


def _assert_case(case, method, reference):
    result = reference["results"][case["id"]]
    predictions = np.array([list(draw.values()) for draw in result["predictions"]], dtype=float)
    subjects = np.arange(56)
    options = dict(cause=case["cause"], breaks=reference["breaks"], roc_grid=reference["grid"], roc_method=method)
    if case["censoring"] == "cox":
        options["censoring_covariates"] = np.cos(subjects)
    data = (subjects + 1, (subjects * 17 // 5) % 3, case["horizons"])

    roc = roc_resampled_competing_risks(*data, predictions, **options)
    fixed, observed = (roc.false_positive_rate, roc.true_positive_rate) if method == "vertical" else (
        roc.true_positive_rate, roc.false_positive_rate,
    )
    expected_draws = np.array([list(draw.values()) for draw in result["interpolated"][method]])
    np.testing.assert_allclose(roc.resampled_rate, expected_draws, atol=2e-13, rtol=0)
    np.testing.assert_allclose(observed, expected_draws.mean(axis=0), atol=2e-13, rtol=0)
    np.testing.assert_array_equal(roc.valid_resamples, np.full(observed.shape[:-1], len(predictions)))
    np.testing.assert_array_equal(fixed, np.broadcast_to(reference["grid"], fixed.shape))

    published = result["package_curve"][method]
    public_grid = np.array([[row["fixed"] for row in model] for model in published])
    public_rates = np.array([[row["interpolated"] for row in model] for model in published])
    if case["split"] == "bootcv":
        np.testing.assert_array_equal(fixed, public_grid)
        np.testing.assert_allclose(observed, public_rates, atol=2e-13, rtol=0)
        indices = [np.setdiff1d(subjects, training) for training in result["index"]]
    else:
        # The current repeated-fold scoring branch averages over its grid.
        np.testing.assert_allclose(fixed.mean(axis=-1, keepdims=True), public_grid, atol=2e-13, rtol=0)
        np.testing.assert_allclose(observed.mean(axis=-1, keepdims=True), public_rates, atol=2e-13, rtol=0)
        indices = [subjects] * len(predictions)
    compact = roc_resampled_competing_risks(
        *data, [matrix[:, rows] for matrix, rows in zip(predictions, indices, strict=True)],
        validation_indices=indices, **options,
    )
    np.testing.assert_array_equal(compact.resampled_rate, roc.resampled_rate)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_resampled_risk_roc_matches_reference(case, method):
    _assert_case(case, method, REFERENCE)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_resampled_risk_roc():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=120,
    )
    reference = json.loads(output.stdout)
    for case in CASES:
        for method in METHODS:
            _assert_case(case, method, reference)


def test_interpolation_uses_median_and_excludes_undefined_resamples():
    data = ([1, 2, 3, 4], [1, 1, 2, 2], [2], [[[.8], [.7], [.9], [.1]], [[.8], [.7], [np.nan], [np.nan]]])
    grid = [0, .25, .5, .75, 1]
    vertical = roc_resampled_competing_risks(*data, breaks=None, roc_grid=grid)
    horizontal = roc_resampled_competing_risks(*data, breaks=None, roc_grid=grid, roc_method="horizontal")
    np.testing.assert_array_equal(vertical.true_positive_rate[0, 0], [0, 0, .5, .75, 1])
    np.testing.assert_array_equal(horizontal.false_positive_rate[0, 0], [.5, .5, .5, .625, .75])
    np.testing.assert_array_equal(vertical.valid_resamples, [[1]])
    assert np.isnan(horizontal.resampled_rate[1]).all()
    with pytest.raises(ValueError, match="undefined ROC interpolation for resample 1"):
        roc_resampled_competing_risks(*data, breaks=None, skip_undefined=False)


def test_empty_and_misaligned_validation_draws():
    data = ([1, 2, 3], [1, 1, 0], [2])
    with pytest.raises(ValueError, match="distinct zero-based indices"):
        roc_resampled_competing_risks(*data, [[[.2], [.3]]], validation_indices=[[1, 1]])
    with pytest.raises(ValueError, match="at least one validation observation"):
        roc_resampled_competing_risks(*data, [np.empty((0, 1))], validation_indices=[[]])
    with pytest.raises(ValueError, match="shared validation rows"):
        roc_resampled_competing_risks(*data, [[[[.2], [np.nan], [.8]], [[.2], [.4], [.8]]]])
