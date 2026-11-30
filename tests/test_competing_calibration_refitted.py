import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest
from scipy.special import expit

from biomed_parity.competing_calibration_refitted import bootstrap_refitted_nne_calibration


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "competing_calibration_refitted"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _check(case, reference):
    mode = case["mode"]
    data = reference["cohort"]
    source = data if mode == "paired" else reference["development"]

    def design(values):
        return np.column_stack((np.ones(len(values["marker"])), values["marker"], values["z"]))

    x, future = design(source), design(data)
    response = np.asarray(source["response"])

    def refit(train, validation, horizon):
        coefficient = np.linalg.lstsq(x[train], response[train], rcond=None)[0]
        return expit(future[validation] @ coefficient)[:, None]

    fit = bootstrap_refitted_nne_calibration(
        data["time"], data["status"], reference["horizon"], refit, cause=case["cause"], estimator=case["estimator"],
        grid=None if mode == "validation" else case["user_grid"], bandwidth=case["bandwidth"], round_digits=case["digits"],
        confidence_level=.9, training_size=None if mode == "paired" else len(x), resample=mode,
        training_indices=None if mode == "validation" else case["training_indices"],
        validation_indices=None if mode in ("training", "paired") else case["validation_indices"],
    )
    np.testing.assert_array_equal(fit.training_indices, case["training_indices"])
    np.testing.assert_array_equal(fit.validation_indices, case["validation_indices"])
    np.testing.assert_allclose(fit.grid, case["user_grid"], atol=2e-14, rtol=0)
    for output, expected in ((fit.point, case["point"]), (fit.observed, case["observed"])):
        for key, values in expected.items():
            np.testing.assert_allclose(getattr(output, key), np.asarray(values, float), atol=2e-14, rtol=0)
    np.testing.assert_array_equal(fit.gap.valid_counts, fit.observed.valid_counts)
    np.testing.assert_array_equal(fit.gap.estimate, fit.observed.estimate - fit.grid)
    np.testing.assert_array_equal(fit.gap.draws, fit.observed.draws - fit.grid)
    np.testing.assert_array_equal(fit.gap.pointwise_interval, fit.observed.pointwise_interval - fit.grid[:, None])
    np.testing.assert_array_equal(fit.gap.simultaneous_interval, fit.observed.simultaneous_interval - fit.grid[:, None])
    if mode == "paired":
        assert np.isnan(fit.observed.draws[-1]).all()
        assert np.isnan(fit.observed.estimate[[0, -1]]).all()
        assert np.isfinite(fit.observed.simultaneous_interval[1:-1]).all()


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_continuous_refitted_calibration_matches_recorded_r(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_continuous_refitted_calibration_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    result = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    reference = json.loads(result.stdout)
    for case in reference["cases"]:
        _check(case, reference)


def test_original_automatic_bandwidth_preserves_rounding_for_pooled_calibration():
    def refit(train, validation, horizon):
        return np.full((len(validation), 1), .253)

    refitted = bootstrap_refitted_nne_calibration(
        [1, 2, 3, 4], [1, 2, 0, 1], 2.5, refit, training_indices=[[0, 1, 2, 3], [3, 3, 1, 2]],
    )
    assert refitted.point.bandwidth == 1.0
    np.testing.assert_array_equal(refitted.grid, [.25])
    assert refitted.observed.complete_count == 2


def test_validation_only_reuses_fit_and_paired_design_rejects_independent_draws():
    calls = []

    def refit(train, validation, horizon):
        calls.append(train.copy())
        return np.full((len(validation), 1), .5)

    args = ([1, 2, 3, 4], [1, 2, 0, 1], 2.5, refit)
    validation = [[0, 1, 2, 3], [3, 3, 1, 2]]
    fit = bootstrap_refitted_nne_calibration(*args, training_size=4, resample="validation", validation_indices=validation)
    assert len(calls) == 1
    np.testing.assert_array_equal(fit.validation_indices, validation)
    with pytest.raises(ValueError, match="paired training_indices"):
        bootstrap_refitted_nne_calibration(*args, validation_indices=validation)
    with pytest.raises(ValueError, match="must match the number"):
        bootstrap_refitted_nne_calibration(*args, training_indices=validation, n_resamples=3)
