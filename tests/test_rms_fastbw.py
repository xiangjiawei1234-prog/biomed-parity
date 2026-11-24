import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rms_fastbw import fast_backward


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_fastbw"
SPECS = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
CASES = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _compare(case):
    options = dict(SPECS[case["id"]])
    for field in ("id", "fit", "seed"):
        del options[field]
    groups = {name: np.atleast_1d(indices).tolist() for name, indices in case["terms"].items()}
    result = fast_backward(case["coefficients"], case["covariance"], groups,
                           full_r_squared=case["full_r_squared"], residual_df=case["residual_df"],
                           **options)
    expected = case["expected"]
    assert result.kept_terms == tuple(np.atleast_1d(expected["kept_terms"]))
    assert tuple(step.term for step in result.steps) == tuple(np.atleast_1d(expected["deleted_terms"]))
    np.testing.assert_array_equal(result.kept_indices, np.atleast_1d(expected["kept_indices"]))
    np.testing.assert_array_equal(result.deleted_indices, np.atleast_1d(expected["deleted_indices"]))
    np.testing.assert_allclose(result.coefficients, np.atleast_1d(expected["coefficients"]), atol=2e-11, rtol=0)
    if result.kept_indices.size:
        np.testing.assert_allclose(result.covariance, expected["covariance"], atol=2e-11, rtol=0)
    else:
        assert result.covariance.shape == (0, 0)
    assert result.coefficient_path.shape == (len(result.steps), len(case["coefficients"]))
    for row, step, ref_stats, ref_beta in zip(result.coefficient_path, result.steps, expected["steps"], expected["path"], strict=True):
        stats = [step.chi_square, step.df, step.p_value, step.residual_chi_square, step.residual_df,
                 step.residual_p_value, step.residual_aic]
        if step.r_squared is not None:
            stats.append(step.r_squared)
        np.testing.assert_allclose(stats, ref_stats, atol=2e-10, rtol=0)
        if all(value is None for value in ref_beta):
            assert not result.kept_indices.size
            np.testing.assert_array_equal(row, 0)
        else:
            np.testing.assert_allclose(row, ref_beta, atol=2e-11, rtol=0)
    if case["refits"]:
        for row, step, refit in zip(result.coefficient_path, result.steps, case["refits"], strict=True):
            np.testing.assert_allclose(row, refit["coefficients"], atol=2e-11, rtol=0)
            assert step.r_squared == pytest.approx(refit["r_squared"], abs=2e-11)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_rms_fastbw_against_recorded_r(case):
    _compare(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_rms_fastbw_against_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, check=True, text=True,
    )
    for case in json.loads(result.stdout)["cases"]:
        _compare(case)


def test_noncontiguous_groups_and_forced_terms():
    beta = [0.2, 0, 0, 0, 0.4]
    covariance = np.eye(5)
    terms = {"two_columns": [3, 1], "forced": [2]}
    result = fast_backward(beta, covariance, terms, force="forced")
    np.testing.assert_array_equal(result.deleted_indices, [3, 1])
    np.testing.assert_array_equal(result.kept_indices, [0, 2, 4])
    assert result.kept_terms == ("forced",)
    assert result.steps[0].df == 2
    result = fast_backward(beta, covariance, terms, force=list(terms))
    assert result.steps == ()
    np.testing.assert_array_equal(result.coefficients, beta)


def test_invalid_covariance_and_overlapping_terms_are_rejected():
    with pytest.raises(ValueError, match="positive definite"):
        fast_backward([0, 0], [[1, 1], [1, 1]], {"a": [1]})
    with pytest.raises(ValueError, match="unique"):
        fast_backward([0, 0], np.eye(2), {"a": [1], "b": [1]})


def test_symmetrizing_large_finite_covariance_does_not_overflow():
    fit = fast_backward([1., 0.], [[1e308, 0], [0, 1]], {"x": [1]})
    np.testing.assert_array_equal(fit.covariance, [[1e308]])
