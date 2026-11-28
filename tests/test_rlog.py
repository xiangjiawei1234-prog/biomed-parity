import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rlog import rlog


HERE = Path(__file__).resolve().parents[1] / "validation" / "rlog"
CASES = json.loads((HERE / "cases.json").read_text())
EXPECTED = json.loads((HERE / "expected.json").read_text())["results"]


def _assert_reference(case, expected):
    result = rlog(
        case["counts"], np.asarray(case["dispersion_fit"], dtype=float), case.get("beta_prior_variance"),
        size_factors=case.get("size_factors"), normalization_factors=case.get("normalization_factors"),
        intercept=np.asarray(case["intercept"], dtype=float) if "intercept" in case else None,
    )
    bases = np.asarray([-np.inf if value is None else value for value in expected["intercept"]])
    np.testing.assert_allclose(result.transformed, expected["transformed"], rtol=0, atol=2e-11)
    np.testing.assert_allclose(result.intercept, bases, rtol=0, atol=2e-11)
    np.testing.assert_array_equal(result.converged, np.isfinite(bases))
    assert result.beta_prior_variance == pytest.approx(expected["beta_prior_variance"], abs=2e-12, rel=0)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_rlog_matches_deseq2_snapshot(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_rlog_matches_live_deseq2():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
        capture_output=True, text=True, timeout=120, check=True,
    )
    actual = json.loads(run.stdout)["results"]
    for case in CASES:
        _assert_reference(case, actual[case["id"]])


def test_automatic_prior_rejects_constant_normalized_counts():
    with pytest.raises(ValueError, match="automatic beta_prior_variance is zero"):
        rlog([[2, 4, 6], [5, 10, 15]], [.1, .2], size_factors=[1, 2, 3])
    with pytest.raises(ValueError, match="positive normalized counts"):
        rlog([[0], [0]], [.1, .2], intercept=[0, 2])


def test_rlog_zero_features_and_default_units():
    counts = [[0, 0], [1, 4], [1, 1]]
    result = rlog(counts, [np.nan, 0.1, 1.2], 0.8)
    explicit = rlog(counts, [np.nan, 0.1, 1.2], 0.8, size_factors=[1, 1])
    np.testing.assert_array_equal(result.transformed, explicit.transformed)
    np.testing.assert_array_equal(result.transformed[0], [0, 0])
    assert result.intercept[0] == -np.inf
    assert not result.converged[0]
    zero = rlog([[0, 0]], [np.nan], 0.8)
    np.testing.assert_array_equal(zero.transformed, [[0, 0]])


def test_frozen_rlog_marks_nonfinite_reference_intercepts():
    result = rlog([[0], [7], [2], [1]], [0.4, np.nan, np.nan, np.nan], 0.8,
                  intercept=[1.0, -np.inf, np.inf, np.nan])
    np.testing.assert_array_equal(result.converged, [True, False, False, False])
    np.testing.assert_array_equal(result.intercept, [1, -np.inf, -np.inf, -np.inf])
    np.testing.assert_array_equal(result.transformed[1:], [[0], [0], [0]])
    assert result.transformed[0, 0] != 0


def test_rlog_reports_early_irregular_coefficient_stop():
    result = rlog([[2, 1]], [0.1], 1.0, size_factors=[1e-30, 1e-30])
    assert not result.converged[0]
    assert np.isfinite(result.transformed).all()


@pytest.mark.parametrize(
    "counts, dispersion, prior, options, match",
    [
        ([[0.5, 3]], [0.2], 1, {}, "counts must be integers"),
        ([[2**31, 3]], [0.2], 1, {}, "nonnegative 32-bit range"),
        ([[2]], [0.2], 1, {}, "at least two samples"),
        ([[2, 3]], [np.nan], 1, {}, "finite and nonnegative"),
        ([[2, 3]], [0.2, 0.3], 1, {}, "one real value per feature"),
        ([[2, 3]], [0.2], 0, {}, "positive scalar"),
        ([[2, 3]], [0.2], 1, {"size_factors": [1, 0]}, "positive value per sample"),
        ([[2, 3]], [0.2], 1, {"normalization_factors": [[1]]}, "match counts"),
        ([[2, 3]], [0.2], 1, {"intercept": [[1]]}, "one real value per feature"),
    ],
)
def test_rlog_rejects_invalid_inputs(counts, dispersion, prior, options, match):
    with pytest.raises(ValueError, match=match):
        rlog(counts, dispersion, prior, **options)
