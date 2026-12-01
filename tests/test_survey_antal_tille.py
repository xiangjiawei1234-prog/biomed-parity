import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_antal_tille import _pair_marginals, _pair_weights, antal_tille_bootstrap_design
from biomed_parity.survey_replicates import svrepdesign


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "survey_antal_tille"
CASES = json.loads((FIXTURES / "cases.json").read_text())
SNAPSHOT = json.loads((FIXTURES / "expected.json").read_text())


def _check_distribution(case, expected):
    pi = np.array(case["pi"])
    margin = _pair_marginals(pi[pi < 1])
    np.testing.assert_allclose(margin, expected["margins"], atol=2e-14)
    fixed = np.flatnonzero(margin == 1)
    if fixed.size:
        joint = np.zeros((len(margin), len(margin)))
        joint[fixed[0], :] = joint[:, fixed[0]] = margin
    else:
        w = _pair_weights(margin)
        joint = np.outer(w, w)
        np.fill_diagonal(joint, 0)
        joint *= 2 / joint.sum()
    np.fill_diagonal(joint, margin)
    np.testing.assert_allclose(joint, expected["pair_joint"], atol=3e-6, rtol=0)
    design = antal_tille_bootstrap_design(pi, replicates=24000, seed=20261130, mse=True)
    factors = design.replicate_weights
    assert np.isin(factors, [0, 1, 2, 3]).all()
    np.testing.assert_array_equal(factors.sum(axis=0), len(pi))
    np.testing.assert_array_equal(factors[pi == 1], 1)
    np.testing.assert_allclose(factors.mean(axis=1), expected["mean"], atol=0.024, rtol=0)
    np.testing.assert_allclose(np.cov(factors), expected["covariance"], atol=0.032, rtol=0)
    np.testing.assert_allclose(expected["public"]["mean"], expected["mean"], atol=0.04, rtol=0)
    np.testing.assert_allclose(expected["public"]["covariance"], expected["covariance"], atol=0.055, rtol=0)
    assert design.scale == 1 / 24000
    assert design.mse


def _check_downstream(expected):
    records = expected["rows"]
    pi = [row["pi"] for row in records]
    labels = [row["psu"] for row in records]
    strata = [row["strata"] for row in records]
    weights = [row["weight"] for row in records]
    outcomes = np.array([[row["x"], row["y"]] for row in records])
    factors = np.array(expected["factors"])
    design = svrepdesign(factors, weights, combined_weights=False, type="other", scale=1 / factors.shape[1], mse=True)
    assert design.design_df == expected["df"]
    for name in ("total", "mean"):
        result = getattr(design, name)(outcomes)
        reference = expected[name]
        np.testing.assert_allclose(result.estimate, reference["coef"], atol=3e-12, rtol=0)
        np.testing.assert_allclose(result.covariance, reference["cov"], atol=2e-9, rtol=0)
        np.testing.assert_allclose(result.replicate_estimates, reference["replicates"], atol=3e-12, rtol=0)
    generated = antal_tille_bootstrap_design(pi, unit_ids=labels, strata=strata, weights=weights, seed=2112,
                                             replicates=11)
    np.testing.assert_array_equal(generated.replicate_weights[[0, 6]], generated.replicate_weights[[1, 7]])
    np.testing.assert_array_equal(generated.replicate_weights[-1], 1)
    np.testing.assert_array_equal(generated.replicate_weights[[0, 2, 3, 4]].sum(axis=0), 4)
    np.testing.assert_array_equal(generated.replicate_weights[[5, 6, 8, 9]].sum(axis=0), 4)
    np.testing.assert_allclose(generated.analysis_weights, generated.replicate_weights * np.array(weights)[:, None])


@pytest.mark.parametrize("case", CASES, ids=lambda v: v["id"])
def test_antal_tille_distribution_matches_r_enumeration(case):
    _check_distribution(case, SNAPSHOT["results"][case["id"]])


def test_antal_tille_clustered_design_pipeline_matches_r():
    _check_downstream(SNAPSHOT["downstream"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_antal_tille_matches_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=100,
    )
    expected = json.loads(result.stdout)
    for case in CASES:
        _check_distribution(case, expected["results"][case["id"]])
    _check_downstream(expected["downstream"])


def test_antal_tille_certainty_and_validation():
    certainty = antal_tille_bootstrap_design([1, 1], strata=["s", "t"], replicates=1)
    np.testing.assert_array_equal(certainty.replicate_weights, [[1], [1]])
    two = antal_tille_bootstrap_design([0.35, 0.6], seed=30)
    np.testing.assert_array_equal(two.replicate_weights.sum(axis=0), 2)
    with pytest.raises(ValueError, match="two noncertainty"):
        antal_tille_bootstrap_design([0.45, 1])
    with pytest.raises(ValueError, match="constant within"):
        antal_tille_bootstrap_design([0.2, 0.3, 0.45], unit_ids=["a", "a", "b"])
    with pytest.raises(ValueError, match="single sampling stage"):
        antal_tille_bootstrap_design([0.8, 0.6], unit_ids=[[1, 2], [3, 4]])
