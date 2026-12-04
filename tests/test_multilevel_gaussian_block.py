import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.chained_imputation import GaussianImputationBlock, mice_impute
from biomed_parity.multilevel_gaussian_block import (
    TwoLevelGaussianBlockOptions,
    _patterns,
    _update_cells,
    impute_two_level_gaussian_block,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_gaussian_block"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _data(case):
    return np.asarray(case["y"], dtype=float), np.column_stack([case[k] for k in ("cluster", "x", "z")])


def _compare(case):
    y, x = _data(case)
    prior = case["prior"]
    result = impute_two_level_gaussian_block(
        y, x, [-2, 1, -1], m=480, seed=4815,
        options=TwoLevelGaussianBlockOptions(
            burn_in=1200, thin=32, residual_prior_scale=prior["Binv"], residual_prior_df=prior["a"],
            random_prior_scale=prior["Dinv"], random_prior_df=prior["c"],
        ),
    )
    known = np.isfinite(y)
    np.testing.assert_array_equal(result[:, known], np.broadcast_to(y[known], (len(result), known.sum())))
    error = result - np.asarray(case["fixed"])
    absent = np.asarray(case["systematic"])
    missing = np.isnan(y)
    within, sibling, pairs = (case[k] for k in ("within", "sibling", "absent"))
    sporadic = np.where(missing[~absent], error[:, ~absent], np.nan)
    moments = np.column_stack([
        error[:, absent].mean(axis=1), np.nanmean(sporadic, axis=1),
        (error[:, absent]**2).mean(axis=1), np.nanmean(sporadic**2, axis=1),
        (error[:, within, 0] * error[:, within, 1]).mean(axis=1),
        (error[:, sibling, 0] * error[:, sibling, 1]).mean(axis=1),
        (error[:, pairs[::2], 0] * error[:, pairs[1::2], 1]).mean(axis=1),
    ])
    batches = moments.reshape((12, 40, -1)).mean(axis=1)
    mcse = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), case["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - case["expected"]) / mcse, 4.)


def test_gaussian_block_matches_pan_reference_distribution():
    _compare(EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_gaussian_block_matches_live_pan():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")],
                            check=True, capture_output=True, text=True)
    _compare(json.loads(result.stdout))


def test_gaussian_block_conditions_on_observed_cells_and_marginalizes_untargeted_cells():
    values = np.tile([np.nan, 4., np.nan], (16000, 1))
    known = np.isfinite(values)
    target = np.tile([True, False, False], (len(values), 1))
    covariance = np.array([[4., 1.5, 1.], [1.5, 3., .5], [1., .5, 2.]])
    _update_cells(values, np.zeros_like(values), covariance, _patterns(known, target), np.random.default_rng(27))
    np.testing.assert_allclose(values[:, 0].mean(), 2., atol=.05)
    np.testing.assert_allclose(values[:, 0].var(), 3.25, atol=.10)
    assert (values[:, 1] == 4).all() and np.isnan(values[:, 2]).all()


def test_gaussian_block_masks_and_validation():
    y, x = _data(EXPECTED)
    options = TwoLevelGaussianBlockOptions(burn_in=5, thin=2)
    target = np.zeros(y.shape, dtype=bool)
    target[5:8, 0] = True
    observed = np.isfinite(y)
    observed[6, 0] = False
    first = impute_two_level_gaussian_block(y, x, [-2, 1, -1], where=target, observed=observed,
                                            options=options, m=2, seed=31)
    other = y.copy()
    other[6, 0] = 5e5
    second = impute_two_level_gaussian_block(other, x, [-2, 1, -1], where=target, observed=observed,
                                             options=options, m=2, seed=31)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[:, ~target], np.broadcast_to(y[~target], (2, (~target).sum())))
    assert np.isfinite(first[:, target]).all()
    with pytest.raises(ValueError, match="identify all fixed effects"):
        impute_two_level_gaussian_block(y, np.column_stack((x, x[:, 1])), [-2, 1, -1, 1], options=options)
    x[6, 2] = np.nan
    with pytest.raises(ValueError, match="target rows require complete selected predictors"):
        impute_two_level_gaussian_block(y, x, [-2, 1, -1], where=target, options=options)


def test_gaussian_block_visits_atomically_before_a_single_column_update():
    y, x = _data(EXPECTED)
    data = np.column_stack([x, y, np.full(len(x), np.nan)])
    block = GaussianImputationBlock([3, 4, 5], [-2, 1, -1, 0, 0, 0, 0],
                                    TwoLevelGaussianBlockOptions(burn_in=12, thin=2))

    def total(current):
        return current[:, 3:6].sum(axis=1)

    result = mice_impute(data, methods=[None] * 6 + [total], gaussian_blocks={"panel": block},
                         visit_sequence=["panel", 6], m=2, iterations=2, seed=42)
    assert np.isfinite(result.completed).all()
    np.testing.assert_array_equal(result.where, np.isnan(data))
    np.testing.assert_allclose(result.completed[:, :, 6], result.completed[:, :, 3:6].sum(axis=2))
    for column in (3, 4, 5, 6):
        positions = np.isnan(data[:, column])
        np.testing.assert_allclose(result.chain_mean[:, -1, column], result.completed[:, positions, column].mean(axis=1))

    with pytest.raises(ValueError, match="visit_sequence"):
        mice_impute(data, methods=[None] * 6 + [total], gaussian_blocks={"panel": block}, visit_sequence=[6])


def test_default_chain_methods_leave_joint_members_to_named_blocks():
    y, x = _data(EXPECTED)
    data = np.column_stack([x, y])
    block = GaussianImputationBlock([3, 4, 5], [-2, 1, -1, 0, 0, 0],
                                    TwoLevelGaussianBlockOptions(burn_in=5, thin=1))
    result = mice_impute(data, gaussian_blocks={"panel": block}, visit_sequence=["panel", "panel"],
                         m=1, iterations=1, seed=45)
    assert np.isfinite(result.completed).all()
    np.testing.assert_array_equal(result.where, np.isnan(data))
