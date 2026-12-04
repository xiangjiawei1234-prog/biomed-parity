import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.multilevel_mixed_jomo import impute_two_level_mixed_jomo
from biomed_parity.multilevel_nominal import TwoLevelNominalOptions


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_mixed_jomo_reference"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _compare(case):
    numeric = [case["outcomes"][name] for name in ("marker_a", "marker_b")]
    for name in ("binary", "nominal"):
        codes = {label: i for i, label in enumerate(case["categories"][name])}
        numeric.append([codes.get(label) for label in case["outcomes"][name]])
    y = np.asarray(numeric, dtype=float).T
    x = np.column_stack((case["cluster"], case["predictor"]))
    result = impute_two_level_mixed_jomo(
        y, x, [-2, 1], category_levels={2: [0, 1], 3: [0, 1, 2]},
        m=360, seed=4321, options=TwoLevelNominalOptions(burn_in=3000, thin=40),
    )
    missing = np.isnan(y)
    np.testing.assert_array_equal(result[:, ~missing], np.broadcast_to(y[~missing], (len(result), (~missing).sum())))
    assert np.isin(result[:, :, 2], (0, 1)).all() and np.isin(result[:, :, 3], (0, 1, 2)).all()
    absent = np.asarray(case["systematic"])
    error = result[:, :, :2] - np.asarray(case["fixed"])
    event = result[:, :, 2] == 0
    early, late = result[:, :, 3] == 0, result[:, :, 3] == 1
    signal = np.dstack([error, event, early, late])
    targets = np.column_stack([missing, missing[:, 3]])
    both, known_nominal = case["both"], case["known_nominal"]
    left, right = np.array(case["partners"]).T
    moments = np.column_stack([
        signal[:, absent].mean(axis=1),
        np.nanmean(np.where(targets[~absent], signal[:, ~absent], np.nan), axis=1),
        (error[:, absent]**2).mean(axis=1),
        (error[:, both, 0] * event[:, both]).mean(axis=1),
        (error[:, known_nominal, 1] * early[:, known_nominal]).mean(axis=1),
        (event[:, left] * late[:, right]).mean(axis=1),
        (error[:, left, 0] * error[:, right, 1]).mean(axis=1),
    ])
    batches = moments.reshape(12, 30, -1).mean(axis=1)
    mcse = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), case["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - case["expected"]) / mcse, 4.)


def test_mixed_jomo_matches_saved_predictive_moments():
    _compare(EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_mixed_jomo_matches_live_predictive_moments():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True)
    _compare(json.loads(result.stdout))


def test_mixed_jomo_with_random_slope_and_interleaved_nonconsecutive_labels():
    cluster = np.repeat([10, 40, 70, 130], 8)
    x = np.tile(np.linspace(-1, 1, 8), 4)
    rng = np.random.default_rng(25)
    y = np.column_stack([np.where(x < 0, 42, -5), rng.normal(x)])
    y[::3, 0] = np.nan
    y[1::4, 1] = np.nan
    inputs = np.column_stack([cluster, np.ones(len(x)), x])
    settings = TwoLevelNominalOptions(burn_in=18, thin=3, intercept=False, latent_bounds=None)
    result = impute_two_level_mixed_jomo(y, inputs, [-2, 2, 2], category_levels={0: [42, -5]},
                                         options=settings, m=3, seed=91)
    assert result.shape == (3, len(x), 2) and np.isfinite(result).all()
    assert np.isin(result[:, :, 0], [42, -5]).all()
    for column in (0, 1):
        known = np.isfinite(y[:, column])
        np.testing.assert_array_equal(result[:, known, column], np.broadcast_to(y[known, column], (3, known.sum())))
    with pytest.raises(ValueError, match="observed categories must cover"):
        impute_two_level_mixed_jomo(y, inputs, [-2, 2, 2], category_levels={0: [42, 0]}, options=settings)
