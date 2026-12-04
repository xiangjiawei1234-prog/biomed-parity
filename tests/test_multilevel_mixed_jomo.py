import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.chained_imputation import MixedImputationBlock, mice_impute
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


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_reference_mice_completes_a_mixed_block_with_original_factor_levels():
    subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "chain.R"), str(REFERENCE / "expected.json")],
                   check=True, capture_output=True, text=True)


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


def test_mixed_block_visits_jointly_and_preserves_string_labels():
    raw = np.empty((len(EXPECTED["cluster"]), 7), dtype=object)
    raw[:, :2] = np.column_stack([EXPECTED["cluster"], EXPECTED["predictor"]])
    for column, name in enumerate(("marker_a", "marker_b", "binary", "nominal"), 2):
        raw[:, column] = EXPECTED["outcomes"][name]
    raw[:, 6] = None
    levels = {4: EXPECTED["categories"]["binary"], 5: EXPECTED["categories"]["nominal"]}
    block = MixedImputationBlock([2, 3, 4, 5], [-2, 1, 0, 0, 0, 0, 0],
                                 TwoLevelNominalOptions(burn_in=25, thin=2))

    def score(current):
        return current[:, 2].astype(float) + (current[:, 4] == "event")

    result = mice_impute(raw, methods=[None] * 6 + [score], category_levels=levels,
                         mixed_blocks={"outcomes": block}, visit_sequence=["outcomes", 6],
                         m=2, iterations=2, seed=62)
    assert result.factor_labels == {j: tuple(labels) for j, labels in levels.items()}
    for completed in result.completed:
        np.testing.assert_allclose(completed[:, 6].astype(float), score(completed))
        for column, labels in levels.items():
            assert np.isin(completed[:, column], labels).all()
            known = np.isin(raw[:, column], labels)
            np.testing.assert_array_equal(completed[known, column], raw[known, column])


def test_mixed_block_masks_hold_out_one_observation_without_leakage():
    rng = np.random.default_rng(17)
    cluster = np.repeat([10, 40, 70], 12)
    x = np.tile(np.linspace(-1, 1, 12), 3)
    design = np.column_stack([cluster, x])
    y = np.column_stack([rng.normal(x), x > -.1])
    y[1, :] = np.nan
    target = np.zeros(y.shape, dtype=bool)
    target[7, 0] = True
    observed = np.isfinite(y) & ~target
    options = TwoLevelNominalOptions(burn_in=22, thin=2)
    settings = dict(category_levels={1: [0, 1]}, options=options, m=2, seed=92, where=target)
    draws = impute_two_level_mixed_jomo(y, design, [-2, 1], **settings, observed=observed)
    altered = y.copy()
    altered[7, 0] = 1e6
    comparison = impute_two_level_mixed_jomo(altered, design, [-2, 1], **settings, observed=observed)
    np.testing.assert_array_equal(draws, comparison)
    assert np.isnan(draws[:, 1, :]).all()
    with pytest.raises(ValueError, match="targets must be excluded"):
        impute_two_level_mixed_jomo(y, design, [-2, 1], **settings)
