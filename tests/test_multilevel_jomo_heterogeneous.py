import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.chained_imputation import MixedImputationBlock, mice_impute
from biomed_parity.multilevel_mixed_jomo import TwoLevelMixedJomoOptions, impute_two_level_mixed_jomo


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_jomo_heterogeneous"
INPUT = json.loads((REFERENCE / "expected.json").read_text())


def _compare(case, method, *, legacy=False):
    y = case["y"]
    event = {"event": 0, "reference": 1, None: np.nan}
    data = np.asarray([y["marker_a"], y["marker_b"], [event[value] for value in y["event"]]], dtype=float).T
    x = np.column_stack([case["cluster"], case["x"]])
    draws = impute_two_level_mixed_jomo(
        data, x, [-2, 1], category_levels={2: [0, 1]},
        options=TwoLevelMixedJomoOptions(residual_covariance=method, burn_in=2400, thin=32,
                                       residual_missing_pattern="jomo-2.7-6" if legacy else "cluster"),
        m=288, seed=146,
    )
    known = np.isfinite(data)
    np.testing.assert_array_equal(draws[:, known], np.broadcast_to(data[known], (len(draws), known.sum())))
    continuous = draws[:, :, :2] - np.asarray(case["fixed"])
    signal = np.dstack((continuous, draws[:, :, 2] == 0))
    high = np.asarray(case["high"])
    anchor = np.asarray(case["anchor"])

    def summarize(mask):
        wanted = mask & anchor
        matched = mask & ~known[:, 0] & known[:, 2]
        return np.column_stack((signal[:, wanted].mean(axis=1), (continuous[:, wanted] ** 2).mean(axis=1),
                                (continuous[:, wanted, 0] * continuous[:, wanted, 1]).mean(axis=1),
                                (continuous[:, matched, 0] * signal[:, matched, 2]).mean(axis=1)))

    moments = np.column_stack((summarize(~high), summarize(high)))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    reference = case[f"{method}_covariance"]
    error = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), reference["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - reference["expected"]) / error, 4.)


@pytest.mark.parametrize("method", ["fixed", "random"])
@pytest.mark.parametrize("legacy", [False, True], ids=["cluster-cache", "cran-cache"])
def test_heterogeneous_jomo_matches_saved_predictive_moments(method, legacy):
    case = INPUT if legacy else INPUT | json.loads((REFERENCE / "expected-cluster-cache.json").read_text())
    _compare(case, method, legacy=legacy)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_heterogeneous_jomo_matches_live_predictive_moments():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True)
    reference = json.loads(result.stdout)
    for method in ("fixed", "random"):
        _compare(reference, method, legacy=True)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1" or not os.environ.get("BIOMED_JOMO_CLUSTER_CACHE_LIB"),
                    reason="set BIOMED_R_PARITY=1 and BIOMED_JOMO_CLUSTER_CACHE_LIB")
def test_heterogeneous_jomo_matches_live_r_with_the_cluster_cache_fix():
    library = os.environ["BIOMED_JOMO_CLUSTER_CACHE_LIB"]
    r_libraries = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), "--moments-only"],
                            capture_output=True, text=True, env=dict(os.environ, R_LIBS_USER=r_libraries))
    if result.returncode:
        pytest.fail(result.stderr, pytrace=False)
    case = INPUT | json.loads(result.stdout)
    for method in ("fixed", "random"):
        _compare(case, method)


@pytest.mark.parametrize("method", ["common", "fixed", "random"])
def test_jomo_continuous_models_match_cluster_cache_reference(method):
    reference = json.loads((REFERENCE / "expected-continuous.json").read_text())[f"{method}_covariance"]
    y = np.asarray([INPUT["y"]["marker_a"], INPUT["y"]["marker_b"]], dtype=float).T
    x = np.column_stack((INPUT["cluster"], INPUT["x"]))
    options = TwoLevelMixedJomoOptions(residual_covariance=method, burn_in=1800, thin=24)
    result = impute_two_level_mixed_jomo(y, x, [-2, 1], category_levels={}, options=options, m=288, seed=432)
    high, anchor = np.asarray(INPUT["high"]), np.asarray(INPUT["anchor"])
    centered = result - np.asarray(INPUT["fixed"])
    moments = []
    for mask in (~high, high):
        values = centered[:, mask & anchor]
        moments += [values.mean(axis=1), (values ** 2).mean(axis=1), (values[:, :, 0] * values[:, :, 1]).mean(axis=1)]
    moments = np.column_stack(moments)
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    error = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), reference["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - reference["expected"]) / error, 4.)


def test_heterogeneous_jomo_predicts_unseen_clusters_with_a_random_residual_prior():
    rng = np.random.default_rng(7)
    cluster = np.repeat([3, 6, 7, 10], 15)
    x = np.tile(np.linspace(-1, 1, 15), 4)
    y = np.column_stack([rng.normal(x), rng.normal(-x) > 0])
    y[cluster == 7] = np.nan
    y[3::8, 0] = np.nan
    predictors = np.column_stack([cluster, x])
    levels = {1: [0, 1]}
    random = TwoLevelMixedJomoOptions(residual_covariance="random", residual_df_start=6,
                                      residual_df_prior=4, residual_prior_scale=[[2., .4], [.4, 1.]],
                                      burn_in=50, thin=5)
    block = MixedImputationBlock([2, 3], [-2, 1, 0, 0], random)
    completed = mice_impute(np.column_stack([predictors, y]), mixed_blocks={"joint": block},
                           category_levels={3: levels[1]}, iterations=1, m=3, seed=985).completed[:, :, 2:]
    assert np.isfinite(completed).all()
    assert np.isin(completed[:, cluster == 7, 1], (0, 1)).all()
    known = np.isfinite(y)
    np.testing.assert_array_equal(completed[:, known], np.broadcast_to(y[known], (3, known.sum())))
    with pytest.raises(ValueError, match="requires eligible observations in each target cluster"):
        fixed = TwoLevelMixedJomoOptions(residual_covariance="fixed", burn_in=2, thin=1)
        impute_two_level_mixed_jomo(y, predictors, [-2, 1], category_levels=levels, options=fixed, seed=985)
