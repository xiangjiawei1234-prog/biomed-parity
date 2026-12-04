import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.jomo_cluster_responses import impute_jomo_cluster_responses
from biomed_parity.multilevel_mixed_jomo import TwoLevelMixedJomoOptions


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "multilevel_jomo_cluster_response"
COMMON = json.loads((REFERENCE / "expected.json").read_text())


def _compare(reference, *, legacy=False):
    event = {"event": 0., "control": 1., None: np.nan}
    site_class = {"A": 0., "B": 1., "baseline": 2., None: np.nan}
    y1 = np.asarray([reference["level1"]["marker"], [event[v] for v in reference["level1"]["event"]]], dtype=float).T
    y2 = np.asarray([reference["level2"]["site_score"], [site_class[v] for v in reference["level2"]["site_class"]]], dtype=float).T
    cluster = np.asarray(reference["cluster"])
    x1 = np.column_stack((np.ones(len(y1)), reference["x"]))
    x2 = np.column_stack((np.ones(len(y2)), reference["site_x"]))
    options = TwoLevelMixedJomoOptions(burn_in=3000, thin=32, residual_covariance=reference.get("method", "common"),
                                      residual_missing_pattern="jomo-2.7-6" if legacy else "cluster")
    result = impute_jomo_cluster_responses(y1, y2, cluster, fixed=x1, cluster_fixed=x2,
                                           category_levels={1: [0, 1]}, cluster_category_levels={1: [0, 1, 2]},
                                           options=options, m=360, seed=9255)
    missing1, missing2 = np.isnan(y1), np.isnan(y2)
    np.testing.assert_array_equal(result.level1[:, ~missing1], np.broadcast_to(y1[~missing1], (360, (~missing1).sum())))
    np.testing.assert_array_equal(result.level2[:, ~missing2], np.broadcast_to(y2[~missing2], (360, (~missing2).sum())))
    assert np.isfinite(result.level1).all() and np.isfinite(result.level2).all()
    np.testing.assert_array_equal(result.cluster_ids, np.unique(cluster))
    marker = result.level1[:, :, 0] - np.asarray(reference["fixed1"])
    site_score = result.level2[:, :, 0] - np.asarray(reference["fixed2"])
    event = result.level1[:, :, 1] == 0
    site_a, site_b = result.level2[:, :, 1] == 0, result.level2[:, :, 1] == 1
    assert np.isin(result.level2[:, :, 1], [0, 1, 2]).all()
    avg_marker = np.column_stack([marker[:, cluster == group].mean(axis=1) for group in result.cluster_ids])
    co1, co2, joint = (np.asarray(reference[k]) for k in ("cross_observed", "cross_marker", "missing_joint"))
    observed_marker = np.asarray(reference["site_row_signal"])[co2]
    moments = np.column_stack((
        marker[:, missing1[:, 0]].mean(axis=1), (marker[:, missing1[:, 0]] ** 2).mean(axis=1),
        event[:, missing1[:, 1]].mean(axis=1), site_score[:, missing2[:, 0]].mean(axis=1),
        (site_score[:, missing2[:, 0]] ** 2).mean(axis=1), site_a[:, missing2[:, 1]].mean(axis=1),
        site_b[:, missing2[:, 1]].mean(axis=1), (avg_marker[:, co1] * site_score[:, co1]).mean(axis=1),
        (observed_marker * site_score[:, co2]).mean(axis=1), (avg_marker[:, joint] * site_score[:, joint]).mean(axis=1),
        (avg_marker[:, joint] * site_a[:, joint]).mean(axis=1),
    ))
    if "high" in reference:
        high, anchor = (np.asarray(reference[k]) for k in ("high", "anchor"))
        moments = np.column_stack((moments, (marker[:, high & anchor] ** 2).mean(axis=1),
                                    (marker[:, ~high & anchor] ** 2).mean(axis=1)))
    batches = moments.reshape(12, -1, moments.shape[1]).mean(axis=1)
    mcse = np.hypot(batches.std(axis=0, ddof=1) / np.sqrt(len(batches)), reference["mcse"])
    np.testing.assert_array_less(abs(moments.mean(axis=0) - reference["expected"]) / mcse, 4.)


def test_jomo_cluster_responses_match_saved_predictive_moments():
    _compare(COMMON)


@pytest.mark.parametrize("method", ["fixed", "random"])
@pytest.mark.parametrize("legacy", [False, True], ids=["cluster-cache", "cran-cache"])
def test_jomo_cluster_responses_match_heterogeneous_moments(method, legacy):
    reference = COMMON | json.loads((REFERENCE / f"expected-{method}.json").read_text())
    if legacy:
        reference |= json.loads((REFERENCE / f"expected-cran-{method}.json").read_text())
    _compare(reference, legacy=legacy)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_jomo_cluster_responses_match_live_predictive_moments():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True, capture_output=True,
                            text=True)
    _compare(json.loads(result.stdout))


@pytest.mark.parametrize("legacy", [False, True], ids=["cluster-cache", "cran-cache"])
@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_jomo_cluster_responses_match_live_heterogeneous_moments(legacy):
    library = os.environ.get("BIOMED_JOMO_CLUSTER_CACHE_LIB")
    r_libraries = os.environ.get("R_LIBS_USER", "")
    if not legacy:
        if not library:
            pytest.skip("set BIOMED_JOMO_CLUSTER_CACHE_LIB")
        r_libraries = os.pathsep.join(filter(None, (library, r_libraries)))
    for method in ("fixed", "random"):
        result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), method], capture_output=True,
                                text=True, env=dict(os.environ, R_LIBS_USER=r_libraries))
        if result.returncode:
            pytest.fail(result.stderr, pytrace=False)
        _compare(COMMON | json.loads(result.stdout), legacy=legacy)


@pytest.mark.parametrize("covariance", ["common", "fixed", "random"])
def test_jomo_cluster_responses_preserve_explicit_id_order_and_support_random_slopes(covariance):
    cluster = np.repeat(["s2", "s1", "s3", "s4", "s5"], 8)
    x = np.tile(np.linspace(-1, 1, 8), 5)
    design = np.column_stack([np.ones(len(x)), x])
    rng = np.random.default_rng(8)
    y1 = rng.normal(x)[:, None]
    y2 = np.array([[.5], [np.nan], [.7], [1.2], [.3]])
    y1[::4, 0] = np.nan
    ids = ["s3", "s2", "s4", "s1", "s5"]
    options = TwoLevelMixedJomoOptions(residual_covariance=covariance, burn_in=30, thin=3)
    result = impute_jomo_cluster_responses(y1, y2, cluster, cluster_ids=ids, fixed=design, random=design,
                                           cluster_coefficient_update="conditional", options=options, m=2, seed=48)
    np.testing.assert_array_equal(result.cluster_ids, ids)
    assert np.isfinite(result.level1).all() and np.isfinite(result.level2).all()
    np.testing.assert_array_equal(result.level2[:, np.isfinite(y2)], np.broadcast_to(y2[np.isfinite(y2)], (2, 4)))
    with pytest.raises(ValueError, match="cluster_ids must match"):
        impute_jomo_cluster_responses(y1, y2, cluster, cluster_ids=["s3", "s2", "s4", "s1", "s1"], m=1)
