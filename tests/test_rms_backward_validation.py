import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.calibration import validate_logistic
from biomed_parity.rms_backward_validation import validate_logistic_backward


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_backward_validation"
SPECS = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
CASES = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _verify(case):
    spec = SPECS[case["id"]]
    options = {key: spec[key] for key in ("rule", "type", "sls", "aics", "force", "emax_limits", "confidence")
               if key in spec}
    options["method"] = spec.get("method", "boot")
    key = "permutation_indices" if options["method"] == "randomization" else "bootstrap_indices"
    options[key] = case["bootstrap_indices"]
    if options["method"] == "crossvalidation":
        options.update(fold_order=case["fold_order"], n_resamples=spec["replicates"])
    result = validate_logistic_backward(case["x"], case["y"], case["terms"],
                                       weights=case.get("weights"),
                                       cluster=case.get("cluster"), weight_type="frequency", **options)
    assert result.term_names == tuple(case["terms"])
    assert result.original_selection.kept_terms == tuple(case["original_kept"])
    np.testing.assert_array_equal(result.bootstrap_kept, case["bootstrap_kept"])
    scores = result.validation
    assert scores.metric_names == tuple(case["metric_names"])
    assert scores.failed_replicates == ()
    np.testing.assert_array_equal(scores.counts, case["scores"]["n"])
    columns = {"original": "index.orig", "training": "training", "test": "test", "optimism": "optimism",
               "corrected": "index.corrected", "lower": "Lower", "upper": "Upper"}
    for field, column in columns.items():
        np.testing.assert_allclose(getattr(scores, field), np.asarray(case["scores"][column], dtype=float),
                                   atol=2e-8, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_backward_validation_against_recorded_r(case):
    _verify(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_backward_validation_against_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=30,
    )
    for case in json.loads(result.stdout)["cases"]:
        _verify(case)


def test_all_retained_matches_ordinary_validation_and_preserves_failed_indices():
    case = CASES[0]
    bad_draw = [0] * len(case["y"])
    draws = [bad_draw, *case["bootstrap_indices"][:4]]
    ordinary = validate_logistic(case["x"], case["y"], bootstrap_indices=draws)
    selected = validate_logistic_backward(case["x"], case["y"], case["terms"],
                                          aics=-1e9, bootstrap_indices=draws)
    assert ordinary.failed_replicates == selected.validation.failed_replicates == (0,)
    np.testing.assert_array_equal(selected.bootstrap_kept, np.ones((4, len(case["terms"])), dtype=bool))
    for attr in ("original", "training", "test", "optimism", "corrected", "lower", "upper", "counts"):
        np.testing.assert_allclose(getattr(ordinary, attr), getattr(selected.validation, attr), atol=2e-13, rtol=0)


def test_all_null_draws_contribute_only_defined_metrics():
    case = CASES[1]
    result = validate_logistic_backward(case["x"], case["y"], case["terms"], aics=1e9,
                                        bootstrap_indices=case["bootstrap_indices"][:3], confidence=None)
    assert result.original_selection.kept_terms == ()
    assert not result.bootstrap_kept.any()
    scores = result.validation
    undefined = [scores.metric_names.index(name) for name in ("Intercept", "Slope", "Emax")]
    for field in ("training", "test", "optimism", "corrected"):
        assert np.isnan(getattr(scores, field)[undefined]).all()
    np.testing.assert_array_equal(scores.counts, [3, 3, 0, 0, 0, 3, 3, 3, 3, 3, 3])
    assert scores.failed_replicates == ()


@pytest.mark.parametrize("weight_type", ["case", "frequency"])
def test_weighted_cluster_draws_use_whole_units(weight_type):
    case = next(c for c in CASES if c["id"] == "clustered_weighted")
    cluster = np.asarray(case["cluster"])
    w = np.asarray(case["weights"], dtype=float)
    if weight_type == "case":
        w = w * .75
    options = dict(cluster=cluster, weights=w, seed=839, n_resamples=6, weight_type=weight_type)
    ordinary = validate_logistic(case["x"], case["y"], **options)
    selected = validate_logistic_backward(case["x"], case["y"], case["terms"], aics=-1e9, **options)
    for key in ("original", "training", "test", "corrected", "lower", "upper"):
        np.testing.assert_allclose(getattr(ordinary, key), getattr(selected.validation, key), atol=1e-12, rtol=0)
    assert not ordinary.failed_replicates
    with pytest.raises(ValueError, match="integer counts"):
        validate_logistic(case["x"], case["y"], weights=w + .1, weight_type="frequency")
    with pytest.raises(ValueError, match="two clusters"):
        validate_logistic(case["x"], case["y"], cluster=np.ones_like(w))


def _check_offsets(case):
    args = (case["x"], case["y"])
    options = dict(weights=case["weights"], offset=case["offset"], bootstrap_indices=case["indices"])
    ordinary = validate_logistic(*args, **options)
    backward = validate_logistic_backward(*args, {"age": [0], "aux": [1], "noise": [2]}, **options)
    np.testing.assert_array_equal(backward.bootstrap_kept, case["backward"]["kept"])
    for name, result in (("ordinary", ordinary), ("backward", backward.validation)):
        for field in ("original", "training", "test"):
            np.testing.assert_allclose(getattr(result, field), case[name][field], atol=1e-8, rtol=0)


def test_weighted_offsets():
    _check_offsets(json.loads((REFERENCE / "offset-expected.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_weighted_offsets_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "offset.R")],
                            check=True, text=True, capture_output=True)
    _check_offsets(json.loads(result.stdout))


def test_offset_survives_removal_of_all_terms_and_constant_shift():
    case = json.loads((REFERENCE / "offset-expected.json").read_text())
    args = (case["x"], case["y"], {"age": [0], "aux": [1], "noise": [2]})
    options = dict(weights=case["weights"], bootstrap_indices=case["indices"], aics=1e9)
    result = validate_logistic_backward(*args, offset=case["offset"], **options)
    shifted = validate_logistic_backward(*args, offset=np.asarray(case["offset"]) + 3, **options)
    assert not result.bootstrap_kept.any()
    assert np.all(result.validation.counts == len(case["indices"]))
    np.testing.assert_allclose(result.validation.corrected, shifted.validation.corrected, atol=1e-10, rtol=0)
    with pytest.raises(ValueError, match="offset"):
        validate_logistic_backward(*args, offset=[1, 2], **options)


@pytest.mark.parametrize("method", ["crossvalidation", ".632", "randomization", "boot"])
def test_shared_resampling_without_elimination(method):
    case = CASES[0]
    options = dict(method=method, n_resamples=5 if method == "crossvalidation" else 30, seed=97)
    if method == "boot":
        options["group"] = np.arange(len(case["y"])) % 3
    plain = validate_logistic(case["x"], case["y"], **options)
    selected = validate_logistic_backward(case["x"], case["y"], case["terms"], aics=-1e9, **options)
    assert selected.bootstrap_kept.all()
    np.testing.assert_allclose(plain.corrected, selected.validation.corrected, atol=1e-9)


def test_permutation_keeps_forced_term():
    case = next(c for c in CASES if c["id"] == "permuted")
    selected = validate_logistic_backward(case["x"], case["y"], case["terms"], method="randomization",
                                          type="individual", force=["noise"],
                                          permutation_indices=case["bootstrap_indices"])
    assert selected.bootstrap_kept[:, selected.term_names.index("noise")].all()


def test_stratified_draws_keep_singletons_and_interleaved_positions():
    from biomed_parity.calibration import _validation_resamples

    group = np.array(["b", "a", "b", "c", "a", "b"])
    draws = np.array(list(_validation_resamples(len(group), None, None, 12, 442, group)))
    np.testing.assert_array_equal(group[draws], np.tile(group, (12, 1)))
    assert np.unique(draws[:, 0]).size > 1
    assert np.all(draws[:, 3] == 3)


@pytest.mark.parametrize("options", [
    dict(method="crossvalidation", n_resamples=1),
    dict(method="crossvalidation", n_resamples=4, fold_order=[0] * 112),
    dict(method=".632", bootstrap_indices=[list(range(112))]),
    dict(method="randomization", permutation_indices=[[1] * 112]),
    dict(method="crossvalidation", cluster=[1, 2] * 56, n_resamples=4),
    dict(group=[1, 2] * 56, cluster=[1, 2] * 56),
    dict(group=[1, 2] * 56, bootstrap_indices=[[0] * 112]),
    dict(method="unknown"),
])
def test_invalid_validation_plan(options):
    with pytest.raises(ValueError):
        validate_logistic(CASES[0]["x"], CASES[0]["y"], **options)
