import json
import os
from contextlib import nullcontext
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.roc_point_test import ROCPointSmoothing, bootstrap_roc_point_test


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "roc_point_test"
INPUT = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())
CASES = INPUT["cases"]


def _check(case, reference):
    data = INPUT["datasets"][case["dataset"]]
    paired = case.get("paired", False)
    smoothing = {}
    for i in (1, 2):
        field = f"smoothing_{i}"
        if field in case:
            smoothing[field] = ROCPointSmoothing(**case[field])
    omitted = reference["omitted_resamples"]
    context = pytest.warns(RuntimeWarning, match=f"{omitted} bootstrap draws") if omitted else nullcontext()
    with context:
        result = bootstrap_roc_point_test(
            data["labels_1"], data["scores_1"],
            data["scores_1"] if case.get("same_scores") else data["scores_2"],
            labels_2=None if paired else data["labels_2"], paired=paired,
            direction_1=case.get("direction_1", "<"), direction_2=case.get("direction_2", "<"),
            specificity=case.get("specificity"), sensitivity=case.get("sensitivity"),
            percent=case.get("percent", False), alternative=case.get("alternative", "two.sided"),
            stratified=case.get("stratified", True), bootstrap_indices_1=reference["bootstrap_indices_1"],
            bootstrap_indices_2=reference["bootstrap_indices_2"], **smoothing,
        )
    assert result.fixed_rate == ("specificity" if "specificity" in case else "sensitivity")
    assert result.value == case[result.fixed_rate]
    assert result.n_resamples == reference["n_resamples"]
    assert result.omitted_resamples == omitted
    scale = 100 if case.get("percent") else 1
    for field in ("estimate_1", "estimate_2", "difference", "standard_error", "auc_1", "auc_2",
                  "statistic", "p_value"):
        expected = np.nan if reference[field] is None else reference[field]
        unit = 1 if field in ("statistic", "p_value") else scale
        np.testing.assert_allclose(
            getattr(result, field) / unit, expected / unit, atol=4e-11, rtol=2e-10, err_msg=field,
        )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_point_comparison_matches_r_snapshot(case):
    _check(case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_point_comparison_matches_live_r():
    completed = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    results = json.loads(completed.stdout)["results"]
    for case in CASES:
        _check(case, results[case["id"]])


def test_independent_missing_draws_are_dropped_pairwise():
    labels = [0, 0, 1, 1]
    first = [[0, 1, 2, 3], [0, 0, 1, 1], [0, 1, 2, 3]]
    second = [[0, 1, 2, 3], [0, 1, 2, 3], [2, 3, 2, 3]]
    with pytest.warns(RuntimeWarning, match="2 bootstrap draws"):
        result = bootstrap_roc_point_test(
            labels, [0.2, 0.5, 0.4, 0.8], [0.6, 0.8, 0.5, 0.7],
            paired=False, specificity=0.5, stratified=False,
            bootstrap_indices_1=first, bootstrap_indices_2=second,
        )
    assert result.n_resamples == 3
    assert result.omitted_resamples == 2
    assert np.isnan(result.standard_error)
    assert np.isnan(result.p_value)


def test_zero_variance_with_nonzero_observed_difference():
    result = bootstrap_roc_point_test(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [0.8, 0.9, 0.1, 0.2],
        specificity=0.5, n_resamples=6, random_state=718, alternative="greater",
    )
    assert result.estimate_1 == 1
    assert result.estimate_2 == 0
    assert result.standard_error == 0
    assert result.statistic == np.inf
    assert result.p_value == 0


def test_ordinary_and_stratified_drawing_and_validation():
    data = INPUT["datasets"]["unequal"]
    independent = dict(labels_2=data["labels_2"], sensitivity=0.75, random_state=9, n_resamples=17)
    args = (data["labels_1"], data["scores_1"], data["scores_2"])
    result = bootstrap_roc_point_test(*args, **independent)
    assert result == bootstrap_roc_point_test(*args, **independent)
    assert result.n_resamples == 17
    with pytest.raises(ValueError, match="identical labels"):
        bootstrap_roc_point_test(*args, **independent, paired=True)
    with pytest.raises(ValueError, match="exactly one"):
        bootstrap_roc_point_test(*args, **independent, specificity=0.8)
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        bootstrap_roc_point_test(*args, **(independent | {"sensitivity": 90}))
