import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.interval_bootstrap import bootstrap_interval_regression


HERE = Path(__file__).resolve().parents[1] / "validation" / "interval_cluster_bootstrap"
CASES = json.loads((HERE / "cases.json").read_text())
EXPECTED = json.loads((HERE / "expected.json").read_text())["results"]


def _data(case, reference):
    arguments = (reference["left"], [np.inf if r is None else r for r in reference["right"]], reference["design"])
    settings = dict(
        model=case["model"], bounds=case.get("bounds", (False, True)), weights=reference["weights"],
        clusters=reference["clusters"], confidence_level=case.get("confidence_level", 0.95),
    )
    return arguments, settings


def _assert_reference(case, expected):
    arguments, settings = _data(case, expected)
    result = bootstrap_interval_regression(*arguments, **settings, bootstrap_indices=expected["bootstrap_indices"])
    assert result.cluster_levels == tuple(expected["cluster_levels"])
    assert result.failed_replicates == tuple(expected["failed_replicates"])
    np.testing.assert_allclose(result.fit.coefficients, expected["coefficients"], atol=8e-6, rtol=0)
    for field in ("replicates", "covariance", "standard_error", "z", "pvalue", "lower", "upper"):
        np.testing.assert_allclose(getattr(result, field), expected[field], atol=8e-6, rtol=0, err_msg=field)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_cluster_bootstrap_matches_r_snapshot(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_cluster_bootstrap_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
        capture_output=True, text=True, timeout=120, check=True,
    )
    actual = json.loads(run.stdout)["results"]
    for case in CASES:
        _assert_reference(case, actual[case["id"]])


def test_cluster_bootstrap_seed_matches_uniform_fixed_groups():
    case = CASES[1]
    reference = EXPECTED[case["id"]]
    arguments, settings = _data(case, reference)
    active = sorted(set(np.asarray(reference["clusters"])[np.asarray(reference["weights"]) > 0]))
    ids = [reference["cluster_levels"].index(group) for group in active]
    n, seed = len(ids), 93
    rng = np.random.default_rng(seed)
    plan = [np.repeat(ids, rng.multinomial(n, np.full(n, 1 / n))) for _ in range(3)]
    sampled = bootstrap_interval_regression(*arguments, **settings, n_resamples=3, seed=seed)
    fixed = bootstrap_interval_regression(*arguments, **settings, bootstrap_indices=plan)
    assert sampled.failed_replicates == fixed.failed_replicates
    np.testing.assert_array_equal(sampled.replicates, fixed.replicates)


def test_cluster_bootstrap_rejects_ineligible_groups_and_invalid_plan_width():
    case = CASES[1]
    reference = EXPECTED[case["id"]]
    arguments, settings = _data(case, reference)
    with pytest.raises(ValueError, match="at least two positive-weight clusters"):
        bootstrap_interval_regression(*arguments, **(settings | {"clusters": ["only"] * len(arguments[0])}),
                                      n_resamples=2, seed=4)
    with pytest.raises(ValueError, match="one column per positive-weight cluster"):
        bootstrap_interval_regression(*arguments, **settings, bootstrap_indices=[[1, 2]])
    plan = reference["bootstrap_indices"][0].copy()
    plan[0] = 0
    with pytest.raises(ValueError, match="cannot select zero-weight clusters"):
        bootstrap_interval_regression(*arguments, **settings, bootstrap_indices=[plan])
