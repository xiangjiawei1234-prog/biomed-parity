import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import norm

from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight
from biomed_parity.maxcombo_sequential import sequential_maxcombo_test
from biomed_parity.maxcombo_test import maxcombo_test


HERE = Path(__file__).resolve().parents[1] / "validation" / "maxcombo_sequential"
CASES = json.loads((HERE / "cases.json").read_text())
RECORDED = {v["id"]: v for v in json.loads((HERE / "expected.json").read_text())["cases"]}
LOGRANK = FlemingHarringtonWeight(0, 0)


def _fit(case):
    options = {k: v for k, v in case.items() if k not in ("id", "public", "weights")}
    weights = [FlemingHarringtonWeight(*powers) for powers in case["weights"]]
    return sequential_maxcombo_test(**options, weights=weights)


def _check(case, reference):
    result = _fit(case)
    for field in ("risk_rows", "observed_events"):
        np.testing.assert_array_equal(getattr(result, field), reference[field])
    for field in ("observed", "expected", "score", "covariance", "correlation", "z", "statistic"):
        expected = np.asarray(reference[field], dtype=object)
        expected[expected == "NA"] = np.nan
        np.testing.assert_allclose(getattr(result, field), expected.astype(float),
                                   atol=2e-13, rtol=0, err_msg=field)
    for field in ("nominal_pvalue", "null_efficacy", "null_futility", "null_continuing", "calibration_efficacy"):
        np.testing.assert_allclose(getattr(result, field), reference[field], atol=3e-5, rtol=0, err_msg=field)
    np.testing.assert_allclose(result.upper_boundaries, np.asarray(reference["upper_boundaries"], dtype=float),
                               atol=2e-4, rtol=0)
    assert result.first_crossing == reference["first_crossing"]
    assert result.stop_reason == reference["stop_reason"]
    invariants = np.cumsum(result.null_efficacy + result.null_futility) + result.null_continuing
    np.testing.assert_allclose(invariants, 1, atol=1e-15, rtol=0)
    if "public" in reference:
        direct = reference["public"]
        np.testing.assert_allclose(result.correlation, direct["correlation"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(result.statistic, direct["statistic"], atol=2e-13, rtol=0)
        np.testing.assert_allclose(result.upper_boundaries, direct["upper"], atol=.015, rtol=0)
        np.testing.assert_allclose(direct["conditional_probability"], case["conditional_alpha"], atol=.0015, rtol=0)
        theoretical = 1 - np.cumprod(1 - np.asarray(case["conditional_alpha"]))
        np.testing.assert_allclose(np.cumsum(result.calibration_efficacy), theoretical, atol=3e-5, rtol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_sequential_observed_r_reference(case):
    _check(case, RECORDED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for live R")
def test_live_sequential_observed_r():
    env = os.environ.copy()
    library = env.get("BIOMED_MAXCOMBO_REFERENCE_LIB")
    if library:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (library, env.get("R_LIBS_USER"))))
    run = subprocess.run(
        ["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
        env=env, timeout=120, capture_output=True, text=True, check=True,
    )
    if not run.stdout.startswith("{"):
        pytest.fail(run.stdout + run.stderr)
    output = json.loads(run.stdout)
    if library:
        assert output["maxcombo"]
    by_id = {row["id"]: row for row in output["cases"]}
    for case in CASES:
        if library and case.get("public"):
            assert "public" in by_id[case["id"]]
        _check(case, by_id[case["id"]])


def test_simultaneous_one_look_matches_single_look_analysis():
    time = [1, 2, 3, 4, 5, 6, 7, 8]
    events = [1, 1, 0, 1, 1, 0, 1, 1]
    group = [0, 1, 1, 0, 1, 0, 0, 1]
    rules = [LOGRANK, lambda s: 2.0]
    individual = maxcombo_test(time, events, group, weights=rules, alpha=.05, alternative="less")
    sequence = sequential_maxcombo_test(
        time, events, group, [0]*len(time), [8], weights=rules, cumulative_alpha=[.05], alternative="less"
    )
    np.testing.assert_allclose(sequence.z[0], individual.z, atol=2e-15, rtol=0)
    np.testing.assert_allclose(sequence.covariance, individual.covariance, atol=2e-15, rtol=0)
    assert sequence.nominal_pvalue[0] == pytest.approx(individual.pvalue, abs=1e-12)
    assert sequence.upper_boundaries[0] == pytest.approx(individual.critical_value, abs=1e-6)


def test_future_entrants_do_not_change_the_first_look():
    case = CASES[0] | {
        "time": [*CASES[0]["time"], 9, 7],
        "event": [*CASES[0]["event"], 0, 0],
        "group": [*CASES[0]["group"], 0, 1],
        "calendar_entry": [*CASES[0]["calendar_entry"], 8, 9],
    }
    early = {
        k: v for k, v in case.items() if k in ("time", "event", "group", "calendar_entry")
    }
    cutoff = case["analysis_times"][0]
    keep = np.asarray(early["calendar_entry"]) <= cutoff
    early = {key: np.asarray(value)[keep] for key, value in early.items()}
    prefix = sequential_maxcombo_test(
        **early, analysis_times=[cutoff], weights=[LOGRANK], conditional_alpha=[case["conditional_alpha"][0]]
    )
    complete = _fit(case)
    assert prefix.statistic[0] == pytest.approx(complete.statistic[0], abs=1e-14)
    assert prefix.upper_boundaries[0] == pytest.approx(complete.upper_boundaries[0], abs=1e-8)
    np.testing.assert_allclose(prefix.covariance, complete.covariance[:1, :1], atol=1e-15, rtol=0)


def test_duplicate_look_has_no_extra_crossing_at_the_same_fixed_boundary():
    result = sequential_maxcombo_test(
        [1, 2, 5, 5, 5, 5], [1, 1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 1], [0]*6, [2.5, 3],
        weights=[LOGRANK], upper_boundaries=[1.3, 1.3],
    )
    np.testing.assert_allclose(result.correlation, np.ones((2, 2)), atol=1e-15, rtol=0)
    np.testing.assert_allclose(result.null_efficacy, [norm.sf(1.3), 0], atol=1e-10, rtol=0)


def test_incompatible_plug_in_covariance_is_reported():
    # Later accrual of only treated subjects lowers the variance at the
    # shared failure age from .25 to .21, invalidating the plug-in overlap.
    with pytest.raises(ValueError, match="not positive semidefinite"):
        sequential_maxcombo_test(
            [1] + [5]*9, [1] + [0]*9, [0, 1, 0, 1, 0, 1, 1, 1, 1, 1], [0]*6 + [3]*4, [2, 6],
            weights=[LOGRANK], cumulative_alpha=[.01, .025],
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "exactly one"),
        ({"conditional_alpha": [.05], "cumulative_alpha": [.05]}, "exactly one"),
        ({"upper_boundaries": [1.3], "lower_boundaries": [1.6]}, "must not exceed"),
        ({"conditional_alpha": [.04], "lower_boundaries": [-1.5], "binding": True}, "binding futility"),
        ({"cumulative_alpha": [.06, .02]}, "nondecreasing"),
        ({"upper_boundaries": [1.25], "active": [[False]]}, "active weight"),
    ],
)
def test_validation_of_monitoring_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        sequential_maxcombo_test(
            [1, 2, 3, 4], [1, 1, 0, 1], [0, 1, 0, 1], [0]*4, [4], weights=[LOGRANK], **kwargs
        )
