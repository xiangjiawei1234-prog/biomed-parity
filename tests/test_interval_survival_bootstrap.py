import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity import interval_bootstrap
from biomed_parity.interval_bootstrap import bootstrap_interval_regression


HERE = Path(__file__).resolve().parents[1] / "validation" / "interval_survival_bootstrap"
CASES = json.loads((HERE / "cases.json").read_text())
EXPECTED = json.loads((HERE / "expected.json").read_text())["results"]
SUMMARY_FIELDS = (
    "standard_error", "pointwise_lower", "pointwise_upper", "simultaneous_lower",
    "simultaneous_upper", "simultaneous_critical_value",
)


def _data(case):
    fixture = json.loads((HERE.parent / case["fixture"] / "expected.json").read_text())
    if "results" in fixture:
        source = fixture["results"][case["case"]]
    else:
        source = next(row for row in fixture["cases"] if row["id"] == case["case"])
    arguments = (source["left"], [np.inf if r is None else r for r in source["right"]], source["design"])
    settings = dict(
        model=case["model"], bounds=case["bounds"], weights=source["weights"], clusters=source.get("clusters"),
        confidence_level=case["confidence_level"], bootstrap_indices=source["bootstrap_indices"],
    )
    return arguments, settings


def _assert_reference(case, reference):
    arguments, settings = _data(case)
    result = bootstrap_interval_regression(
        *arguments, **settings, prediction_times=case["times"],
        prediction_moderators=case["moderators"], prediction_transform=case["transform"],
    )
    survival = result.survival
    np.testing.assert_array_equal(survival.times, case["times"])
    np.testing.assert_array_equal(survival.moderators, case["moderators"])
    assert survival.transform == case["transform"]
    assert survival.confidence_level == case["confidence_level"]
    assert survival.failed_replicates == result.failed_replicates == tuple(reference["failed_replicates"])
    for name in ("estimate", "replicates", *SUMMARY_FIELDS):
        np.testing.assert_allclose(getattr(survival, name), reference[name], atol=8e-6, rtol=0, err_msg=name)
    assert np.all(survival.estimate[..., 0] <= survival.estimate[..., 1])
    assert np.all(survival.simultaneous_lower <= survival.estimate)
    assert np.all(survival.simultaneous_upper >= survival.estimate)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_survival_bootstrap_matches_r_snapshot(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_survival_bootstrap_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
        capture_output=True, text=True, timeout=120, check=True,
    )
    actual = json.loads(run.stdout)["results"]
    for case in CASES:
        _assert_reference(case, actual[case["id"]])


@pytest.mark.parametrize("keep", [0, 1])
def test_survival_bootstrap_keeps_original_grid_with_insufficient_draws(keep):
    arguments, settings = _data(CASES[1])
    settings["bootstrap_indices"] = settings["bootstrap_indices"][-1:] + settings["bootstrap_indices"][:keep]
    times = [4.5, 1.5, 4.5, 0]
    result = bootstrap_interval_regression(*arguments, **settings, prediction_times=times)
    survival = result.survival
    assert survival.failed_replicates == (0,)
    assert survival.replicates.shape == (keep, 1, 4, 2)
    np.testing.assert_array_equal(survival.times, times)
    np.testing.assert_array_equal(survival.moderators, [[0, 0]])
    np.testing.assert_allclose(survival.estimate[0], result.fit.distribution([0, 0]).survival_bounds(times))
    for name in SUMMARY_FIELDS:
        assert np.isnan(getattr(survival, name)).all()


def test_survival_bootstrap_keeps_slope_after_prediction_failure(monkeypatch):
    arguments, settings = _data(CASES[0])
    settings["bootstrap_indices"] = settings["bootstrap_indices"][:3]
    predict = interval_bootstrap._predict_survival
    calls = 0

    def fail_one_draw(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("nonfinite prediction")
        return predict(*args)

    monkeypatch.setattr(interval_bootstrap, "_predict_survival", fail_one_draw)
    result = bootstrap_interval_regression(*arguments, **settings, prediction_times=[2], prediction_moderators=[0, 0])
    assert result.failed_replicates == ()
    assert result.replicates.shape == (3, 2)
    assert result.survival.failed_replicates == (0,)
    assert result.survival.replicates.shape == (2, 1, 1, 2)


def test_survival_bootstrap_collapses_unchanged_draws_to_original_scale():
    arguments, settings = _data(CASES[0])
    settings["bootstrap_indices"] = [list(range(len(arguments[0])))] * 2
    survival = bootstrap_interval_regression(
        *arguments, **settings, prediction_times=[0, 2.25, 7], prediction_transform="arcsin_sqrt",
    ).survival
    assert survival.simultaneous_critical_value == 0
    for name in ("pointwise_lower", "pointwise_upper", "simultaneous_lower", "simultaneous_upper"):
        np.testing.assert_array_equal(getattr(survival, name), survival.estimate)


@pytest.mark.parametrize(
    "invalid, match",
    [
        ({"prediction_moderators": [0, 1]}, "prediction_times is required"),
        ({"prediction_times": []}, "nonempty vector"),
        ({"prediction_times": [0, np.inf]}, "finite nonnegative"),
        ({"prediction_times": [0], "prediction_moderators": [[0]]}, "one value per fitted coefficient"),
        ({"prediction_times": [0], "prediction_moderators": [0, np.nan]}, "finite real numbers"),
        ({"prediction_times": [0], "prediction_transform": "logit"}, "prediction_transform"),
    ],
)
def test_survival_bootstrap_validates_prediction_grid(invalid, match):
    arguments, settings = _data(CASES[0])
    with pytest.raises(ValueError, match=match):
        bootstrap_interval_regression(*arguments, **settings, **invalid)
