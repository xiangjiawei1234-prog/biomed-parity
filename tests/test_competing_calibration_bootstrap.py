import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.competing_calibration_bootstrap import bootstrap_competing_risk_calibration


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "competing_calibration_bootstrap"
OPTIONS = {row["id"]: row for row in json.loads((REFERENCE / "cases.json").read_text())}
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())["cases"]


def _compare(case):
    options = {k: v for k, v in OPTIONS[case["id"]].items() if k not in ("id", "seed", "short_high_risk")}
    fit = bootstrap_competing_risk_calibration(case["time"], case["status"], case["risks"],
                                             bootstrap_indices=case["bootstrap_indices"], **options)
    expected = case["expected"]
    for name in ("predicted", "observed", "observations"):
        np.testing.assert_allclose(getattr(fit.point, name), np.asarray(expected[name], dtype=float), atol=4e-14, rtol=0)
    for name in ("draws", "valid_counts", "standard_error", "pointwise_interval", "simultaneous_interval"):
        np.testing.assert_allclose(getattr(fit, name), np.asarray(expected[name], dtype=float), atol=4e-14, rtol=0)
    assert fit.complete_count == expected["complete_count"]
    assert not np.isfinite(fit.draws[-1]).any()


@pytest.mark.parametrize("case", FIXTURE, ids=lambda case: case["id"])
def test_bootstrap_calibration_against_r_snapshot(case):
    _compare(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_bootstrap_calibration_against_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            text=True, capture_output=True, check=True, timeout=60)
    for case in json.loads(result.stdout)["cases"]:
        _compare(case)


def test_automatic_neighborhoods_replay_seeded_draws():
    case = FIXTURE[1]
    arguments = (case["time"], case["status"], case["risks"], 3.25)
    options = dict(cause=2, method="nne")
    result = bootstrap_competing_risk_calibration(*arguments, seed=12, n_resamples=5, **options)
    indices = np.random.default_rng(12).integers(0, len(case["time"]), (5, len(case["time"])))
    replay = bootstrap_competing_risk_calibration(*arguments, bootstrap_indices=indices, **options)
    assert result.point.bandwidth == replay.point.bandwidth > 0
    np.testing.assert_array_equal(result.draws, replay.draws)
    np.testing.assert_array_equal(result.simultaneous_interval, replay.simultaneous_interval)


def test_fewer_than_two_valid_draws_has_no_interval():
    case = FIXTURE[0]
    result = bootstrap_competing_risk_calibration(case["time"], case["status"], case["risks"], 3.25,
                                             bootstrap_indices=case["bootstrap_indices"][:1])
    assert result.complete_count == 1
    assert np.isnan(result.pointwise_interval).all()
    assert np.isnan(result.simultaneous_interval).all()
