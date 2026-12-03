import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_survival import (
    SurvivalTrial, group_sequential_survival_design, integer_survival_design,
)


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_survival_integer"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["results"]


def _check(case, reference):
    trial = SurvivalTrial(
        control_hazards=case["hazard"], hazard_ratio=case["hr"], allocation_ratio=case["ratio"],
        accrual_durations=case["durations"], accrual_rates=case["rates"],
    )
    source = group_sequential_survival_design(
        case["fractions"], trial=trial, final_time=case["final"], minimum_followup=case["followup"], beta=case["beta"],
        test_type=case["test_type"], spending=case["spending"], parameter=-3 if case["spending"] == "hsd" else None,
        futility_parameter=-2, astar=case.get("astar"),
    )
    rounded = integer_survival_design(source, round_up_final=case["ceil"], enrollment_multiple=case.get("multiple"))
    np.testing.assert_array_equal(rounded.event_targets, reference["targets"])
    assert rounded.event_targets.dtype.kind == "i"
    np.testing.assert_allclose(rounded.counts.total_enrollment, reference["enrollment"], atol=5e-6, rtol=0)
    np.testing.assert_allclose(rounded.counts.total_events, reference["events"], atol=5e-6, rtol=0)
    np.testing.assert_allclose(rounded.analysis_times, reference["times"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(rounded.upper_boundaries, reference["upper"], atol=2e-6, rtol=0)
    if reference["lower"] is not None:
        np.testing.assert_allclose(rounded.lower_boundaries, reference["lower"], atol=2e-6, rtol=0)
    assert rounded.alternative_effect == pytest.approx(reference["effect"], rel=0, abs=3e-7)
    assert rounded.power == pytest.approx(reference["power"], rel=0, abs=3e-7)
    np.testing.assert_array_equal(source.information_fractions, case["fractions"])
    if not case["ceil"]:
        assert integer_survival_design(source).event_targets[-1] == rounded.event_targets[-1] + 1


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_integer_survival_schedule_matches_r_snapshot(case):
    _check(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_integer_survival_schedule_matches_live_r():
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")], text=True)
    ref = json.loads(output)["results"]
    for case in CASES:
        _check(case, ref[case["id"]])
