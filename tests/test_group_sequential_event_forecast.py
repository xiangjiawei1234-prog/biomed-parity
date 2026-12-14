import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_event_forecast import InterimEventForecast
from biomed_parity.group_sequential_reassessment import ConditionalPowerRule
from biomed_parity.group_sequential_survival import SurvivalTrial, expected_survival_events

HERE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_reassessment"


def _compare(ref):
    trial = SurvivalTrial(
        control_hazards=[[.08, .04], [.12, .09]], hazard_durations=[4], control_dropout=[.01, .02],
        experimental_dropout=[.015, .005], allocation_ratio=2, accrual_durations=[5, 4, 7],
        accrual_rates=[[10, 3], [9, 5], [15, 8]],
    )
    forecast = InterimEventForecast(
        trial, 7.5, 30, ref["ages"], np.array(ref["arm"], dtype=bool), np.array(ref["strata"]) - 1,
        hazard_ratios=[[1.1, .85], [.55, .7]],
    )
    np.testing.assert_allclose([forecast.expected_events(t) for t in ref["times"]], ref["events"],
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(forecast.analysis_times(ref["targets"], max_time=48), ref["dates"],
                               rtol=0, atol=1e-9)
    rule = ConditionalPowerRule(30, 60, ref["lower"], *ref["upper"], max_factor=1.8, window=(.4, .9))
    decision, time = forecast.reassess(rule, 1.65, max_time=48)
    assert decision.total[0] == pytest.approx(ref["revised"], abs=1e-10)
    assert time == pytest.approx(ref["dates"][-1], abs=1e-9)
    assert forecast.reassess(rule, 3, max_time=48)[1] == 7.5
    with pytest.raises(ValueError, match="exceed"):
        forecast.reassess(rule, 1.65, max_time=16)


def test_interim_event_calendar():
    _compare(json.loads((HERE / "calendar.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_interim_event_calendar_live():
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "calendar.R")], check=True,
                            text=True, capture_output=True, timeout=60)
    _compare(json.loads(result.stdout))


def test_before_and_after_accrual():
    trial = SurvivalTrial(control_hazards=.1, hazard_ratio=.5, control_dropout=.01)
    initial = InterimEventForecast(trial, 0, 0, [], [])
    assert initial.expected_events(18) == pytest.approx(expected_survival_events(trial, 18).total_events)
    closed = InterimEventForecast(trial, 20000, 11, [18000, 16000], [True, False])
    expected = 11 + sum(h/(h+.01) * -np.expm1(-2*(h+.01)) for h in (.05, .1))
    assert closed.expected_events(20002) == pytest.approx(expected)
    with pytest.raises(ValueError, match="observed_events"):
        closed.reassess(ConditionalPowerRule(12, 20, 0, 3, 2), 1, max_time=30000)


@pytest.mark.parametrize("ages,flags,strata", [([8], [True], None), ([1], [0], None), ([1], [True], [1]),
                                                ([-1], [False], None), ([1], [], None)])
def test_risk_set_checks(ages, flags, strata):
    with pytest.raises(ValueError):
        InterimEventForecast(SurvivalTrial(), 7, 1, ages, flags, strata)
