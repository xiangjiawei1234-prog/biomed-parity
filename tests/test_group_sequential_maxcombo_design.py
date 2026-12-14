import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import ndtri

from biomed_parity.group_sequential_maxcombo import maxcombo_information, maxcombo_power
from biomed_parity.group_sequential_maxcombo_design import maxcombo_design
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import FlemingHarringtonWeight


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_maxcombo_design"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = {row["id"]: row for row in json.loads((FIXTURES / "expected.json").read_text())["cases"]}
TRIAL_FIELDS = (
    "control_hazards", "hazard_durations", "control_dropout", "experimental_dropout",
    "accrual_rates", "accrual_durations", "allocation_ratio",
)


def _design(case):
    trial = SurvivalTrial(**{field: case[field] for field in TRIAL_FIELDS if field in case})
    weights = [FlemingHarringtonWeight(*powers) for powers in case["weights"]]
    return maxcombo_design(
        trial, weights, analysis_times=case["analysis_times"], hazard_ratios=case["hazard_ratios"],
        active=case["active"], upper_boundaries=case["upper"],
        lower_boundaries=np.asarray(case["lower"], dtype=float), spending=case.get("spending", "hsd"),
        binding=case.get("binding", False), convention=case["convention"], beta=case["beta"],
        enrollment_multiple=case.get("enrollment_multiple"),
    )


def _check_case(case, expected):
    result = _design(case)
    baseline = expected["information"]
    operating = result.operating_characteristics
    reference_operating = expected["operating_characteristics"]
    assert result.target_power == expected["target_power"]
    if "integer" in expected:
        assert result.planned_enrollment == expected["integer"]["enrollment"]
        assert result.power >= result.target_power > expected["integer"]["previous_power"]
    else:
        assert result.power == pytest.approx(result.target_power, abs=8e-6)
    assert result.accrual_multiplier == pytest.approx(expected["multiplier"], rel=3e-4)
    assert result.sample_size == pytest.approx(baseline["n"][-1], rel=3e-4)

    np.testing.assert_allclose(result.trial.accrual_rates, expected["accrual_rates"], rtol=3e-4, atol=1e-10)
    np.testing.assert_allclose(result.event_targets, baseline["event"], rtol=3e-4, atol=1e-10)
    np.testing.assert_allclose(result.information.analysis_times, baseline["time"], rtol=0, atol=1e-12)
    for field in ("mean_score", "covariance", "null_covariance", "information", "null_information"):
        np.testing.assert_allclose(getattr(result.information, field), baseline[field], rtol=3e-4, atol=1e-9)
    np.testing.assert_allclose(operating.upper_boundaries, reference_operating["upper_boundaries"], atol=3e-4)
    np.testing.assert_array_equal(
        operating.lower_boundaries, np.asarray(reference_operating["lower_boundaries"], dtype=float),
    )
    for hypothesis in ("null", "alternative", "calibration_null"):
        for field in ("upper", "lower", "continuing"):
            np.testing.assert_allclose(
                getattr(getattr(operating, hypothesis), field), reference_operating[hypothesis][field],
                rtol=0, atol=4e-5,
            )
    if case["upper"] is None:
        assert operating.design_type1_error == pytest.approx(.025, abs=3e-5)
    if case["id"] == "ldof-while-still-accruing":
        assert result.sample_size < result.information.planned_enrollment
    if "gsDesign2" in expected:
        package = expected["gsDesign2"]
        np.testing.assert_allclose(result.trial.accrual_rates[:, 0], package["accrual_rates"], rtol=4e-3)
        np.testing.assert_allclose(result.event_targets, [row["event"] for row in package["analysis"]], rtol=4e-3)
        np.testing.assert_allclose(
            result.information.counts.total_enrollment, [row["n"] for row in package["analysis"]], rtol=4e-3,
        )
        for side in ("upper", "lower"):
            table = [row for row in package["bounds"] if row["bound"] == side]
            np.testing.assert_allclose(
                getattr(operating.alternative, side).cumsum(), [row["probability"] for row in table], atol=1e-3,
            )


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_maxcombo_design_matches_r_snapshot(case):
    _check_case(case, EXPECTED[case["id"]])


def _integer_cases():
    targets = json.loads((FIXTURES / "integer-targets.json").read_text())
    return [{**case, "enrollment_multiple": targets[case["id"]]} for case in CASES if case["id"] in targets]


@pytest.mark.parametrize("case", _integer_cases(), ids=lambda case: case["id"])
def test_maxcombo_integer_enrollment_matches_r_snapshot(case):
    expected = {row["id"]: row for row in json.loads((FIXTURES / "integer-expected.json").read_text())["cases"]}
    _check_case(case, expected[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_maxcombo_design_matches_live_r():
    env = os.environ.copy()
    reference = env.get("BIOMED_WLR_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    else:
        probe = subprocess.run(
            ["Rscript", "--vanilla", "-e", 'quit(status = as.integer(!requireNamespace("gsDesign2", quietly=TRUE)))'],
            env=env, capture_output=True, timeout=30,
        )
        if probe.returncode:
            pytest.skip("install gsDesign2 or set BIOMED_WLR_REFERENCE_LIB for live MaxCombo checks")
    read = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    outcomes = {row["id"]: row for row in json.loads(read.stdout)["cases"]}
    for case in CASES:
        _check_case(case, outcomes[case["id"]])
    read = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json"), str(FIXTURES / "integer-targets.json")],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    for case, reference in zip(_integer_cases(), json.loads(read.stdout)["cases"], strict=True):
        _check_case(case, reference)
    read = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "mixed-drift.R"), str(FIXTURES)],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    for case in json.loads(read.stdout)["cases"]:
        _check_mixed_drift(case)
    read = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "timing.R"), str(FIXTURES)],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    _check_timing(json.loads(read.stdout))


def _check_mixed_drift(case):
    trial_options = dict(control_hazards=[.07, .09], hazard_durations=[4], accrual_durations=[12])
    trial = SurvivalTrial(**trial_options, accrual_rates=[15])
    weights = [FlemingHarringtonWeight(), FlemingHarringtonWeight(0, 1)]
    projection = dict(analysis_times=case["times"], hazard_ratios=case["ratios"], active=case["active"])
    early_futility = len(case["times"]) > 1
    boundaries = dict(
        upper_boundaries=[np.inf, 2.2] if early_futility else [2.2],
        lower_boundaries=[-2.2, -np.inf] if early_futility else [-np.inf],
        convention=case["convention"],
    )
    beta = 1 - case["target"]
    result = maxcombo_design(trial, weights, beta=beta, **projection, **boundaries)
    assert result.information.drift.min() < 0 < result.information.drift.max()
    assert result.accrual_multiplier == pytest.approx(case["first"], abs=3e-6, rel=0)
    assert result.power == pytest.approx(case["target"], abs=2e-6, rel=0)

    checks = [(100, case["probe"])]
    if early_futility:
        checks.append((case["last"], case["target"]))
    for multiplier, expected in checks:
        scaled = SurvivalTrial(**trial_options, accrual_rates=[15 * multiplier])
        info = maxcombo_information(scaled, weights, **projection)
        assert maxcombo_power(info, **boundaries).power == pytest.approx(expected, abs=2e-6, rel=0)
    for integer in case["integer"]:
        options = dict(beta=beta, enrollment_multiple=integer["multiple"], **projection, **boundaries)
        if integer["enrollment"] is None:
            with pytest.raises(ValueError, match="cannot attain"):
                maxcombo_design(trial, weights, **options)
        else:
            result = maxcombo_design(trial, weights, **options)
            assert result.planned_enrollment == integer["enrollment"]
            assert result.power == pytest.approx(integer["power"], abs=2e-6, rel=0)
    if early_futility:
        with pytest.raises(ValueError, match="cannot attain"):
            maxcombo_design(trial, weights, beta=(1 - case["peak_power"]) / 2, **projection, **boundaries)


@pytest.mark.parametrize("case", json.loads((FIXTURES / "mixed-drift-expected.json").read_text())["cases"],
                         ids=lambda case: case["id"])
def test_mixed_drift_maxcombo_matches_r_snapshot(case):
    _check_mixed_drift(case)


@pytest.mark.parametrize("target", [.4, .75])
def test_single_test_size_matches_closed_normal_calculation_and_rescaling(target):
    weight = FlemingHarringtonWeight(0, 1)
    trial = SurvivalTrial(accrual_rates=[5, 8], accrual_durations=[3, 7])
    timing = dict(analysis_times=[23.0], hazard_ratios=0.66)
    baseline = maxcombo_information(trial, [weight], **timing)

    options = dict(**timing, upper_boundaries=[2.0], beta=1-target)
    fit = maxcombo_design(trial, [weight], **options)
    expected = ((2.0 + ndtri(target)) / baseline.drift[0])**2
    assert fit.accrual_multiplier == pytest.approx(expected, rel=2e-9)
    assert fit.sample_size == pytest.approx(expected * baseline.counts.total_enrollment[0], rel=2e-9)
    assert fit.power == pytest.approx(target, abs=2e-9)

    different = SurvivalTrial(accrual_rates=[15, 24], accrual_durations=trial.accrual_durations)
    refit = maxcombo_design(different, [weight], **options)
    assert refit.accrual_multiplier == pytest.approx(expected / 3, rel=2e-9)
    np.testing.assert_allclose(refit.event_targets, fit.event_targets, rtol=2e-9)
    np.testing.assert_allclose(refit.trial.accrual_rates, fit.trial.accrual_rates, rtol=2e-9)


def test_disabled_look_can_have_negative_drift():
    trial = SurvivalTrial(control_hazards=[.07, .09], hazard_durations=[5])
    weights = [FlemingHarringtonWeight()]
    options = dict(hazard_ratios=[1.2, .5], beta=.25)
    first_disabled = maxcombo_design(
        trial, weights, analysis_times=[4, 28], upper_boundaries=[np.inf, 2.3], **options,
    )
    final_only = maxcombo_design(trial, weights, analysis_times=[28], upper_boundaries=[2.3], **options)
    assert first_disabled.information.drift[0] < 0
    assert first_disabled.sample_size == pytest.approx(final_only.sample_size, rel=1e-12)
    np.testing.assert_array_equal(first_disabled.operating_characteristics.alternative.upper[:1], [0])


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"hazard_ratios": 1.0}, "positive drift"),
        ({"hazard_ratios": 1.2}, "positive drift"),
        ({"upper_boundaries": [np.inf], "lower_boundaries": [0.2]}, "cannot attain"),
        ({"upper_boundaries": [-2.0]}, "zero drift"),
        ({"beta": 1.0}, "beta must be"),
    ],
)
def test_sample_size_search_rejects_unsuitable_targets_and_drifts(options, message):
    with pytest.raises(ValueError, match=message):
        maxcombo_design(SurvivalTrial(), [FlemingHarringtonWeight()], analysis_times=[24.], **options)


def _check_timing(expected):
    trial = SurvivalTrial(control_hazards=[.07, .09], hazard_durations=[4], accrual_durations=[12],
                          accrual_rates=[15])
    weights = [FlemingHarringtonWeight(), FlemingHarringtonWeight(0, 1)]
    for label, minima, active in [
        ("events", [26], [[True, False], [False, True]]),
        ("both", [12, 26], [[True, False], [False, True]]),
        ("ordinary", [26], [[True, False], [True, False]]),
        ("events", [14, 26], [[True, False], [True, False]]),
    ]:
        key = "event_fractions" if label == "events" else "information_fractions"
        options = dict(hazard_ratios=[1.15, .56], active=active, upper_boundaries=[3.1, 2.3],
                       beta=.3, enrollment_multiple=10)
        result = maxcombo_design(trial, iter(weights), analysis_times=minima, **options, **{key: [.45, 1]})
        calendar = [max(expected[label], minima[0] if len(minima) > 1 else 0), 26]
        np.testing.assert_allclose(result.information.analysis_times, calendar, atol=1e-8, rtol=0)
        fixed = maxcombo_design(trial, weights, analysis_times=calendar, **options)
        assert result.planned_enrollment == fixed.planned_enrollment
        assert result.power == pytest.approx(fixed.power, abs=1e-8)
        if label == "events":
            assert result.event_targets[0] / result.event_targets[1] >= .45 - 1e-10
        else:
            assert result.operating_characteristics.alternative.information_fractions[0] == pytest.approx(.45)


def test_maxcombo_timing():
    _check_timing(json.loads((FIXTURES / "timing.json").read_text()))


@pytest.mark.parametrize("options", [
    dict(information_fractions=[.5, 1], event_fractions=[.5, 1]),
    dict(event_fractions=[.5, .8]),
    dict(information_fractions=[.5, 1], active=[[True]]),
    dict(event_fractions=[.25, .5, 1]),
])
def test_invalid_maxcombo_timing(options):
    with pytest.raises(ValueError, match="fraction|active"):
        maxcombo_design(SurvivalTrial(), [FlemingHarringtonWeight()], analysis_times=[12, 26], **options)


@pytest.mark.parametrize("key", ["information_fractions", "event_fractions"])
def test_schedule_minimum_in_event_free_period(key):
    trial = SurvivalTrial(control_hazards=[0, .1], hazard_durations=[5], accrual_durations=[12], accrual_rates=[15])
    result = maxcombo_design(trial, [FlemingHarringtonWeight()], analysis_times=[2, 26],
                             hazard_ratios=[1, .55], **{key: [.1, 1]})
    assert 5 < result.information.analysis_times[0] < 26
    if key == "event_fractions":
        assert result.event_targets[0] / result.event_targets[1] == pytest.approx(.1)
    else:
        assert result.operating_characteristics.alternative.information_fractions[0] == pytest.approx(.1)
