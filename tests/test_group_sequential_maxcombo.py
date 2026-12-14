import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_maxcombo import maxcombo_information, maxcombo_power
from biomed_parity.group_sequential_maxcombo_design import maxcombo_design
from biomed_parity.group_sequential_spending import FutilitySpending
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    FlemingHarringtonWeight,
    weighted_logrank_information,
    weighted_logrank_power,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_maxcombo"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = {row["id"]: row for row in json.loads((REFERENCE / "expected.json").read_text())["cases"]}
TRIAL_FIELDS = (
    "control_hazards", "hazard_durations", "control_dropout", "experimental_dropout",
    "accrual_rates", "accrual_durations", "allocation_ratio",
)


def _check_operating_characteristics(result, expected, crossing_atol=3e-5, lower_atol=0):
    np.testing.assert_allclose(result.upper_boundaries, expected["upper_boundaries"], rtol=0, atol=3e-4)
    np.testing.assert_allclose(
        result.lower_boundaries, np.asarray(expected["lower_boundaries"], dtype=float), rtol=0, atol=lower_atol,
    )
    for scenario in ("null", "alternative", "calibration_null"):
        crossings = getattr(result, scenario)
        for output in ("upper", "lower", "continuing"):
            np.testing.assert_allclose(
                getattr(crossings, output), expected[scenario][output], rtol=0,
                atol=crossing_atol,
            )
        np.testing.assert_allclose(
            (crossings.upper + crossings.lower).cumsum() + crossings.continuing, 1., rtol=0, atol=6e-16,
        )


def _check_public(info, result, expected):
    package = sorted(expected["information"], key=lambda row: (row["analysis"], row["test"]))
    n = len(info.weights)
    columns = {
        "time": (np.repeat(info.analysis_times, n), 1e-9),
        "n": (np.repeat(info.counts.total_enrollment, n), 0.04),
        "event": (np.repeat(info.counts.total_events, n), 1e-9),
        "delta": (info.mean_score.ravel() / info.planned_enrollment, 4e-6),
        "info": (info.information.ravel(), 0.10),
        "info0": (info.null_information.ravel(), 0.10),
    }
    for name, (actual, tolerance) in columns.items():
        np.testing.assert_allclose(actual, [row[name] for row in package], rtol=0, atol=tolerance)
    for side in ("upper", "lower"):
        rows = [row for row in expected["bounds"] if row["bound"] == side]
        actual = getattr(result.alternative, side).cumsum()
        np.testing.assert_allclose(actual, [row["probability"] for row in rows], rtol=0, atol=8e-4)
        actual = getattr(result.calibration_null, side).cumsum()
        np.testing.assert_allclose(actual, [row["probability0"] for row in rows], rtol=0, atol=8e-5)


def _check_case(case, expected):
    trial = SurvivalTrial(**{field: case[field] for field in TRIAL_FIELDS if field in case})
    info = maxcombo_information(
        trial, [FlemingHarringtonWeight(*weight) for weight in case["weights"]],
        hazard_ratios=case["hazard_ratios"], analysis_times=case["analysis_times"],
        event_targets=case.get("event_targets"), active=case["active"],
    )
    fields = {
        "time": info.analysis_times, "n": info.counts.total_enrollment, "event": info.counts.total_events,
        **{name: getattr(info, name) for name in (
            "mean_score", "covariance", "null_covariance", "information", "null_information",
        )},
    }
    for name, actual in fields.items():
        np.testing.assert_allclose(actual, expected["information"][name], atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(np.diag(info.covariance), info.information[info.active], atol=0, rtol=0)
    np.testing.assert_allclose(np.diag(info.null_covariance), info.null_information[info.active], atol=0, rtol=0)
    assert np.linalg.eigvalsh(info.covariance).min() > -1e-12
    assert np.linalg.eigvalsh(info.null_covariance).min() > -1e-12
    options = dict(
        upper_boundaries=case["upper"], lower_boundaries=np.asarray(case["lower"], dtype=float),
        binding=case.get("binding", False), spending=case.get("spending", "hsd"),
    )
    result = maxcombo_power(info, **options)
    # The near-singular four-component covariance needs a looser integration
    # tolerance across CPU/BLAS builds; observed deviations stay below 4e-5.
    crossing_atol = 1e-4 if case["id"] == "fixed-four-components-singular" else 3e-5
    _check_operating_characteristics(result, expected["power"], crossing_atol)
    if case["upper"] is None:
        assert result.design_type1_error == pytest.approx(0.025, abs=3e-5)
    if case["id"] == "null-equal-hazards":
        assert result.type1_error == result.power
    if "gsDesign2" in expected:
        compatible = maxcombo_power(info, **options, convention="gsdesign2")
        _check_operating_characteristics(compatible, expected["reference_convention"], crossing_atol)
        _check_public(info, compatible, expected["gsDesign2"])


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_maxcombo_against_r_snapshot(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_maxcombo_against_live_r():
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
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    expected = {row["id"]: row for row in json.loads(result.stdout)["cases"]}
    for case in CASES:
        _check_case(case, expected[case["id"]])
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "futility.R"), str(REFERENCE)],
        env=env, capture_output=True, check=True, text=True, timeout=120,
    )
    expected = json.loads(result.stdout)
    for case in expected["cases"]:
        _check_futility_case(case)
    _check_package_futility(expected["package"])
    _check_recalibrated_mixed(expected)
    _check_multiple_crossings(expected["reverse"])


def _futility_projection():
    trial = SurvivalTrial(
        control_hazards=[.07, .09], hazard_durations=[4], accrual_rates=[15], accrual_durations=[12],
    )
    weights = [FlemingHarringtonWeight(), FlemingHarringtonWeight(0, 1)]
    calendar = dict(analysis_times=[12, 26], hazard_ratios=[.95, .62], active=[[True, False], [True, True]])
    return trial, weights, calendar, maxcombo_information(trial, weights, **calendar)


def _check_package_futility(package):
    _, _, _, projection = _futility_projection()
    plan = FutilitySpending(.16, parameter=-1, timing=package["clock"])
    power = maxcombo_power(projection, upper_boundaries=[3.1, 2.3], futility_spending=plan, convention="gsdesign2")
    for side in ("upper", "lower"):
        rows = [row for row in package["bounds"] if row["bound"] == side]
        np.testing.assert_allclose(getattr(power, f"{side}_boundaries"), [row["z"] for row in rows], atol=5e-4, rtol=0)
        np.testing.assert_allclose(getattr(power.alternative, side).cumsum(), [row["probability"] for row in rows],
                                   atol=5e-4, rtol=0)


def _check_futility_case(case):
    trial, weights, calendar, projection = _futility_projection()
    plan = FutilitySpending(.16, parameter=-1, hypothesis=case["hypothesis"], timing=[.4, 1])
    power = maxcombo_power(
        projection, upper_boundaries=[3.1, 2.3] if case["fixed"] else None,
        futility_spending=plan, binding=case["binding"], test_futility=case["enabled"],
    )
    _check_operating_characteristics(power, case["operating"], crossing_atol=3e-5, lower_atol=4e-5)
    np.testing.assert_allclose(getattr(power, case["hypothesis"]).lower, case["lower_spend"], atol=1e-5, rtol=0)
    if "sizing" in case:
        options = dict(beta=.30, futility_spending=plan, binding=case["binding"], **calendar)
        sized = maxcombo_design(trial, weights, **options)
        assert sized.accrual_multiplier == pytest.approx(case["sizing"]["multiplier"], abs=8e-5)
        assert sized.power == pytest.approx(.7, abs=3e-5)
        integer = maxcombo_design(trial, weights, enrollment_multiple=10, **options)
        assert integer.planned_enrollment == case["sizing"]["enrollment"]
        assert integer.power == pytest.approx(case["sizing"]["power"], abs=3e-5)


@pytest.mark.parametrize("case", json.loads((REFERENCE / "futility-expected.json").read_text())["cases"],
                         ids=lambda case: case["id"])
def test_maxcombo_futility_spending_matches_saved_r(case):
    _check_futility_case(case)


def test_one_component_gives_the_canonical_weighted_logrank_design():
    trial = SurvivalTrial(control_hazards=0.13, accrual_rates=8., accrual_durations=10.)
    times = [12., 20., 27.]
    weight = FlemingHarringtonWeight(0.3, 0.7)
    single = weighted_logrank_information(trial, weight=weight, analysis_times=times)
    combo = maxcombo_information(trial, [weight], analysis_times=times)
    np.testing.assert_allclose(combo.mean_score[:, 0], single.mean_score, rtol=2e-12)
    np.testing.assert_allclose(combo.information[:, 0], single.information, rtol=2e-12)
    upper, lower = [2.9, 2.5, 2.1], [-np.inf, -0.3, 0.2]
    actual = maxcombo_power(combo, upper_boundaries=upper, lower_boundaries=lower)
    expected = weighted_logrank_power(
        single, upper_boundaries=upper, lower_boundaries=lower, information_scale="separate",
    )
    for hypothesis in ("null", "alternative"):
        for field in ("upper", "lower", "continuing"):
            np.testing.assert_allclose(
                getattr(getattr(actual, hypothesis), field), getattr(getattr(expected, hypothesis), field),
                rtol=0, atol=3e-5,
            )


def test_perfect_duplicate_components_require_no_correlation_repair():
    trial = SurvivalTrial(control_hazards=0.05, accrual_durations=10., accrual_rates=12.)
    ordinary = FlemingHarringtonWeight()
    info = maxcombo_information(trial, [ordinary, ordinary], analysis_times=[19.])
    result = maxcombo_power(info, upper_boundaries=[2.1], lower_boundaries=[0.3])
    single = maxcombo_power(
        maxcombo_information(trial, [ordinary], analysis_times=[19.]),
        upper_boundaries=[2.1], lower_boundaries=[0.3],
    )
    np.testing.assert_allclose(result.type1_error, single.type1_error, rtol=0, atol=2e-15)
    np.testing.assert_allclose(result.power, single.power, rtol=0, atol=2e-15)


def test_maximum_futility_and_efficacy_cannot_share_a_reversed_boundary():
    info = maxcombo_information(SurvivalTrial(), [FlemingHarringtonWeight()], analysis_times=[15.])
    with pytest.raises(ValueError, match="lower boundaries must not exceed"):
        maxcombo_power(info, upper_boundaries=[0.2], lower_boundaries=[0.4])


def test_an_empty_look_is_rejected():
    with pytest.raises(ValueError, match="at least one test at each look"):
        maxcombo_information(
            SurvivalTrial(), [FlemingHarringtonWeight()], analysis_times=[12.], active=[[False]],
        )

def _check_recalibrated_mixed(data):
    from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design

    trial, weights, _, _ = _futility_projection()
    options = dict(analysis_times=[3, 26], hazard_ratios=[1.15, .56], beta=.30,
                   upper_boundaries=[3.1, 2.3], futility_spending=FutilitySpending(.16, parameter=-1, timing=[.4, 1]))
    for design, extra in ((weighted_logrank_design, dict(information_scale="separate")),
                          (maxcombo_design, dict(weights=weights[:1]))):
        reference = data["mixed_wlr" if design is weighted_logrank_design else "mixed"]
        continuous = design(trial, **options, **extra)
        assert continuous.accrual_multiplier == pytest.approx(reference["multiplier"], abs=2e-6, rel=0)
        rounded = design(trial, enrollment_multiple=10, **options, **extra)
        assert rounded.planned_enrollment == reference["enrollment"]
        assert rounded.power == pytest.approx(reference["power"], abs=1e-6, rel=0)
        assert rounded.operating_characteristics.lower_boundaries[0] == pytest.approx(reference["lower"], abs=1e-6)
        bounded = design(trial, enrollment_multiple=110, max_enrollment=440, **options, **extra)
        assert bounded.planned_enrollment == reference["enrollment"]
        assert bounded.power == pytest.approx(reference["power"], abs=1e-6)
        with pytest.raises(ValueError, match="no enrollment multiple"):
            design(trial, enrollment_multiple=110, max_enrollment=439, **options, **extra)


def test_alternative_futility_recalibrates_after_early_harm():
    _check_recalibrated_mixed(json.loads((REFERENCE / "futility-expected.json").read_text()))


def _check_multiple_crossings(reference):
    from dataclasses import replace

    trial, weights, _, _ = _futility_projection()
    schedule = dict(analysis_times=[3, 26], hazard_ratios=[.5, 1.7])
    rules = dict(upper_boundaries=[3.1, 1.96], futility_spending=FutilitySpending(.16, parameter=-1, timing=[.4, 1]))
    grid = np.array(reference["n"])
    info = maxcombo_information(trial, weights[:1], **schedule)
    powers = np.array([
        maxcombo_power(replace(info, mean_score=info.mean_score * np.sqrt(n/180)), **rules).power for n in grid
    ])
    np.testing.assert_allclose(powers, reference["power"], atol=1e-7, rtol=0)
    np.testing.assert_array_equal(grid[:-1][np.diff(powers >= .01)], reference["crossings"])
    for batch in (10, 20):
        result = maxcombo_design(trial, weights[:1], **schedule, **rules, beta=.99,
                                 enrollment_multiple=batch, max_enrollment=501)
        first = np.flatnonzero((grid % batch == 0) & (np.array(reference["power"]) >= .01))[0]
        assert result.planned_enrollment == grid[first]
        assert result.power == pytest.approx(reference["power"][first], abs=1e-7)


def test_bounded_search_across_two_crossings():
    _check_multiple_crossings(json.loads((REFERENCE / "futility-expected.json").read_text())["reverse"])


@pytest.mark.parametrize("batch,limit", [(None, 100), (20, 19), (1, True), (5, 20.5)])
def test_invalid_enrollment_grid(batch, limit):
    trial, weights, _, _ = _futility_projection()
    with pytest.raises(ValueError, match="max_enrollment"):
        maxcombo_design(trial, weights[:1], analysis_times=[26], enrollment_multiple=batch, max_enrollment=limit)
