from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    FlemingHarringtonWeight,
    ModestLogrankWeight,
    weighted_logrank_information,
    weighted_logrank_power,
)


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_weighted_logrank"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((REFERENCE_DIR / "expected.json").read_text(encoding="utf-8"))


def _fit(case):
    names = (
        "control_hazards", "control_dropout", "experimental_dropout", "hazard_durations",
        "accrual_rates", "accrual_durations", "allocation_ratio",
    )
    trial = SurvivalTrial(**{name: case[name] for name in names if name in case})
    method = case["weight"]["method"]
    weight = "logrank"
    if method != "logrank":
        constructor = FlemingHarringtonWeight if method == "fh" else ModestLogrankWeight
        weight = constructor(**{key: value for key, value in case["weight"].items() if key != "method"})
    return weighted_logrank_information(
        trial, hazard_ratios=case["hazard_ratios"], analysis_times=case.get("analysis_times"),
        event_targets=case.get("event_targets"), weight=weight,
    )


def _information_fields(info):
    return {
        "time": info.analysis_times,
        "n": info.counts.total_enrollment,
        "event": info.counts.total_events,
        "delta": info.delta,
        "sigma2": info.sigma2,
        "theta": info.theta,
        "info": info.information,
        "info0": info.null_information,
        "ahr": info.average_hazard_ratio,
    }


def _power(info, settings):
    z_upper = np.array(settings["upper"], dtype=float) if "upper" in settings else None
    z_lower = np.array(settings["lower"], dtype=float) if "lower" in settings else None
    return weighted_logrank_power(
        info, information_scale=settings["scale"], upper_boundaries=z_upper, lower_boundaries=z_lower,
        spending=settings.get("spending", "hsd"), binding=settings.get("binding", False),
    )


def _assert_power(power, reference, *, boundaries_atol, probability_atol):
    for side in ("upper", "lower"):
        expected_power = reference[side]
        np.testing.assert_allclose(getattr(power, f"{side}_boundaries"), np.array(expected_power["z"], dtype=float),
                                   rtol=0, atol=boundaries_atol)
        for field in ("null", "alternative"):
            observed = np.cumsum(getattr(getattr(power, field), side))
            np.testing.assert_allclose(observed, expected_power[field],
                                       rtol=0, atol=probability_atol, err_msg=f"{field}/{side}")


def _assert_case(case, expected):
    assert case["id"] == expected["id"]
    info = _fit(case)
    observed = _information_fields(info)
    for label, values in observed.items():
        reference = [row[label] for row in expected["information"]]
        np.testing.assert_allclose(values, reference, rtol=2e-9, atol=1e-10, err_msg=label)
    if "power" in expected:
        _assert_power(_power(info, case["power"]), expected["power"], boundaries_atol=2e-7, probability_atol=5e-8)

    if "gsDesign2" in expected:
        package = expected["gsDesign2"]
        reference = {name: np.array([row[name] for row in package["information"]]) for name in observed}
        # gsDesign2 integrates unpartitioned at default tolerances and estimates enrollment numerically.
        tolerances = {
            "time": 3e-5, "n": 3e-3, "event": 2e-4, "delta": 3e-6, "sigma2": 3e-6,
            "theta": 2e-3, "info": 3e-4, "info0": 3e-4, "ahr": 4e-4,
        }
        for label, values in observed.items():
            np.testing.assert_allclose(values, reference[label], rtol=0, atol=tolerances[label], err_msg=label)
        if "power" in package:
            # Equal inputs isolate sequential integration from score-moment approximations.
            package_info = replace(info, information=reference["info"], null_information=reference["info0"],
                                   theta=reference["theta"])
            _assert_power(_power(package_info, case["power"]), package["power"],
                          boundaries_atol=2e-5, probability_atol=6e-6)


@pytest.mark.parametrize("case, expected", list(zip(CASES, EXPECTED["cases"], strict=True)),
                         ids=[case["id"] for case in CASES])
def test_reference_snapshot(case, expected):
    _assert_case(case, expected)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for live R")
def test_live_reference():
    env = os.environ.copy()
    reference = env.get("BIOMED_WLR_REFERENCE_LIB")
    if reference:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (reference, env.get("R_LIBS_USER"))))
    else:
        check = subprocess.run(
            ["Rscript", "--vanilla", "-e", 'quit(status = as.integer(!requireNamespace("gsDesign2", quietly=TRUE)))'],
            env=env, capture_output=True, timeout=30,
        )
        if check.returncode:
            pytest.skip("install gsDesign2 or set BIOMED_WLR_REFERENCE_LIB for live weighted log-rank checks")
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        check=True, capture_output=True, text=True, env=env, timeout=90,
    )
    expected = json.loads(result.stdout)
    for case, outcome in zip(CASES, expected["cases"], strict=True):
        _assert_case(case, outcome)
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "approximations.R")],
        check=True, capture_output=True, text=True, env=env, timeout=90,
    )
    _check_approximations(json.loads(result.stdout))


def test_constant_null_information_matches_event_share_analytically():
    ratio = 2.0
    trial = SurvivalTrial(control_hazards=.05, control_dropout=.01, hazard_ratio=1, allocation_ratio=ratio)
    info = weighted_logrank_information(trial, analysis_times=[8, 12, 20])
    np.testing.assert_array_equal(info.delta, np.zeros(3))
    np.testing.assert_allclose(info.information, (ratio / (1 + ratio)**2) * info.counts.total_events, rtol=1e-12)
    np.testing.assert_allclose(info.information, info.null_information, rtol=1e-14)
    assert weighted_logrank_power(info).power == pytest.approx(.025, abs=1e-12)


def test_risk_balance_and_information_add_across_independent_strata():
    options = dict(accrual_durations=[4, 3], hazard_durations=[2], allocation_ratio=1.6)
    times = [4, 7, 18]
    hazards = np.array([[.07, .12], [.05, .09]])
    accrual = np.array([[5, 15], [8, 12]])
    ratios = np.array([[1, .85], [.6, .7]])
    weight = FlemingHarringtonWeight(1.0, 0.5)
    combined = weighted_logrank_information(
        SurvivalTrial(control_hazards=hazards, accrual_rates=accrual, **options),
        hazard_ratios=ratios, analysis_times=times, weight=weight,
    )
    separate = [
        weighted_logrank_information(
            SurvivalTrial(control_hazards=hazards[:, side], accrual_rates=accrual[:, side], **options),
            hazard_ratios=ratios[:, side], analysis_times=times, weight=weight,
        )
        for side in (0, 1)
    ]
    for field in ("mean_score", "information", "null_information"):
        np.testing.assert_allclose(getattr(combined, field), sum(getattr(row, field) for row in separate),
                                   rtol=0, atol=1e-10)


def test_event_targets_outside_the_projection_are_rejected():
    with pytest.raises(ValueError, match="event_targets exceed"):
        weighted_logrank_information(SurvivalTrial(), event_targets=[3, 40], max_time=20)


def test_zero_failure_schedule_cannot_form_a_group_sequential_design():
    moments = weighted_logrank_information(SurvivalTrial(control_hazards=0), analysis_times=[8, 12])
    np.testing.assert_array_equal(moments.information, [0, 0])
    assert np.isnan(moments.theta).all()
    with pytest.raises(ValueError, match="positive and strictly increasing"):
        weighted_logrank_power(moments)


def test_binding_futility_preserves_planned_alpha_and_nonbinding_calibration_ignores_stops():
    info = weighted_logrank_information(SurvivalTrial(), analysis_times=[8, 12, 18])
    lower = [0.0, 0.0, 0.0]
    binding = weighted_logrank_power(info, lower_boundaries=lower, binding=True)
    nonbinding = weighted_logrank_power(info, lower_boundaries=lower)
    assert binding.type1_error == pytest.approx(.025, abs=1e-12)
    assert 0 < nonbinding.type1_error < binding.type1_error
    np.testing.assert_array_equal(nonbinding.upper_boundaries, weighted_logrank_power(info).upper_boundaries)


def test_binding_futility_rejects_unreachable_efficacy_budget():
    info = weighted_logrank_information(SurvivalTrial(), analysis_times=[8, 12])
    with pytest.raises(ValueError, match="insufficient probability"):
        weighted_logrank_power(info, lower_boundaries=[4.0, 0.0], binding=True)


def _approx_trial(ratio=1):
    return SurvivalTrial(
        control_hazards=[.07, .09], hazard_durations=[4], accrual_rates=[15],
        accrual_durations=[12], control_dropout=.001, allocation_ratio=ratio,
    )


def _check_approximations(cases):
    for case in cases:
        fit = weighted_logrank_information(
            _approx_trial(case["ratio"]), analysis_times=[6, 15, 26], hazard_ratios=case["hr"],
            approx=case["approx"], weight=FlemingHarringtonWeight(0, 1) if case["weighted"] else "logrank",
        )
        fields = dict(delta=fit.delta, sigma2=fit.sigma2, theta=fit.theta, info=fit.information,
                      info0=fit.null_information, ahr=fit.average_hazard_ratio)
        for key, values in fields.items():
            ref = [row[key] for row in case["precise"]]
            np.testing.assert_allclose(values, ref, atol=1e-11, rtol=0)
            public = [row[key] for row in case["info"]]
            if case["weighted"] and key in ("delta", "theta"):
                assert .16 < values[0] / public[0] - 1 < .17
                values, public = values[1:], public[1:]
            np.testing.assert_allclose(values, public, atol=0, rtol=.0013 if case["weighted"] else .00022)
        if case["approx"] == "event_driven":
            np.testing.assert_allclose(fit.theta, np.log(2), atol=1e-14, rtol=0)
            np.testing.assert_allclose(fit.information, fit.counts.total_events * case["ratio"]
                                       / (1 + case["ratio"])**2 * np.array([.5, 1, 1]))
        else:
            np.testing.assert_allclose([r["unsplit_delta"] for r in case["precise"]],
                                       [r["delta"] for r in case["info"]], rtol=0, atol=1e-12)


def test_approximation_references():
    _check_approximations(json.loads((REFERENCE_DIR / "approximations.json").read_text()))


@pytest.mark.parametrize("approx", ["event_driven", "generalized_schoenfeld"])
def test_approximation_design(approx):
    from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design

    options = dict(approx=approx, hazard_ratios=[.5, .5] if approx == "event_driven" else [1.15, .56])
    design = weighted_logrank_design(_approx_trial(2), analysis_times=[15, 26], enrollment_multiple=10, **options)
    assert design.planned_enrollment % 10 == 0
    projected = weighted_logrank_information(design.trial, analysis_times=[15, 26], **options)
    np.testing.assert_allclose(design.information.information, projected.information)
    np.testing.assert_allclose(design.information.theta, projected.theta)
    with pytest.raises(ValueError, match="positive"):
        weighted_logrank_information(_approx_trial(), analysis_times=[15], approx=approx, hazard_ratios=[0, 0])


def test_event_driven_restrictions():
    options = dict(analysis_times=[15], approx="event_driven")
    with pytest.raises(ValueError, match="proportional"):
        weighted_logrank_information(_approx_trial(), hazard_ratios=[.8, .6], **options)
    with pytest.raises(ValueError, match="unit weight"):
        weighted_logrank_information(_approx_trial(), weight=FlemingHarringtonWeight(1, 0), **options)
    with pytest.raises(ValueError, match="approximation"):
        weighted_logrank_information(_approx_trial(), analysis_times=[15], approx="unknown")
