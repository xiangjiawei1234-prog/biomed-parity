import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import norm

from biomed_parity.group_sequential_spending import FutilitySpending
from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    FlemingHarringtonWeight,
    ModestLogrankWeight,
    weighted_logrank_information,
    weighted_logrank_power,
)
from biomed_parity.group_sequential_weighted_logrank_design import weighted_logrank_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_weighted_logrank_design"
CASES = json.loads((REFERENCE / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((REFERENCE / "expected.json").read_text(encoding="utf-8"))


def _fit(case):
    names = (
        "control_hazards", "control_dropout", "experimental_dropout", "hazard_durations",
        "accrual_rates", "accrual_durations", "allocation_ratio",
    )
    trial = SurvivalTrial(**{name: case[name] for name in names if name in case})
    weights = case["weight"]
    options = {name: value for name, value in weights.items() if name != "method"}
    weight = {
        "logrank": lambda: "logrank",
        "fh": FlemingHarringtonWeight,
        "mb": ModestLogrankWeight,
    }[weights["method"]](**options)
    power = case["power"]
    lower = np.array(power["lower"], dtype=float) if "lower" in power else None
    return weighted_logrank_design(
        trial, analysis_times=case["analysis_times"], information_fractions=case.get("information_fractions"),
        hazard_ratios=case["hazard_ratios"], weight=weight, beta=case["beta"], information_scale=power["scale"],
        upper_boundaries=power.get("upper"), lower_boundaries=lower, spending=power.get("spending", "ldof"),
        binding=power.get("binding", False), enrollment_multiple=case.get("enrollment_multiple"),
    )


def _assert_package(design, package):
    info = design.information
    projected = {
        "time": (info.analysis_times, 1e-9),
        "n": (info.counts.total_enrollment, 0.02),
        "event": (design.event_targets, 0.012),
        "theta": (info.theta, 5e-4),
        "info": (info.information, 9e-4),
        "info0": (info.information, 9e-4),  # In R h1_info both reported scales use H1 information.
        "ahr": (info.average_hazard_ratio, 1e-4),
    }
    assert design.accrual_multiplier == pytest.approx(package["multiplier"], rel=0, abs=1.2e-4)
    for name, (actual, atol) in projected.items():
        np.testing.assert_allclose(actual, [row[name] for row in package["information"]],
                                   rtol=0, atol=atol, err_msg=name)
    operating = design.operating_characteristics
    for side in ("upper", "lower"):
        rows = [row for row in package["bounds"] if row["bound"] == side]
        if not rows:
            continue
        index = np.asarray([row["analysis"] - 1 for row in rows])
        np.testing.assert_allclose(getattr(operating, f"{side}_boundaries")[index],
                                   [row["z"] for row in rows], rtol=0, atol=2e-7)
        for observed, field, tol in (
            (operating.null, "probability0", 6e-7), (operating.alternative, "probability", 3.5e-5),
        ):
            np.testing.assert_allclose(np.cumsum(getattr(observed, side))[index],
                                       [row[field] for row in rows], rtol=0, atol=tol)


def _assert_case(case, reference):
    assert case["id"] == reference["id"]
    design = _fit(case)
    assert design.accrual_multiplier == pytest.approx(reference["multiplier"], rel=2e-9, abs=2e-10)
    if "integer" in reference:
        assert design.planned_enrollment == reference["integer"]["enrollment"]
        assert design.power >= design.target_power > reference["integer"]["previous_power"]
    else:
        assert design.power == pytest.approx(design.target_power, rel=0, abs=2e-10)
    info = design.information
    projected = {
        "time": info.analysis_times, "n": info.counts.total_enrollment, "event": design.event_targets,
        "theta": info.theta, "info": info.information, "info0": info.null_information,
        "ahr": info.average_hazard_ratio,
    }
    for name, actual in projected.items():
        np.testing.assert_allclose(actual, [row[name] for row in reference["information"]],
                                   rtol=3e-9, atol=2e-9, err_msg=name)
    assert design.sample_size == projected["n"][-1]
    operating = design.operating_characteristics
    for side in ("upper", "lower"):
        expected = reference["power"][side]
        np.testing.assert_allclose(getattr(operating, f"{side}_boundaries"), np.asarray(expected["z"], dtype=float),
                                   rtol=0, atol=2e-7)
        for hypothesis in ("null", "alternative"):
            np.testing.assert_allclose(np.cumsum(getattr(getattr(operating, hypothesis), side)),
                                       expected[hypothesis], rtol=0, atol=5e-8)
    if "gsDesign2" in reference:
        _assert_package(design, reference["gsDesign2"])


@pytest.mark.parametrize("case, reference", list(zip(CASES, EXPECTED["cases"], strict=True)),
                         ids=[case["id"] for case in CASES])
def test_wlr_design_reference(case, reference):
    _assert_case(case, reference)


def _integer_cases():
    targets = json.loads((REFERENCE / "integer-targets.json").read_text())
    return [{**case, "enrollment_multiple": targets[case["id"]]} for case in CASES if case["id"] in targets]


@pytest.mark.parametrize("case", _integer_cases(), ids=lambda case: case["id"])
def test_wlr_integer_enrollment_matches_r_snapshot(case):
    expected = {row["id"]: row for row in json.loads((REFERENCE / "integer-expected.json").read_text())["cases"]}
    _assert_case(case, expected[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_wlr_design_live_reference():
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
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, check=True, text=True, env=env, timeout=120,
    )
    for case, reference in zip(CASES, json.loads(output.stdout)["cases"], strict=True):
        _assert_case(case, reference)
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json"), str(REFERENCE / "integer-targets.json")],
        capture_output=True, check=True, text=True, env=env, timeout=120,
    )
    for case, reference in zip(_integer_cases(), json.loads(output.stdout)["cases"], strict=True):
        _assert_case(case, reference)


def test_single_look_matches_closed_form_and_preserves_the_accrual_shape():
    trial = SurvivalTrial(
        control_hazards=[[.05, .07], [.06, .11]], hazard_durations=[4],
        accrual_durations=[4, 6], accrual_rates=[[11, 3], [4, 19]], allocation_ratio=1.3,
    )
    beta = 0.13
    ratios = [[1, 0.72], [0.6, 0.55]]
    reference = weighted_logrank_information(trial, analysis_times=[8], hazard_ratios=ratios)
    drift = reference.theta[0] * np.sqrt(reference.null_information[0])
    expected = ((norm.isf(.025) + norm.isf(beta)) / drift)**2
    design = weighted_logrank_design(trial, analysis_times=8, hazard_ratios=ratios, beta=beta)
    assert design.accrual_multiplier == pytest.approx(expected, rel=2e-12)
    np.testing.assert_allclose(design.trial.accrual_rates, expected * trial.accrual_rates, rtol=2e-12)
    rounded = weighted_logrank_design(trial, analysis_times=8, hazard_ratios=ratios, beta=beta, enrollment_multiple=7)
    assert rounded.planned_enrollment == 7 * np.ceil(design.sample_size / 7)

    def power(enrollment):
        return norm.cdf(drift * np.sqrt(enrollment / reference.counts.total_enrollment[-1]) - norm.isf(.025))

    assert rounded.power == pytest.approx(power(rounded.planned_enrollment), rel=0, abs=2e-12)
    assert power(rounded.planned_enrollment - 7) < rounded.target_power <= rounded.power
    np.testing.assert_array_equal(design.trial.accrual_durations, trial.accrual_durations)
    assert design.sample_size < design.information.planned_enrollment
    np.testing.assert_allclose(design.event_targets, expected * reference.counts.total_events, rtol=2e-12)
    exact = weighted_logrank_power(design.information)
    assert exact.power == pytest.approx(design.target_power, abs=1e-12)


def test_zero_drift_and_unattainable_futility_limits():
    trial = SurvivalTrial(control_hazards=[0.05, 0.08], hazard_durations=[5])
    with pytest.raises(ValueError, match="positive drift"):
        weighted_logrank_design(trial, analysis_times=20, hazard_ratios=[1, 1])
    with pytest.raises(ValueError, match="cannot attain"):
        weighted_logrank_design(
            trial, analysis_times=[4, 20], hazard_ratios=[1, 0.6],
            upper_boundaries=[np.inf, 2], lower_boundaries=[0, -np.inf],
        )


def test_initial_harm_with_or_without_early_efficacy_monitoring():
    trial = SurvivalTrial(control_hazards=[0.06, 0.09], hazard_durations=[4])
    monitored = weighted_logrank_design(trial, analysis_times=[3, 30], hazard_ratios=[1.15, 0.56])
    assert monitored.power == pytest.approx(0.9, abs=1e-11)
    dynamic = weighted_logrank_design(
        trial, analysis_times=[3, 30], hazard_ratios=[1.15, 0.56], futility_spending=FutilitySpending(.1),
    )
    assert dynamic.power == pytest.approx(.9, abs=1e-10)
    assert dynamic.operating_characteristics.alternative.lower.sum() == pytest.approx(.1, abs=1e-10)
    design = weighted_logrank_design(
        trial, analysis_times=[3, 30], hazard_ratios=[1.15, 0.56], upper_boundaries=[np.inf, 2],
    )
    assert design.power == pytest.approx(0.9, abs=1e-11)
    np.testing.assert_array_equal(design.operating_characteristics.alternative.continuing[:1], [1.0])


def _check_mixed_drift(case):
    trial = SurvivalTrial(
        control_hazards=[.07, .09], hazard_durations=[4], accrual_rates=[15], accrual_durations=[12],
    )
    options = dict(analysis_times=[3, 25], hazard_ratios=case["hazard_ratios"],
                   upper_boundaries=[np.inf, 2], lower_boundaries=[-2.2, -np.inf])
    info = weighted_logrank_information(trial, analysis_times=options["analysis_times"],
                                       hazard_ratios=options["hazard_ratios"])
    np.testing.assert_allclose(info.theta * np.sqrt(info.null_information), case["drift"], rtol=2e-12)
    beta = 1 - case["target"]
    design = weighted_logrank_design(trial, beta=beta, **options)
    assert design.accrual_multiplier == pytest.approx(case["first"], abs=1e-9, rel=0)
    assert design.power == pytest.approx(case["target"], abs=2e-12, rel=0)

    for factor, expected in ((case["last"], case["target"]), (100, case["probe_power"])):
        scaled_trial = SurvivalTrial(
            control_hazards=[.07, .09], hazard_durations=[4], accrual_rates=[15 * factor], accrual_durations=[12],
        )
        projection = weighted_logrank_information(scaled_trial, analysis_times=options["analysis_times"],
                                                  hazard_ratios=options["hazard_ratios"])
        power = weighted_logrank_power(projection, upper_boundaries=options["upper_boundaries"],
                                      lower_boundaries=options["lower_boundaries"])
        assert power.power == pytest.approx(expected, abs=2e-12, rel=0)
    for reference in case["integer"]:
        if reference["enrollment"] is None:
            with pytest.raises(ValueError, match="cannot attain"):
                weighted_logrank_design(trial, beta=beta, enrollment_multiple=reference["multiple"], **options)
        else:
            integer = weighted_logrank_design(trial, beta=beta, enrollment_multiple=reference["multiple"], **options)
            assert integer.planned_enrollment == reference["enrollment"]
            assert integer.power == pytest.approx(reference["power"], abs=2e-12, rel=0)
    with pytest.raises(ValueError, match="cannot attain"):
        weighted_logrank_design(trial, beta=1 - (1 + case["peak_power"]) / 2, **options)


@pytest.mark.parametrize("case", json.loads((REFERENCE / "mixed-drift-expected.json").read_text())["cases"])
def test_mixed_drift_enrollment_matches_r_snapshot(case):
    _check_mixed_drift(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_mixed_drift_enrollment_matches_live_r(monkeypatch):
    reference = os.environ.get("BIOMED_WLR_REFERENCE_LIB")
    if reference:
        monkeypatch.setenv("R_LIBS_USER", os.pathsep.join(filter(None, (reference, os.environ.get("R_LIBS_USER")))))
    status = subprocess.run(
        ["Rscript", "--vanilla", "-e", 'quit(status = as.integer(!requireNamespace("gsDesign2", quietly=TRUE)))'],
        capture_output=True, timeout=30,
    )
    if status.returncode:
        pytest.skip("install gsDesign2 or set BIOMED_WLR_REFERENCE_LIB for live weighted log-rank checks")
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "mixed-drift.R"), str(REFERENCE)],
                         capture_output=True, text=True, timeout=120, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _check_mixed_drift(case)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"analysis_times": [10, 20], "information_fractions": [0.4, 0.6, 1]}, "calendar minimum"),
        ({"information_fractions": [0.6, 0.95]}, "increase from above 0 to 1"),
        ({"information_scale": "unknown"}, "information_scale"),
        ({"beta": 0.5}, "beta must be"),
        ({"upper_boundaries": [-2]}, "exceed the efficacy probability"),
    ],
)
def test_invalid_and_degenerate_search_requests(options, message):
    with pytest.raises(ValueError, match=message):
        weighted_logrank_design(SurvivalTrial(), **{"analysis_times": 20, **options})
