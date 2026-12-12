import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_cox_twophase import svycoxph_twophase


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "survey_cox_twophase"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _assert_curve(curve, expected, atol):
    np.testing.assert_array_equal(curve.time, expected["time"])
    for field in ("survival", "cumulative_hazard", "variance_log_survival", "standard_errors"):
        if expected[field] is None:
            assert getattr(curve, field) is None
        else:
            np.testing.assert_allclose(getattr(curve, field), expected[field], atol=atol, rtol=0)


def _check(case):
    fit = svycoxph_twophase(**case["input"], keep_model=True)
    for field, expected in case["fit"].items():
        np.testing.assert_allclose(getattr(fit, field), expected, atol=3e-10, rtol=0)
    np.testing.assert_allclose(fit.covariance, case["independent_covariance"], atol=1.2e-10, rtol=0)
    np.testing.assert_allclose(fit.covariance, fit.phase1_covariance + fit.phase2_covariance, atol=1e-15, rtol=0)
    if case["public_domain_covariance"] is not None:
        assert np.max(np.abs(fit.covariance - np.asarray(case["public_domain_covariance"]))) > .01
    expected = case["prediction"]
    kwargs = dict(covariates=expected["covariates"], model_strata=expected["model_strata"])
    curve = fit.predict_survival(times=expected["native"]["time"], **kwargs)
    _assert_curve(curve, expected["native"], 2e-9)
    if expected["survey"] is not None:
        for label, values in expected["survey"].items():
            curve = fit.predict_survival(**kwargs, se=label == "variance", convention="survey_4.5")
            _assert_curve(curve, values, 3e-12)


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_two_phase_cox_and_curves_match_r(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for a live R oracle")
def test_two_phase_cox_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    run = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _check(case)


def test_two_phase_inputs_can_mix_full_and_second_phase_rows():
    case = EXPECTED["cases"][2]
    data = {**case["input"]}
    phase2 = np.asarray(data["phase2"], dtype=bool)
    complete = svycoxph_twophase(**data, keep_model=True)
    for name in ("covariates", "start", "subset"):
        data[name] = np.asarray(data[name])[phase2]
    stop = np.asarray(data["time"], dtype=float)
    stop[~phase2] = np.nan
    data["time"] = stop
    mixed = svycoxph_twophase(**data, keep_model=True)
    np.testing.assert_array_equal(mixed.included, phase2 & np.asarray(case["input"]["subset"]))
    for name in case["fit"]:
        np.testing.assert_array_equal(getattr(mixed, name), getattr(complete, name))
    grid = [2, -5, 2, 3.5]
    prediction = mixed.predict_survival([[.2, 1.]], times=grid)
    np.testing.assert_array_equal(prediction.time, grid)
    np.testing.assert_array_equal(prediction.survival[:, 0], prediction.survival[:, 2])
    assert prediction.survival[0, 1] == 1.0


def test_two_phase_census_eliminates_second_phase_variance():
    case = next(case for case in EXPECTED["cases"] if case["id"] == "second-phase-census")
    fit = svycoxph_twophase(**case["input"])
    np.testing.assert_array_equal(fit.phase2_covariance, np.zeros_like(fit.covariance))
    np.testing.assert_array_equal(fit.covariance, fit.phase1_covariance)


def test_empty_phase_two_domain_has_an_actionable_error():
    case = EXPECTED["cases"][0]
    options = dict(case["input"], subset=~np.asarray(case["input"]["phase2"]))
    with pytest.raises(ValueError, match="at least one phase-two unit"):
        svycoxph_twophase(**options)


def test_multiple_records_align_with_sampling_units_in_any_record_order():
    case = next(case for case in EXPECTED["cases"] if case["id"] == "multiple-records-domain")
    data = case["input"]
    baseline = svycoxph_twophase(**data, keep_model=True)
    unit_index = np.asarray(data["unit_index"])
    selected_records = np.asarray(data["phase2"])[unit_index]
    permuted = np.flatnonzero(selected_records)[::-1]
    reordered = dict(data)
    for name in ("time", "status", "covariates", "start", "unit_index"):
        reordered[name] = np.asarray(data[name])[permuted]
    observed = svycoxph_twophase(**reordered, keep_model=True)
    expected_units = np.asarray(data["phase2"]) & np.asarray(data["subset"])
    np.testing.assert_array_equal(observed.included, expected_units)
    for field in case["fit"]:
        np.testing.assert_allclose(getattr(observed, field), getattr(baseline, field), atol=3e-13, rtol=0)
    options = dict(covariates=[[.4, 0.]], times=[2, 0, 7, 10])
    first = baseline.predict_survival(**options)
    second = observed.predict_survival(**options)
    np.testing.assert_allclose(first.survival, second.survival, atol=6e-15, rtol=0)
    np.testing.assert_allclose(first.variance_log_survival, second.variance_log_survival, atol=2e-14, rtol=0)


def test_invalid_record_sampling_indices_and_mismatched_records_are_rejected():
    data = EXPECTED["cases"][-1]["input"]
    invalid = np.asarray(data["unit_index"])
    invalid[0] = len(data["phase2"])
    with pytest.raises(ValueError, match="zero-based phase-one row"):
        svycoxph_twophase(**dict(data, unit_index=invalid))
    with pytest.raises(ValueError, match="one row per record"):
        svycoxph_twophase(**dict(data, covariates=data["covariates"][1:]))


@pytest.mark.parametrize("case_id", ["iid-stratified", "multiple-records-domain"])
def test_record_omission_keeps_sampling_design_and_curve_variance(case_id):
    data = next(c["input"] for c in EXPECTED["cases"] if c["id"] == case_id)
    phase2 = np.asarray(data["phase2"])
    units = np.arange(len(phase2)) if data["unit_index"] is None else np.asarray(data["unit_index"])
    keep = np.arange(len(units)) % 9 != 1
    design = np.ma.array(data["covariates"], mask=False)
    design.mask[~keep, 0] = True
    observed = svycoxph_twophase(**dict(data, covariates=design), missing="omit", keep_model=True)
    if data["unit_index"] is None:
        baseline = svycoxph_twophase(**dict(data, subset=keep), keep_model=True)
    else:
        options = dict(data)
        for name in ("time", "start", "status", "covariates", "unit_index"):
            options[name] = np.asarray(data[name])[keep]
        baseline = svycoxph_twophase(**options, keep_model=True)
    domain = np.ones(len(phase2), bool) if data["subset"] is None else np.asarray(data["subset"])
    np.testing.assert_array_equal(observed.record_included, (keep & domain[units])[phase2[units]])
    np.testing.assert_array_equal(observed.included, baseline.included)
    for field in ("coefficients", "phase1_covariance", "phase2_covariance"):
        np.testing.assert_allclose(getattr(observed, field), getattr(baseline, field), atol=1e-11, rtol=0)
    args = dict(covariates=[[.4, 0.]], times=[2, 5])
    np.testing.assert_allclose(observed.predict_survival(**args).variance_log_survival,
                               baseline.predict_survival(**args).variance_log_survival, atol=1e-12, rtol=0)


def test_all_missing_records_fail_explicitly():
    data = EXPECTED["cases"][0]["input"]
    with pytest.raises(ValueError, match="no complete"):
        svycoxph_twophase(**dict(data, time=[None] * len(data["time"])), missing="omit")
