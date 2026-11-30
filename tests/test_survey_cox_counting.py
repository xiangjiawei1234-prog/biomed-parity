import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_cox import svycoxph


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "survey_cox_counting"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _assert_curve(curve, expected, atol):
    np.testing.assert_array_equal(curve.time, expected["time"])
    for field in ("survival", "cumulative_hazard", "variance_log_survival", "standard_errors"):
        if expected[field] is None:
            assert getattr(curve, field) is None
        else:
            np.testing.assert_allclose(getattr(curve, field), expected[field], atol=atol, rtol=0)


def _check(case):
    fit = svycoxph(**case["input"], keep_model=True)
    for name, expected in case["fit"].items():
        np.testing.assert_allclose(getattr(fit, name), expected, atol=2e-11, rtol=0)
    reference = case["prediction"]
    options = dict(covariates=reference["covariates"], model_strata=reference["model_strata"])
    native = reference["native"]
    _assert_curve(fit.predict_survival(**options, times=native["time"]), native, 5e-9)
    if reference["survey"] is not None:
        for label, values in reference["survey"].items():
            curve = fit.predict_survival(**options, se=label == "variance", convention="survey_4.5")
            _assert_curve(curve, values, 5e-12)
        # Entry tied with death changes the package-specific risk total.
        strict = fit.predict_survival(**options, times=reference["survey"]["variance"]["time"])
        assert not np.allclose(strict.cumulative_hazard, reference["survey"]["variance"]["cumulative_hazard"])


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_counting_process_model_and_curves_match_r(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for a live R oracle")
def test_counting_process_matches_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    run = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    for case in json.loads(run.stdout)["cases"]:
        _check(case)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_zero_entry_reproduces_right_censored_fit(ties):
    case = EXPECTED["cases"][0]
    data = dict(case["input"], ties=ties)
    del data["start"]
    right = svycoxph(**data, keep_model=True)
    counting = svycoxph(**data, start=np.zeros(len(data["time"])), keep_model=True)
    for name in case["fit"]:
        np.testing.assert_array_equal(getattr(counting, name), getattr(right, name))
    profiles = case["prediction"]["covariates"]
    baseline = right.predict_survival(profiles)
    expected = {key: getattr(baseline, key) for key in case["prediction"]["native"]}
    _assert_curve(counting.predict_survival(profiles), expected, 2e-15)


@pytest.mark.parametrize(("entry", "message"), [
    ([0., 0.], "start must match time"),
    ([0., np.nan, 0., 0.], "start must contain finite"),
    ([1., 0., 0., 0.], "start < time"),
    ([1. - 1e-9, 0., 0., 0.], "collapses a counting-process risk interval"),
])
def test_invalid_counting_process_rows_are_rejected(entry, message):
    with pytest.raises(ValueError, match=message):
        svycoxph([1., 2., 3., 4.], [1, 0, 1, 1], [0., 1., 0., 1.], np.ones(4), start=entry)
