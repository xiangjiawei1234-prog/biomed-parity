import json
import math
import os
from pathlib import Path
import subprocess

import pytest

from biomed_parity.rmst import rmst2
from biomed_parity.rmst_reporting import format_rmst2


VALIDATION = Path(__file__).resolve().parents[1] / "validation"
CASES_FILE = VALIDATION / "rmst" / "cases.json"
FIXTURES = VALIDATION / "rmst_reporting"
CASES = {row["id"]: row for row in json.loads(CASES_FILE.read_text())}
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["cases"]


def _fit(case, time_scale=1):
    return rmst2([time * time_scale for time in case["time"]], case["status"], case["arm"],
                 tau=case.get("tau"), covariates=case.get("covariates"), alpha=case.get("alpha", .05))


def _compare(row):
    case = CASES[row["case"]]
    result = _fit(case, row["time_scale"])
    observed = format_rmst2(result, digits=row["digits"], covariate_names=row["names"],
                            tau_was_supplied=case.get("tau") is not None)
    actual_lines = [line.split() for line in observed.splitlines() if line.strip()]
    reference_lines = [line.split() for line in row["report"].splitlines() if line.strip()]
    for actual, reference in zip(actual_lines, reference_lines, strict=True):
        for got, ref in zip(actual, reference, strict=True):
            if got == ref:
                continue
            actual_number, reference_number = float(got), float(ref)
            if math.isnan(reference_number):
                assert math.isnan(actual_number)
            else:
                assert actual_number == reference_number, (got, ref, actual)


@pytest.mark.parametrize("row", EXPECTED, ids=lambda r: f"{r['case']}-{r['digits']}-{r['time_scale']}")
def test_rmst_reporting_snapshot(row):
    _compare(row)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_rmst_reporting():
    output = subprocess.check_output(["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(CASES_FILE)], text=True)
    for row in json.loads(output)["cases"]:
        _compare(row)


def test_report_validates_options_and_defaults_to_unspecified_tau_source():
    unadjusted = _fit(CASES["ties-and-explicit-tau"])
    assert format_rmst2(unadjusted).splitlines()[0] == "The truncation time: tau = 6"
    assert format_rmst2(unadjusted, digits=0).splitlines()[0] == "The truncation time: tau = 6"
    with pytest.raises(ValueError, match="adjusted fits"):
        format_rmst2(unadjusted, covariate_names=["age"])
    with pytest.raises(ValueError, match="integer"):
        format_rmst2(unadjusted, digits=True)
    with pytest.raises(ValueError, match="boolean"):
        format_rmst2(unadjusted, tau_was_supplied=0)

    adjusted = _fit(CASES["adjusted-tied-censor-and-event"])
    with pytest.raises(ValueError, match="one nonempty"):
        format_rmst2(adjusted, covariate_names=["age\n"])
