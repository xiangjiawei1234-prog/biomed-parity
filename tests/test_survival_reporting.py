import json
import os
from pathlib import Path
import subprocess

import pytest

from biomed_parity.survival import survdiff_one_sample
from biomed_parity.survival_formula import survdiff_formula
from biomed_parity.survival_reporting import format_survdiff


VALIDATION = Path(__file__).resolve().parents[1] / "validation"
REFERENCE = VALIDATION / "survival_reporting"
CASES = {case["id"]: case for case in json.loads((REFERENCE / "cases.json").read_text())}
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["cases"]
BASE = json.loads((VALIDATION / "survival_formula" / "expected.json").read_text())


def _check(expected):
    case = CASES[expected["id"]]
    data = case.get("data", BASE["data"])
    if case.get("extreme"):
        data = dict(time=[*range(1, 81), *range(101, 181)], event=[1] * 80 + [0] * 80,
                    group=["a"] * 80 + ["b"] * 80)
    result = survdiff_formula(
        case["formula"], data, subset=data["eligible"] if case.get("subset") else None,
        levels=BASE["levels"] if "arm" in case["formula"] else None, rho=case.get("rho", 0),
    )
    assert format_survdiff(result, digits=case.get("digits", 3)).splitlines() == expected["lines"]


@pytest.mark.parametrize("expected", EXPECTED, ids=lambda expected: expected["id"])
def test_report_text_against_recorded_r(expected):
    _check(expected)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_survdiff_report_against_live_r():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=30,
    )
    for expected in json.loads(result.stdout)["cases"]:
        _check(expected)


def test_offset_zero_weight_exponent_and_nonzero_weight_variance():
    event, probability = [1, 0], [.99, .20]
    raw = survdiff_one_sample(event, probability)
    weighted = survdiff_one_sample(event, probability, rho=2)
    assert raw.variance == raw.expected
    assert weighted.variance == pytest.approx(sum(1 - value**4 for value in probability) / 4)
    # R prints the raw sign even when the weighted score has the other sign.
    score = sum((1 - value**2) / 2 - death * value**2
                for death, value in zip(event, probability, strict=True))
    assert score < 0 and weighted.expected > weighted.observed
    assert format_survdiff(weighted).splitlines()[1].split()[2] == "0.962"


def test_report_rejects_invalid_precision_or_result():
    result = survdiff_one_sample([1, 0], [.9, .8])
    with pytest.raises(ValueError, match="digits"):
        format_survdiff(result, digits=0)
    with pytest.raises(TypeError, match="result"):
        format_survdiff([])
