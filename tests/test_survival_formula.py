import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survival import SurvDiffOneSampleResult
from biomed_parity.survival_formula import survdiff_formula


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survival_formula"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())


def _verify(case, reference):
    expected = next(x["expected"] for x in reference["cases"] if x["id"] == case["id"])
    data = reference["data"]
    subset = case.get("subset_expression", data["eligible"] if case.get("subset") else None)
    use_arm_levels = "arm" in case["formula"] or case.get("ordered_arm")
    fit = survdiff_formula(case["formula"], data, levels=reference["levels"] if use_arm_levels else None,
                          subset=subset, rho=case.get("rho", 0))
    np.testing.assert_array_equal(fit.used_rows, expected["used_rows"])
    np.testing.assert_array_equal(fit.omitted_rows, expected["omitted_rows"])
    result = fit.result
    if isinstance(result, SurvDiffOneSampleResult):
        assert result.n == expected["n"]
    else:
        assert result.groups == tuple(expected["groups"])
        assert result.strata == (tuple(expected["strata"]) if "strata" in expected else None)
        np.testing.assert_array_equal(result.counts, expected["n"])
        if result.strata is not None:
            np.testing.assert_array_equal(result.strata_counts, expected["strata_counts"])
        expected_events = np.sum(np.atleast_2d(result.expected), axis=1) if result.expected.ndim == 2 else result.expected
        assert result.df == np.sum(expected_events > 0) - 1
    for field in ("observed", "expected", "variance", "statistic", "pvalue"):
        np.testing.assert_allclose(getattr(result, field), expected[field], atol=5e-12, rtol=2e-11)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_formula_matches_recorded_survival(case):
    _verify(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_formula_matches_live_survival():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, check=True)
    reference = json.loads(result.stdout)
    for case in CASES:
        _verify(case, reference)


def test_status_coding_precedes_subset_and_missing_handling():
    data = {"t": [2, 3, None, 1], "status": [1, 1, 2, 2], "sp": [.9, .8, .5, .6]}
    formula = "survival::Surv(t, status) ~ offset(sp)"
    fit = survdiff_formula(formula, data, subset=[1, 0, 2])
    assert fit.result.observed == 0
    np.testing.assert_array_equal(fit.used_rows, [1, 0])
    np.testing.assert_array_equal(fit.omitted_rows, [2])
    with pytest.raises(ValueError, match="missing values"):
        survdiff_formula(formula, data, missing="raise")


def test_malformed_formula_and_unknown_column_have_actionable_errors():
    data = {"t": [2, 3], "event": [0, 1], "arm": [0, 1]}
    with pytest.raises(ValueError, match="offset on its own"):
        survdiff_formula("Surv(t, event) ~ offset(t) + arm", data)
    with pytest.raises(ValueError, match="column names"):
        survdiff_formula("Surv(t, event) ~ unsupported(arm)", data)
    with pytest.raises(ValueError, match="no column 'group'"):
        survdiff_formula("Surv(t, event) ~ group", data)


def test_subset_expression_with_nullable_booleans():
    data = {"t": [1, 2, 3, 4, 5, 6], "e": [1, 0, 1, 1, 0, 1], "g": ["a", "b"] * 3,
            "eligible": [True, None, False, True, True, None]}
    formula = "Surv(time = t, event = e, type='right') ~ g"
    fit = survdiff_formula(formula, data, subset="eligible & t > 1 | t == 1")
    np.testing.assert_array_equal(fit.used_rows, [0, 3, 4])
    with pytest.raises(ValueError, match="logical value"):
        survdiff_formula(formula, data, subset="t")
    with pytest.raises(ValueError, match="right-censored"):
        survdiff_formula("Surv(t, e, type='left') ~ g", data)


def test_unresolved_formula_interactions_require_a_group_column():
    data = {"t": [1, 2, 3, 4], "e": [1, 0, 1, 1], "arm": [0, 1, 0, 1], "site": ["A", "B", "B", "A"]}
    with pytest.raises(ValueError, match="interaction groups in a column"):
        survdiff_formula("Surv(t, e) ~ arm * site", data)
    with pytest.raises(ValueError, match="removing all strata"):
        survdiff_formula("Surv(t, e) ~ arm + strata(site) - strata(site)", data)
