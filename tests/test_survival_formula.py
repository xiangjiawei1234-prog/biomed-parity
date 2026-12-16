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
FUNCTIONS = {
    "retime": lambda x, amount: np.log1p(x + amount),
    "event_code": lambda status, observed: status == observed,
    "block_group": lambda x, limit: np.ma.where(x >= limit, "High", "Low"),
    "keep_row": lambda eligible, block: eligible & (block.filled(np.inf) >= 5),
    "site_group": lambda x: np.where(np.ma.getmaskarray(x), "Unknown", x.data),
    "reference curve": lambda x, rate: np.ma.exp(-x * rate),
}


def _verify(case, reference):
    expected = next(x["expected"] for x in reference["cases"] if x["id"] == case["id"])
    data = reference["data"]
    subset = case.get("subset_expression", data["eligible"] if case.get("subset") else None)
    use_arm_levels = "arm" in case["formula"] or case.get("ordered_arm")
    fit = survdiff_formula(case["formula"], data, levels=reference["levels"] if use_arm_levels else None,
                          subset=subset, rho=case.get("rho", 0),
                          functions=FUNCTIONS if case["id"].startswith("custom_") else None)
    np.testing.assert_array_equal(fit.used_rows, expected["used_rows"])
    np.testing.assert_array_equal(fit.omitted_rows, expected["omitted_rows"])
    result = fit.result
    if isinstance(result, SurvDiffOneSampleResult):
        assert result.n == expected["n"]
    else:
        assert result.groups == tuple(expected["groups"])
        strata = dict(zip(expected["strata"], expected["strata_counts"], strict=True)) if "strata" in expected else None
        assert fit.strata_table == strata
        assert result.strata == (tuple(name for name, count in strata.items() if count) if strata is not None else None)
        np.testing.assert_array_equal(result.counts, expected["n"])
        if result.strata is not None:
            np.testing.assert_array_equal(result.strata_counts, [count for count in strata.values() if count])
        expected_events = np.sum(np.atleast_2d(result.expected), axis=1) if result.expected.ndim == 2 else result.expected
        assert result.df == np.sum(expected_events > 0) - 1
    for field in ("observed", "expected", "variance", "statistic", "pvalue"):
        if field == "expected" and case["id"] == "normal_reference":
            assert expected[field] is None and np.isposinf(result.expected)
        elif field == "pvalue" and case["id"] == "administrative_no_events":
            assert expected[field] is None and np.isnan(result.pvalue)
        else:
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


def test_formula_function_shape_and_missing_object_values():
    data = {"t": [1, 2, 3, 4], "e": [1, 0, 1, 1], "arm": ["A", "B", None, "B"]}
    formula = "Surv(t, e) ~ separate(arm)"
    fit = survdiff_formula(formula, data, functions={"separate": lambda x: np.where(np.ma.getmaskarray(x), None, x.data)})
    np.testing.assert_array_equal(fit.omitted_rows, [2])
    with pytest.raises(ValueError, match="one value per data row"):
        survdiff_formula(formula, data, functions={"separate": lambda x: x[1:]})
    with pytest.raises(ValueError, match="names to callables"):
        survdiff_formula(formula, data, functions={"separate": 1})


@pytest.mark.parametrize("condition, selected", [
    ("x %in% NA", [0, 1]),
    ("x %in% NaN", [2, 3]),
    ("is.nan(x + 1)", [2, 3]),
    ("is.na(x)", [0, 1, 2, 3]),
    ("x %in% c(NA_real_, NaN)", [0, 1, 2, 3]),
    ("x %in% c('NaN', '3')", [2, 3, 6, 7]),
    ("is.finite(x)", [4, 5, 6, 7]),
    ("is.infinite(x)", [8, 9]),
])
def test_formula_na_and_nan_inputs(condition, selected):
    data = dict(t=list(range(1, 11)), event=[1, 0] * 5, group=[1, 2] * 5,
                x=[None, None, np.nan, np.nan, 2, 2, 3, 3, np.inf, -np.inf])
    for x in (data["x"], np.ma.array(np.array(data["x"], dtype=float), mask=[True, True] + [False] * 8)):
        fit = survdiff_formula("Surv(t,event) ~ group", {**data, "x": x}, subset=condition)
        np.testing.assert_array_equal(fit.used_rows, selected)


@pytest.mark.parametrize("expression", [
    "pgamma(t)", "pgamma(t, 2, rate=3, scale=2)", "pgamma(t, shape=arm)",
    "pweibull(t)", "pexp(t, shape=2)", "pnorm(t, lower.tail=individual)",
    "plnorm(t, log.p=1)", "plogis(t, scale='bad')",
])
def test_invalid_reference_distribution(expression):
    with pytest.raises(ValueError):
        survdiff_formula(f"Surv(t, event) ~ offset({expression})", EXPECTED["data"])


def test_extreme_log_survival_keeps_information():
    data = dict(t=[1., 2., 40., 60.], event=[1, 0, 1, 1], arm=["a", "b", "a", "b"])
    fit = survdiff_formula("Surv(t, event) ~ arm", data,
                           subset="pnorm(t, lower.tail=FALSE, log.p=TRUE) > -900")
    np.testing.assert_array_equal(fit.used_rows, [0, 1, 2])


def test_gamma_log_tails_beyond_probability_underflow():
    from biomed_parity._survival_formula_expression import _gamma_probability

    # R 4.5.3 stats::pgamma(log.p=TRUE), lower and upper tails.
    with np.errstate(all="ignore"):
        lower = _gamma_probability(np.array([.01, .05, 3.]), 150., 1., True, True)
        upper = _gamma_probability(np.array([800., 1200., 2500.]), 2.5, 1., False, True)
    np.testing.assert_allclose(lower, [-1295.8055675203077, -1054.429615702582, -443.20819768789033],
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(upper, [-790.2558908656378, -1189.6483178774417, -2488.5480139142123],
                               rtol=0, atol=1e-11)


def test_gamma_reciprocal_scale_and_rate():
    with pytest.warns(UserWarning, match="rate or scale"):
        survdiff_formula("Surv(t, event) ~ offset(pgamma(t, 2, .05, 20, FALSE))", EXPECTED["data"])


def test_nine_quantile_rules():
    from biomed_parity._survival_formula_expression import _sample_quantiles

    # R 4.5.3 stats::quantile, including nearest-even and exact order statistics.
    x = np.array([-3., 0., 1., 4., 9., 11., 13., 18.])
    probs = [0, 1/16, 3/16, .25, .5, .7, 1]
    expected = [
        [-3, -3, 0, 0, 4, 11, 18],
        [-3, -3, 0, .5, 6.5, 11, 18],
        [-3, -3, 0, 0, 4, 11, 18],
        [-3, -3, -1.5, 0, 4, 10.2, 18],
        [-3, -3, 0, .5, 6.5, 11.2, 18],
        [-3, -3, -.9375, .25, 6.5, 11.6, 18],
        [-3, -1.6875, .3125, .75, 6.5, 10.8, 18],
        [-3, -3, -.3125, 5/12, 6.5, 34/3, 18],
        [-3, -3, -.234375, .4375, 6.5, 11.3, 18],
    ]
    for method, row in enumerate(expected, 1):
        np.testing.assert_allclose(_sample_quantiles(x, probs, method), row, rtol=0, atol=1e-13)
    assert _sample_quantiles(x, 5/16, 3) == 0
    assert _sample_quantiles(x, 5/16, 1) == 1
    assert np.ma.is_masked(_sample_quantiles(x, np.ma.masked, 7))
    assert _sample_quantiles(x[:0], probs, 7).mask.all()


@pytest.mark.parametrize("expr", ["quantile(t)", "quantile(individual, 1.2)",
                                  "quantile(individual, .2, type=10)", "sd(t, na.rm=1)",
                                  "mean(individual, trim=c(.1,.2))"])
def test_invalid_sample_summary(expr):
    with pytest.raises(ValueError):
        survdiff_formula(f"Surv(t, event) ~ I(individual > {expr})", EXPECTED["data"])


@pytest.mark.parametrize("expr", ["rank(t, ties.method='random')", "rank(t, na.last=NA)",
                                  "scale(t, center=c(1,2))", "scale(t, scale='bad')",
                                  "rank(arm)", "scale(arm)"])
def test_unsupported_rank_scale(expr):
    with pytest.raises(ValueError):
        survdiff_formula(f"Surv(t, event) ~ I({expr} > 0)", EXPECTED["data"])
