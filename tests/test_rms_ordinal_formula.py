from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.ordinal_gof import ordinal_gof
from biomed_parity.rms_ordinal_formula import OrdinalBasis, fit_ordinal_formula


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal"
MIXED_REFERENCE = REFERENCE.with_name("rms_ordinal_mixed")
EXPECTED = json.loads((REFERENCE / "formula-expected.json").read_text())
CENSORED = json.loads((REFERENCE / "formula-censoring-expected.json").read_text())
CLUSTERED = json.loads((MIXED_REFERENCE / "formula-expected.json").read_text())
TRANSFORMS = {
    "age_basis": OrdinalBasis(lambda x: np.ma.column_stack((x, np.maximum(x - .3, 0))),
                              ("age_line", "age_hinge"), (1,)),
    "marker_basis": OrdinalBasis(lambda x: np.ma.column_stack((x, x**2)),
                                 ("marker_line", "marker_curve"), (1,)),
    "active_basis": lambda x: x == "active",
}


def _gof_fields(gof):
    return np.column_stack((gof.squared_error, gof.expected, gof.standard_deviation, gof.z, gof.pvalue))


def _check(case, reference):
    data = reference["data"]
    predicted = reference["new_data"]
    weights = {"weights": "precision", "normwt": True} if case["id"] == "offset_weights" else {}
    result = fit_ordinal_formula(
        case["formula"], data, subset=np.arange(case["size"]), family=case["family"], compute_gof=True,
        levels=reference["outcome_levels"], factor_levels={"arm": reference["arm_levels"], "grade": reference["grade_levels"]},
        transforms=TRANSFORMS if case["id"].startswith("general_basis_") else None, **weights,
    )
    expected = case["result"]
    assert result.gof.thresholds == tuple(reference["outcome_levels"][1:])
    np.testing.assert_allclose(_gof_fields(result.gof), expected["gof"], atol=3e-9, rtol=0)
    assert result.columns == tuple(expected["columns"])
    np.testing.assert_array_equal(result.used_rows, expected["used"])
    np.testing.assert_array_equal(result.omitted_rows, np.setdiff1d(np.arange(case["size"]), expected["used"]))
    np.testing.assert_allclose(result.design_matrix(data)[result.used_rows], expected["x"], atol=2e-13, rtol=0)
    np.testing.assert_allclose(result.design_matrix(predicted), np.asarray(expected["prediction_x"], dtype=float),
                               atol=2e-13, rtol=0)
    coefficients = np.r_[result.fit.intercepts, result.fit.coefficients]
    np.testing.assert_allclose(coefficients, expected["coefficients"], rtol=0, atol=3e-9)
    np.testing.assert_allclose(result.fit.covariance, expected["covariance"], rtol=0, atol=3e-9)
    probabilities = result.predict_proba(predicted)
    np.testing.assert_allclose(probabilities, np.asarray(expected["probabilities"], dtype=float), rtol=0, atol=3e-9)
    np.testing.assert_allclose(result.predict_exceedance(predicted), np.cumsum(probabilities[:, :0:-1], axis=1)[:, ::-1],
                               rtol=0, atol=1e-14)


@pytest.mark.parametrize("case", EXPECTED["cases"], ids=lambda case: case["id"])
def test_ordinal_formula_matches_saved_r(case):
    _check(case, EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_ordinal_formula_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "formula.R")], check=True, text=True,
                            capture_output=True, timeout=60)
    reference = json.loads(result.stdout)
    for case in reference["cases"]:
        _check(case, reference)


def test_custom_basis_is_evaluated_once_and_checked_on_new_data():
    calls = []

    def basis(x):
        calls.append(len(x))
        return x if len(x) > 1 else np.ma.column_stack((x, x))

    result = fit_ordinal_formula("y ~ gTrans(age, basis)", EXPECTED["data"], transforms={"basis": basis})
    assert calls == [len(EXPECTED["data"]["age"])]
    assert result.columns == ("age",)
    with pytest.raises(ValueError, match="different number of columns"):
        result.design_matrix({"age": [0.]})


def _numbers(values):
    return np.array([np.nan if value == "NA" else float(value) for value in values])


def _check_censored(case, reference):
    data = dict(case["data"])
    for name in ("lo", "hi", "x"):
        data[name] = _numbers(data[name])
    fit = fit_ordinal_formula("rms::Ocens(lo, hi) ~ x + group", data,
                              factor_levels={"group": ["control", "active"]}, censoring_convention="rms_8.2-1")
    np.testing.assert_array_equal(fit.used_rows, case["used"])
    np.testing.assert_array_equal(fit.fit.levels, case["levels"])
    np.testing.assert_allclose(np.r_[fit.fit.intercepts, fit.fit.coefficients], case["coefficients"], atol=2e-8, rtol=0)
    np.testing.assert_allclose(fit.fit.covariance, case["covariance"], atol=2e-8, rtol=0)
    new = {**reference["new_data"], "x": _numbers(reference["new_data"]["x"])}
    expected = np.vstack([_numbers(row) for row in case["probabilities"]])
    np.testing.assert_allclose(fit.predict_proba(new), expected, atol=2e-8, rtol=0)


@pytest.mark.parametrize("case", CENSORED["cases"], ids=lambda case: case["id"])
def test_censored_formula_matches_saved_r(case):
    _check_censored(case, CENSORED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_censored_formula_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "formula-censoring.R")], check=True, text=True,
                            capture_output=True, timeout=60)
    reference = json.loads(result.stdout)
    for case in reference["cases"]:
        _check_censored(case, reference)


def _check_clustered(case):
    result = fit_ordinal_formula(case["formula"], case["data"], quadrature_tolerance=1e-7, compute_gof=True)
    assert result.columns == ("marker",)
    np.testing.assert_allclose(_gof_fields(result.gof), case["gof"], atol=1.5e-5, rtol=0)
    # Isolate the diagnostic from the two optimizers' coefficient differences.
    params = np.asarray(case["coeff"])
    model = replace(result.fit, intercepts=params[:-1], coefficients=params[-1:])
    x = result.design_matrix(case["data"])[result.used_rows]
    y = np.asarray(case["data"]["y"])[result.used_rows]
    np.testing.assert_allclose(_gof_fields(ordinal_gof(model, x, y)), case["gof"], atol=2e-11, rtol=0)
    np.testing.assert_array_equal(result.used_rows, case["used"])
    np.testing.assert_array_equal(result.omitted_rows, np.setdiff1d(np.arange(len(case["data"]["y"])), case["used"]))
    np.testing.assert_allclose(np.r_[result.fit.intercepts, result.fit.coefficients], case["coeff"], atol=9e-5, rtol=0)
    scales = [result.fit.random_scale]
    if result.fit.second_random_scale is not None:
        scales.append(result.fit.second_random_scale)
    np.testing.assert_allclose(scales, case["scales"], atol=9e-5, rtol=0)
    assert result.fit.log_likelihood == pytest.approx(case["log_likelihood"], abs=3e-6)
    np.testing.assert_allclose(result.predict_proba(case["new_data"]), np.asarray(case["marginal"], dtype=float),
                               atol=4e-5, rtol=0)
    np.testing.assert_allclose(result.predict_proba(case["new_data"], latent=case["latent"]),
                               np.asarray(case["conditional"], dtype=float), atol=4e-5, rtol=0)


@pytest.mark.parametrize("case", CLUSTERED["cases"], ids=lambda case: case["id"])
def test_clustered_ordinal_formula_matches_saved_r(case):
    _check_clustered(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_clustered_ordinal_formula_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(MIXED_REFERENCE / "formula.R")], check=True, text=True,
                            capture_output=True, timeout=120)
    for case in json.loads(result.stdout)["cases"]:
        _check_clustered(case)


def test_formula_keeps_thresholds_with_no_slopes():
    fit = fit_ordinal_formula("y ~ 0", {"y": [0, 1, None, 0, 2, 1, 2]})
    assert fit.columns == ()
    np.testing.assert_array_equal(fit.omitted_rows, [2])
    np.testing.assert_allclose(fit.predict_proba({"any_column": [5, 8]}), np.full((2, 3), 1 / 3), atol=1e-14)


def test_dot_excludes_weights_and_nontraining_rows():
    data = {"y": [0, 1, 2, 1, 0, 2, 1, 2], "a": range(8), "w": np.ones(8)}
    fit = fit_ordinal_formula("y ~ .", data, subset=[7, 5, 1, 0, 4, 3], weights="w")
    assert fit.columns == ("a",)
    np.testing.assert_array_equal(fit.used_rows, [7, 5, 1, 0, 4, 3])


def test_formula_rejects_missing_training_rows_or_unknown_new_levels():
    data = {"y": [0, 1, 1, 2, None, 0, 1, 2, 2], "arm": ["a", "a", "b", "a", "b", "b", "a", "b", "b"]}
    with pytest.raises(ValueError, match="missing values"):
        fit_ordinal_formula("y ~ arm", data, na_action="raise")
    fit = fit_ordinal_formula("y ~ arm", data)
    with pytest.raises(ValueError, match="unseen levels"):
        fit.predict_proba({"arm": ["a", "unseen"]})
    np.testing.assert_allclose(fit.predict_proba({"arm": [None]}), [[np.nan, np.nan, np.nan]], equal_nan=True)


def test_restricted_interactions_require_their_predictors_in_the_main_effects():
    data = {"y": [0, 1, 1, 2, 0, 2, 1, 2], "a": range(8), "b": [0, 2, 1, 4, 2, 1, 4, 3]}
    with pytest.raises(ValueError, match="each %ia% predictor"):
        fit_ordinal_formula("y ~ a + a %ia% b", data)


def test_ordinal_gof_requires_exact_observed_levels():
    data = EXPECTED["data"]
    fit = fit_ordinal_formula("y ~ marker", data, levels=EXPECTED["outcome_levels"])
    assert fit.gof is None
    with pytest.raises(ValueError, match="exact outcomes"):
        fit_ordinal_formula("Ocens(marker) ~ age", data, compute_gof=True)
    with pytest.raises(ValueError, match="absent"):
        ordinal_gof(fit.fit, [[1.]], ["unknown"])
    with pytest.raises(ValueError, match="one column"):
        ordinal_gof(fit.fit, [[1., 0.]], [fit.fit.levels[0]])
