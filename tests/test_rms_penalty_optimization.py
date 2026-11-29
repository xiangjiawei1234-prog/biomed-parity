import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rms_penalty import trace_logistic_penalties
from biomed_parity.rms_penalty_optimization import optimize_logistic_penalty


REFERENCE_DIR = Path(__file__).resolve().parents[1] / "validation" / "rms_penalty_optimization"
CASES = json.loads((REFERENCE_DIR / "cases.json").read_text())
REFERENCE = json.loads((REFERENCE_DIR / "expected.json").read_text())
RECORDS = {entry["id"]: entry for entry in REFERENCE["cases"]}


def _options(case, reference):
    options = {name: item for name, item in case.items() if name not in ("id", "seed", "signal", "weights", "offset")}
    options.update(weights=reference["weights"], offset=reference["offset"], penalty_matrix=reference["base"])
    if isinstance(case["penalty"], dict):
        options["term_types"] = reference["term_types"]
    return options


def _verify(case, reference):
    options = _options(case, reference)
    fitted = optimize_logistic_penalty(reference["x"], reference["y"], **options)
    if isinstance(reference["strength"], dict):
        assert fitted.penalty.keys() == reference["strength"].keys()
        values = list(fitted.penalty.values())
        strengths = list(reference["strength"].values())
        if case.get("complex_more", True):
            assert np.min(np.diff(values)) >= 0
    else:
        values, strengths = fitted.penalty, reference["strength"]
    np.testing.assert_allclose(values, strengths, atol=7e-6, rtol=8e-7)
    expected = reference["expected"]
    # The continuous strength search stops on platform-dependent tolerances;
    # effective df differences of a few 1e-6 remain far below reporting precision.
    assert fitted.effective_df == pytest.approx(expected["df"], abs=5e-6)
    assert fitted.likelihood_ratio == pytest.approx(expected["lr"], abs=1e-6)
    assert fitted.objective == pytest.approx(expected["score"], abs=3e-9)
    np.testing.assert_allclose(fitted.best_fit.coefficients, expected["coefficients"], atol=3e-7, rtol=0)
    np.testing.assert_allclose(fitted.best_fit.covariance, expected["covariance"], atol=2e-7, rtol=0)
    np.testing.assert_allclose(fitted.adjusted_covariance, expected["adjusted_covariance"], atol=2e-7, rtol=0)
    assert fitted.n_evaluations > 1
    if "target_df" in case:
        assert fitted.target_df == case["target_df"]
        assert fitted.effective_df == pytest.approx(fitted.target_df, abs=1e-8)
    if case["id"] in ("scalar_bic_upper", "named_aic", "ordered_named_aicc"):
        assert fitted.at_boundary


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_continuous_optimum_against_recorded_r(case):
    _verify(case, RECORDS[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_r_optimal_penalties_and_public_api_behavior():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE_DIR / "oracle.R"), str(REFERENCE_DIR / "cases.json")],
        capture_output=True, text=True, check=True, timeout=80,
    )
    live = json.loads(result.stdout)
    for case, record in zip(CASES, live["cases"], strict=True):
        _verify(case, record)
        if live["versions"]["rms"] == "8.2.1":
            assert all("not yet implemented" in error for error in record["failure"].values())


def test_scalar_optimum_near_zero_is_refined():
    ref = RECORDS["scalar_aicc"]
    fit = optimize_logistic_penalty(
        ref["x"], ref["y"], 0., penalty_matrix=1000 * np.asarray(ref["base"]), bounds=(0., 200.),
    )
    assert fit.penalty == pytest.approx(ref["strength"] / 1000, abs=1e-8)
    assert fit.objective == pytest.approx(ref["expected"]["score"], abs=3e-9)
    assert not fit.at_boundary


def test_fixed_box_and_zero_direction_in_named_df_search():
    ref = RECORDS["ordered_named_bic_target"]
    base_options = dict(term_types=ref["term_types"], penalty_matrix=ref["base"])
    target = trace_logistic_penalties(
        ref["x"], ref["y"], {"simple": 0., "nonlinear": 4.}, **base_options,
    ).effective_df[0]
    bounds = {"simple": (0., 0.), "nonlinear": (0., 20.)}
    fit = optimize_logistic_penalty(
        ref["x"], ref["y"], {"simple": 0., "nonlinear": 1.}, bounds=bounds, target_df=target, **base_options,
    )
    assert fit.penalty == pytest.approx({"simple": 0., "nonlinear": 4.}, abs=1e-8)
    fixed = optimize_logistic_penalty(
        ref["x"], ref["y"], {"simple": 0., "nonlinear": 1.},
        bounds={"simple": (0., 0.), "nonlinear": (1., 1.)}, **base_options,
    )
    assert fixed.penalty == {"simple": 0., "nonlinear": 1.}
    assert fixed.n_evaluations == 1 and fixed.at_boundary


def test_offset_reference_changes_all_criteria_by_common_constant():
    specification = CASES[2]
    ref = RECORDS[specification["id"]]
    options = _options(specification, ref)
    conditional = optimize_logistic_penalty(ref["x"], ref["y"], **options)
    intercept = optimize_logistic_penalty(ref["x"], ref["y"], null_model="intercept_only", **options)
    assert intercept.penalty == pytest.approx(conditional.penalty, abs=1e-10)
    assert intercept.effective_df == pytest.approx(conditional.effective_df, abs=1e-10)
    assert intercept.objective != pytest.approx(conditional.objective)
    assert intercept.objective - conditional.objective == pytest.approx(
        intercept.likelihood_ratio - conditional.likelihood_ratio, abs=1e-10,
    )


@pytest.mark.parametrize(("options", "message"), [
    ({"penalty": -1.}, "within bounds"),
    ({"bounds": (4., 2.)}, "bounds"),
    ({"penalty": {"simple": 2., "nonlinear": 1.}}, "nondecreasing"),
    ({"bounds": {"simple": (0., 2.)}}, "exactly the named"),
    ({"df_tolerance": np.nan}, "df_tolerance"),
    ({"target_df": 5.}, "not attained"),
    ({"target_df": 2., "penalty": {"simple": 0., "nonlinear": 0.}}, "positive starting strength"),
])
def test_errors_have_useful_context(options, message):
    ref = RECORDS["scalar_aicc"]
    with pytest.raises(ValueError, match=message):
        optimize_logistic_penalty(ref["x"], ref["y"], **options)
