from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_glm import svyglm
from biomed_parity.survey_replicates import svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_glm_families"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
GROUPED = [case for case in CASES if case["family"] == "quasibinomial"]


def _numeric(values):
    values = np.asarray(values, dtype=object)
    return np.where(values == "NA", np.nan, values).astype(float)


def _fit(case, expected, **overrides):
    data = expected["data"]
    design = svrepdesign(
        data["replicate_weights"], data["weights"], type=case["scheme"], scale=expected["scale"],
        rho=0.4 if case["scheme"] == "Fay" else None, rscales=expected["rscales"],
        mse=case.get("mse", False), combined_weights=case.get("combined", False),
    )
    options = dict(
        values=_numeric(data["y"]), covariates=None if case.get("intercept_only") else _numeric(data["x"]),
        offset=_numeric(data["off"]) if case.get("offset") else None, subset=data["subset"], design=design,
        family=case["family"], rescale=case.get("rescale"), df_resid=case.get("df_resid"),
    )
    options.update(overrides)
    warning = pytest.warns(RuntimeWarning, match="1 invalid replicate") if case.get("bad_replicate") else nullcontext()
    with warning:
        return svyglm(**options)


def _check_case(case, expected):
    for mode in ("survey", "trials") if case["family"] == "quasibinomial" else ("survey",):
        options = {"grouped_replication": "survey"} if mode == "survey" else {}
        result = asdict(_fit(case, expected, **options))
        target = expected[mode]
        assert result.keys() == target.keys()
        np.testing.assert_array_equal(result["included"], target["included"])
        for field, value in result.items():
            reference = _numeric(target[field])
            if field == "replicate_estimates":
                reference[~np.isfinite(reference).all(axis=1)] = np.nan
            np.testing.assert_allclose(value, reference, atol=2e-9, rtol=2e-8, err_msg=field)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_matches_recorded_r(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_matches_live_survey():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        check=True, text=True, capture_output=True, timeout=60,
    )
    results = json.loads(output.stdout)["results"]
    for case in CASES:
        _check_case(case, results[case["id"]])


@pytest.mark.parametrize("case", GROUPED, ids=lambda case: case["id"])
def test_trials_change_replication_but_preserve_the_full_grouped_fit(case):
    expected = EXPECTED[case["id"]]
    modern = _fit(case, expected)
    legacy = _fit(case, expected, grouped_replication="survey")
    np.testing.assert_array_equal(modern.coefficients, legacy.coefficients)
    assert modern.dispersion == legacy.dispersion
    assert np.max(np.abs(modern.replicate_estimates - legacy.replicate_estimates)) > 0.05
    assert np.max(np.abs(modern.covariance - legacy.covariance)) > 1e-3


def test_poisson_and_quasipoisson_have_the_same_mean_and_design_inference():
    case = CASES[0]
    reference = EXPECTED[case["id"]]
    poisson = asdict(_fit(case, reference))
    quasi = asdict(_fit(case, reference, family="quasipoisson"))
    for name in poisson:
        np.testing.assert_array_equal(poisson[name], quasi[name])


@pytest.mark.parametrize("family", ("poisson", "quasipoisson", "gamma"))
def test_closed_form_offset_and_intercept(family):
    y = np.array([1.0, 7.0, 6.0, 2.0])
    exposure = np.array([0.4, 0.9, 1.2, 2.1])
    weights = np.array([1.8, 0.5, 2.2, 1.5])
    analysis = np.column_stack((weights, np.roll(weights, 1)))
    design = svrepdesign(analysis, weights, type="other", mse=True)
    fit = svyglm(y, None, design, family=family, offset=np.log(exposure))
    means = (analysis.T @ (y / exposure)) / analysis.sum(axis=0) if family == "gamma" else (
        (analysis.T @ y) / (analysis.T @ exposure)
    )
    np.testing.assert_allclose(fit.coefficients, [np.log(means[0])], rtol=0, atol=3e-8)
    np.testing.assert_allclose(fit.replicate_estimates[:, 0], np.log(means), rtol=0, atol=3e-8)
    np.testing.assert_allclose(fit.fitted_values, means[0] * exposure, rtol=3e-8)


@pytest.mark.parametrize(
    ("values", "family", "message"),
    [
        ([0, -1, 0, 1], "poisson", "nonnegative"),
        ([0, 1, 1, 1], "gamma", "strictly positive"),
        ([0, 0, 0, 0], "quasipoisson", "positive-weight positive response"),
        ([[1, 2], [-1, 1], [3, 4], [1, 1]], "quasibinomial", "counts must be nonnegative"),
        ([[0, 0]] * 4, "quasibinomial", "too few positive-weight"),
    ],
)
def test_invalid_outcomes_and_count_boundary(values, family, message):
    design = svrepdesign([[1, 1], [1, 1.3], [1, 0.9], [1, 2]])
    with pytest.raises(ValueError, match=message):
        svyglm(values, None, design, family=family)


def test_a_replication_with_no_positive_count_is_discarded():
    design = svrepdesign([[0, 1, 1], [1, 1.2, 1], [1, 1, 1.5], [0, 0.7, 1.5]], mse=True)
    with pytest.warns(RuntimeWarning, match="1 invalid replicate"):
        fit = svyglm([3, 0, 0, 6], None, design, family="poisson")
    assert np.isnan(fit.replicate_estimates[0]).all()
    assert np.isfinite(fit.replicate_estimates[1:]).all()


def test_all_zero_counts_can_have_a_finite_fit_without_an_intercept():
    coefficients = np.array([-1., 1., -1., 1.])
    weights = np.array([2., 1., 2., 1.])
    design = svrepdesign([[2., 3.], [1., 1.], [2., 2.], [1., 2.]], weights, mse=True)
    fit = svyglm([0] * 4, coefficients, design, family="poisson", intercept=False)
    np.testing.assert_allclose(fit.coefficients, [0.5 * np.log(2.)], atol=2e-9)
    np.testing.assert_allclose(fit.replicate_estimates[:, 0], 0.5 * np.log([2., 5. / 3.]), atol=2e-9)
