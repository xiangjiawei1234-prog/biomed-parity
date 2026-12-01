from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_glm_taylor import svyglm_taylor


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_glm_taylor"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
BY_ID = {case["id"]: case for case in CASES}


def _numeric(values):
    if values is None:
        return None
    data = np.asarray(values, dtype=object)
    return np.where(data == "NA", np.nan, data).astype(float)


def _fit(case, expected, **overrides):
    data = expected["data"]
    options = dict(
        values=_numeric(data["y"]), covariates=_numeric(data["x"]), weights=data["weights"],
        offset=data["offset"], case_weights=_numeric(data["case_weights"]), subset=data["subset"],
        psu=data["clusters"], strata=data["strata"], fpc=data["fpc"], family=case["family"],
        intercept=case.get("intercept", True), rescale=case.get("rescale", True),
        ultimate_cluster=case.get("ultimate_cluster", False), lonely_psu=case.get("lonely", "fail"),
        df_resid=np.inf if case.get("normal") else None, confidence_level=.91, epsilon=1e-12, maxit=80,
    )
    return svyglm_taylor(**(options | overrides))


def _check_case(case, expected):
    fit = _fit(case, expected)
    fields = asdict(fit)
    assert fit.family == case["family"]
    assert fit.intercept == case.get("intercept", True)
    np.testing.assert_array_equal(fit.included, expected["fit"]["included"])
    for field, target in expected["fit"].items():
        np.testing.assert_allclose(fields[field], _numeric(target), atol=5e-9, rtol=2e-8, err_msg=field)
    newdata = expected["prediction"]
    offset = newdata["offset"]
    covariates = np.empty((len(offset), 0)) if newdata["x"] is None else newdata["x"]
    for scale, shift, key in (
        ("link", None, "link"), ("response", None, "response"), ("response", offset, "response_offset"),
    ):
        target = newdata[key]
        evaluated = fit.predict(covariates, offset=shift, total=newdata["total"], type=scale, vcov=True)
        np.testing.assert_allclose(evaluated.estimate, target["estimate"], rtol=2e-10, atol=2e-10)
        np.testing.assert_allclose(evaluated.covariance, target["covariance"], rtol=2e-8, atol=2e-9)
        np.testing.assert_allclose(evaluated.standard_errors**2, np.diag(evaluated.covariance), atol=2e-15)
        pointwise = fit.predict(covariates, offset=shift, total=newdata["total"], type=scale)
        np.testing.assert_allclose(pointwise.standard_errors, evaluated.standard_errors, atol=2e-15)
        assert pointwise.covariance is None


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_recorded_survey_fit_and_prediction(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_survey_fit_and_prediction():
    process = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        check=True, capture_output=True, text=True, timeout=60,
    )
    reference = json.loads(process.stdout)["results"]
    for case in CASES:
        _check_case(case, reference[case["id"]])


def test_domain_padding_matches_a_direct_gaussian_linearization():
    weights = np.array([1.5, 2., 1., 2.5, 1., 2.])
    values = np.array([2.2, 5.2, 2.5, 7., 3.3, 6.2])
    subset = np.array([True, False, False, True, True, False])
    strata = [0, 0, 0, 1, 1, 1]
    result = svyglm_taylor(values, None, weights, strata=strata, subset=subset)
    mean = np.average(values[subset], weights=weights[subset])
    influence = np.where(subset, weights * (values - mean) / weights[subset].sum(), 0.0)
    expected = 1.5 * ((influence[:3] - influence[:3].mean())**2).sum()
    expected += 1.5 * ((influence[3:] - influence[3:].mean())**2).sum()
    np.testing.assert_allclose(result.coefficients, [mean], atol=2e-15)
    np.testing.assert_allclose(result.influence[:, 0], influence, atol=2e-15)
    np.testing.assert_allclose(result.covariance, [[expected]], atol=2e-15)
    assert result.design_df == result.residual_df == 1


def test_multistage_fpc_changes_only_the_variance():
    key = "grouped_nested_horizon"
    case, reference = BY_ID[key], EXPECTED[key]
    all_stages = _fit(case, reference)
    first_stage = _fit(case, reference, ultimate_cluster=True)
    np.testing.assert_array_equal(all_stages.coefficients, first_stage.coefficients)
    np.testing.assert_array_equal(all_stages.influence, first_stage.influence)
    assert np.all(all_stages.standard_errors > first_stage.standard_errors)


def test_weight_rescaling_preserves_taylor_variance_and_changes_naive_variance():
    case = BY_ID["gaussian_stratified_psu"]
    reference = EXPECTED[case["id"]]
    scaled = _fit(case, reference)
    raw = _fit(case, reference, rescale=False)
    np.testing.assert_allclose(scaled.coefficients, raw.coefficients, atol=2e-14)
    np.testing.assert_allclose(scaled.covariance, raw.covariance, atol=2e-14)
    count = np.mean(reference["data"]["weights"])
    np.testing.assert_allclose(scaled.naive_covariance / count, raw.naive_covariance, atol=2e-14)
    np.testing.assert_allclose(scaled.deviance * count, raw.deviance, atol=2e-12)
    np.testing.assert_allclose(scaled.dispersion * count, raw.dispersion, atol=2e-14)


def test_certainty_psu_can_have_a_sampled_second_stage():
    result = svyglm_taylor(
        [2., 3., 5., 8.], None, [1.] * 4, psu=np.column_stack(([1] * 4, [1, 2, 3, 4])),
        fpc=np.column_stack(([1.] * 4, [.5] * 4)),
    )
    assert result.covariance[0, 0] > 0.
    assert result.design_df == 0
    assert np.isnan(result.pvalues[0])


def test_true_lonely_psu_uses_requested_handling():
    case = BY_ID["lonely_removed"]
    reference = EXPECTED[case["id"]]
    with pytest.raises(ValueError, match="only one non-certainty PSU"):
        _fit(case, reference, lonely_psu="fail")
    removed = _fit(case, reference, lonely_psu="remove")
    certainty = _fit(case, reference, lonely_psu="certainty")
    np.testing.assert_array_equal(removed.covariance, certainty.covariance)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"subset": [1, 0, 1, 1]}, "Boolean mask"),
        ({"strata": [[1, 1], [1, 1], [1, 1], [1, 1]]}, "more stages"),
        ({"fpc": [0.2, 0.2, 0.2, 0.3]}, "within each stratum"),
        ({"fpc": [0.2, 0.2, np.nan, 0.2]}, "sampling fractions"),
        ({"case_weights": [1, 1, 1]}, "one row"),
        ({"case_weights": [1, 1, 1, -1]}, "nonnegative"),
        ({"case_weights": [1, 1, 1, np.nan], "na_rm": False}, "missing values"),
        ({"family": "binomial"}, "response proportions"),
    ],
)
def test_design_and_model_validation(override, message):
    with pytest.raises(ValueError, match=message):
        svyglm_taylor([1, 2, 4, 2], None, [1, 1, 1, 1], **override)


def test_prediction_offsets_and_covariates_are_checked():
    fit = svyglm_taylor([1, 2, 4, 2], [0, 1, 3, 1], [1, 1, 1, 1])
    with pytest.raises(ValueError, match="per fitted slope"):
        fit.predict()
    with pytest.raises(ValueError, match="one value per row"):
        fit.predict([0., 1.], offset=[.2, .3, .4])
    with pytest.raises(ValueError, match="type must be"):
        fit.predict([0., 1.], type="terms")
