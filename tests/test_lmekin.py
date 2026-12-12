import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from biomed_parity.lmekin import lmekin
from biomed_parity.lmekin_formula import lmekin_formula


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "lmekin"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
CASES = ("ml", "reml", "fixed", "crossed", "weighted_offset")


def _compare_satterthwaite(reference):
    data = reference["data"]
    x = np.column_stack((np.ones(len(data["x"])), data["x"], data["z"]))
    for case in reference["cases"]:
        formula_fit = lmekin_formula(case["formula"], data, method=case["method"], small_sample=True)
        groups = ["site", "lab"] if "lab" in case["formula"] else ["site"]
        blocks = [np.eye(max(data[name]))[np.asarray(data[name]) - 1] for name in groups]
        design = np.column_stack(blocks)
        kernels = []
        start = 0
        for block in blocks:
            diagonal = np.zeros(design.shape[1])
            diagonal[start:start + block.shape[1]] = 1.
            kernels.append(np.diag(diagonal))
            start += block.shape[1]
        dense = lmekin(data["y"], x, design, kernels, method=case["method"], small_sample=True)
        for fit in (dense, formula_fit.fit):
            result = fit.contrast(reference["contrasts"], null=reference["null"], confidence_level=.9)
            expected = np.asarray(case["tests"])
            actual = np.column_stack((result.estimate, result.standard_error, result.statistic,
                                      result.lower, result.upper, result.pvalue))
            np.testing.assert_allclose(actual, expected[:, [0, 1, 3, 4, 5, 6]], atol=3e-7, rtol=0)
            np.testing.assert_allclose(result.df, expected[:, 2], atol=3e-5, rtol=0)
            for hypothesis in case["joint"]:
                matrix = np.asarray(reference["contrasts"])[hypothesis["rows"]]
                test = fit.joint_test(matrix, null=hypothesis["rhs"])
                actual = [test.numerator_df, test.denominator_df, test.statistic, test.pvalue]
                np.testing.assert_allclose(actual, hypothesis["expected"], atol=3e-5, rtol=0)
            with pytest.raises(ValueError, match="inconsistent"):
                fit.joint_test([[0, 1, 0], [0, 2, 0]], null=[1, 3])


def test_gaussian_contrasts_match_saved_lmertest():
    _compare_satterthwaite(json.loads((REFERENCE / "satterthwaite.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_gaussian_contrasts_match_live_lmertest():
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "satterthwaite.R")],
                         check=True, capture_output=True, text=True, timeout=60)
    _compare_satterthwaite(json.loads(run.stdout))


def _fit(reference, case, *, hold_ratios=False, method=None, compressed=False):
    data = reference["data"]
    n = len(data["x"])
    x = np.column_stack((np.ones(n), data["x"], data["z"]))
    levels, site = np.unique(data["site"], return_inverse=True)
    z = np.eye(len(levels))[site]
    crossed = case in ("crossed", "weighted_offset")
    if crossed:
        levels, lab = np.unique(data["lab"], return_inverse=True)
        z = np.column_stack((z, z * x[:, 1:2], np.eye(len(levels))[lab]))
    ratio = [.7] if case == "fixed" else None
    if hold_ratios:
        entry = reference["cases"][case]
        ratio = np.atleast_1d(entry["variance"]) / entry["residual"]
    weighted = case == "weighted_offset"
    kernels = reference["kernels"]["crossed" if crossed else "site"]
    if compressed:
        z = sparse.csr_matrix(z)
        kernels = [sparse.csc_matrix(k) for k in kernels] if crossed else sparse.csc_matrix(kernels)
    return lmekin(data["y_crossed" if crossed else "y"], x, z, kernels,
                  method=method or ("ML" if case == "ml" else "REML"), kernel_ratios=ratio,
                  weights=data["weights"] if weighted else None, offset=data["known_offset"] if weighted else None)


def _compare(reference, case, compressed=False):
    entry = reference["cases"][case]
    native = _fit(reference, case, compressed=compressed)
    np.testing.assert_allclose(native.kernel_scales, np.atleast_1d(entry["variance"]), rtol=8e-6, atol=0)
    np.testing.assert_allclose(native.residual_variance, entry["residual"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(native.log_likelihood, entry["loglik"], atol=1e-8, rtol=0)
    common = _fit(reference, case, hold_ratios=True, compressed=compressed)
    np.testing.assert_allclose(common.coefficients, entry["beta"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(common.covariance, entry["fixed_covariance"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(common.random_effects, entry["random"], atol=1e-10, rtol=0)
    prediction = entry["prediction"]
    for target in ("fixed", "conditional", "observation"):
        random = None if target == "fixed" else prediction["z"]
        if compressed and target == "observation":
            random = sparse.csr_matrix(random)
        precision = prediction["precision"] if target == "observation" else None
        result = common.predict(prediction["x"], random, offset=prediction["offset"],
                                observation_precision=precision, confidence_level=.9)
        actual = np.column_stack((result.estimate, result.standard_error, result.lower, result.upper))
        np.testing.assert_allclose(actual, prediction[target], atol=1e-10, rtol=0)
    if case == "fixed":
        for model in (native, _fit(reference, case, method="ML")):
            result = model.predict(prediction["x"], offset=prediction["offset"], interval="t", confidence_level=.9)
            actual = np.column_stack((result.estimate, result.standard_error, result.lower, result.upper))
            np.testing.assert_allclose(actual, prediction["t"], atol=1e-10, rtol=0)
    if case == "weighted_offset":
        np.testing.assert_allclose(common.conditional_mean, entry["conditional"], atol=1e-10, rtol=0)


def _compare_formula(reference, case):
    data = reference["data"]
    entry = reference["cases"][case]
    crossed = case in ("crossed", "weighted_offset")
    weighted = case == "weighted_offset"
    formula = ("y_crossed ~ x + z + (1 + x | site) + (1 | lab)" if crossed
               else "y ~ x + z + (1 | site)")
    if weighted:
        formula += " + offset(known_offset)"
    model = lmekin_formula(formula, data, reference["kernels"]["crossed" if crossed else "site"],
                           kernel_ratios=np.atleast_1d(entry["variance"]) / entry["residual"],
                           method="ML" if case == "ml" else "REML", weights="weights" if weighted else None)
    assert model.columns == ("(Intercept)", "x", "z")
    np.testing.assert_allclose(model.fit.coefficients, entry["beta"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(model.fit.random_effects, entry["random"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(model.predict(data).estimate, model.fit.conditional_mean, atol=1e-12)
    np.testing.assert_allclose(model.predict(data, conditional=False).estimate, model.fit.marginal_mean, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_lmekin_formula_matches_recorded_r(case):
    _compare_formula(EXPECTED, case)


def _compare_nested(reference):
    data = reference["data"]
    expected = reference["cases"]["nested"]
    model = lmekin_formula("y ~ x + z + (1 | site/lab)", data, method="REML", kernel_ratios=[.6, .3])
    assert [column.split("=")[1] for column in model.random_columns] == expected["labels"]
    np.testing.assert_allclose(model.fit.coefficients, expected["beta"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(model.fit.random_effects, expected["random"], atol=1e-11, rtol=0)
    np.testing.assert_allclose(model.fit.log_likelihood, expected["loglik"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(model.predict(data).estimate, model.fit.conditional_mean, atol=1e-12)


def test_nested_gaussian_formula_matches_saved_lmekin():
    _compare_nested(EXPECTED)


def test_formula_filters_missing_and_reuses_treatment_groups():
    data = dict(EXPECTED["data"])
    data["arm"] = ["active" if value else "control" for value in data["x"]]
    data["arm"][2] = None
    data["site"] = list(data["site"])
    data["site"][8] = None
    model = lmekin_formula("y ~ arm * z + (1 | site)", data, subset=np.arange(1, 100),
                           factor_levels={"arm": ["control", "active"]})
    np.testing.assert_array_equal(model.omitted_rows, [2, 8])
    assert model.columns == ("(Intercept)", "arm=active", "z", "arm=active * z")
    with pytest.raises(ValueError, match="unknown group"):
        model.predict({"arm": ["active"], "z": [.1], "site": ["new"]})
    no_intercept = lmekin_formula("y ~ 0 + arm * z + (1 | site)", data, subset=np.arange(1, 100),
                                  factor_levels={"arm": ["control", "active"]})
    assert no_intercept.columns == ("arm=control", "arm=active", "z", "arm=active * z")
    np.testing.assert_allclose(no_intercept.fit.conditional_mean, model.fit.conditional_mean, atol=1e-7)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("compressed", [False, True])
def test_gaussian_kernel_model_matches_saved_lmekin(case, compressed):
    _compare(EXPECTED, case, compressed)


@pytest.mark.parametrize("compressed", [False, True])
def test_gaussian_kernel_model_reaches_zero_variance_boundary(compressed):
    x = np.ones((6, 1))
    z = np.repeat(np.eye(3), 2, axis=0)
    if compressed:
        z = sparse.csr_matrix(z)
    result = lmekin([-1, 1, -1, 1, -1, 1], x, z, np.eye(3), method="REML")
    np.testing.assert_array_equal(result.kernel_scales, [0.])
    np.testing.assert_array_equal(result.random_effects, [0., 0., 0.])
    np.testing.assert_allclose(result.predict(x, z).standard_error, np.sqrt(.2))
    with pytest.raises(ValueError, match="ratios to be fixed"):
        result.predict(x, interval="t")
    np.testing.assert_allclose(result.residual_variance, 6 / 5, rtol=0, atol=1e-15)


def test_gaussian_kernel_model_rejects_unidentifiable_reml_component():
    x = np.ones((6, 1))
    with pytest.raises(ValueError, match="not separately identifiable"):
        lmekin([-1, 1, -1, 1, -1, 1], x, x, [[1.]], method="REML")
    with pytest.raises(ValueError, match="not separately identifiable"):
        lmekin(np.arange(20), np.ones((20, 1)), sparse.csr_matrix(np.ones((20, 1))), sparse.eye(1), method="REML")


def test_sparse_prediction_error_matches_dense_joint_covariance():
    rng = np.random.default_rng(812)
    n = 60
    x = np.column_stack((np.ones(n), rng.normal(size=n)))
    z = np.repeat(np.eye(15), 4, axis=0)
    y = rng.normal(size=n)
    dense = lmekin(y, x, z, np.eye(15), kernel_ratios=[.7])
    compressed = lmekin(y, x, z, sparse.eye(15), kernel_ratios=[.7])
    expected = dense.prediction_error_covariance
    np.testing.assert_allclose(compressed.prediction_error_covariance @ np.eye(len(expected)), expected, atol=1e-12)
    np.testing.assert_allclose(compressed.predict(x, sparse.csr_matrix(z)).standard_error,
                               dense.predict(x, z).standard_error, atol=1e-12)


def test_sparse_balanced_reml_matches_closed_form_and_all_row_prediction():
    groups, repeats = 5000, 4
    rng = np.random.default_rng(812)
    response = rng.normal(size=(groups, 1)) + rng.normal(size=(groups, repeats))
    rows = np.arange(response.size)
    random = sparse.csr_matrix((np.ones(len(rows)), (rows, rows // repeats)), shape=(len(rows), groups))
    fixed = np.ones((len(rows), 1))
    fit = lmekin(response.ravel(), fixed, random, sparse.eye(groups), method="REML")
    means = response.mean(axis=1)
    noise = response.var(axis=1, ddof=1).mean()
    between = means.var(ddof=1) - noise / repeats
    shrinkage = between / (between + noise / repeats)
    np.testing.assert_allclose(fit.kernel_scales, [between], rtol=1e-6)
    np.testing.assert_allclose(fit.residual_variance, noise, rtol=1e-6)
    predicted = fit.predict(fixed, random)
    expected = means.mean() + shrinkage * (means - means.mean())
    np.testing.assert_allclose(predicted.estimate, np.repeat(expected, repeats), atol=1e-6)
    error = (noise / repeats) * (shrinkage + (1 - shrinkage) / groups)
    np.testing.assert_allclose(predicted.standard_error, np.sqrt(error), rtol=1e-6)


@pytest.mark.parametrize("explicit", [False, True], ids=["cran", "explicit-design"])
@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_gaussian_kernel_model_matches_live_lmekin(explicit):
    name = "BIOMED_LMEKIN_REFERENCE_LIB" if explicit else "BIOMED_COXME_REFERENCE_LIB"
    library = os.environ.get(name)
    if not library:
        pytest.skip(f"set {name} to the appropriate coxme R library")
    paths = os.pathsep.join(filter(None, (library, os.environ.get("R_LIBS_USER"))))
    arguments = ["--explicit-design"] if explicit else []
    run = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), *arguments], check=True,
                         capture_output=True, text=True, env=dict(os.environ, R_LIBS_USER=paths))
    reference = json.loads(run.stdout)
    _compare_nested(reference)
    ml = {key: value for key, value in reference["cases"]["ml"].items() if key != "prediction"}
    assert reference["cases"]["weighted_raw"] == reference["cases"]["offset_raw"] == ml
    for case in CASES if explicit else CASES[:3]:
        _compare(reference, case)
        _compare(reference, case, compressed=True)
        _compare_formula(reference, case)
