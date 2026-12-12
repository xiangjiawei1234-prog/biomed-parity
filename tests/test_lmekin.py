import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.lmekin import lmekin


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "lmekin"
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())
CASES = ("ml", "reml", "fixed", "crossed", "weighted_offset")


def _fit(reference, case, *, hold_ratios=False, method=None):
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
    return lmekin(data["y_crossed" if crossed else "y"], x, z, reference["kernels"]["crossed" if crossed else "site"],
                  method=method or ("ML" if case == "ml" else "REML"), kernel_ratios=ratio,
                  weights=data["weights"] if weighted else None, offset=data["known_offset"] if weighted else None)


def _compare(reference, case):
    entry = reference["cases"][case]
    native = _fit(reference, case)
    np.testing.assert_allclose(native.kernel_scales, np.atleast_1d(entry["variance"]), rtol=8e-6, atol=0)
    np.testing.assert_allclose(native.residual_variance, entry["residual"], atol=2e-6, rtol=0)
    np.testing.assert_allclose(native.log_likelihood, entry["loglik"], atol=1e-8, rtol=0)
    common = _fit(reference, case, hold_ratios=True)
    np.testing.assert_allclose(common.coefficients, entry["beta"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(common.covariance, entry["fixed_covariance"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(common.random_effects, entry["random"], atol=1e-10, rtol=0)
    prediction = entry["prediction"]
    for target in ("fixed", "conditional", "observation"):
        random = None if target == "fixed" else prediction["z"]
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


@pytest.mark.parametrize("case", CASES)
def test_gaussian_kernel_model_matches_saved_lmekin(case):
    _compare(EXPECTED, case)


def test_gaussian_kernel_model_reaches_zero_variance_boundary():
    x = np.ones((6, 1))
    z = np.repeat(np.eye(3), 2, axis=0)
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
    ml = {key: value for key, value in reference["cases"]["ml"].items() if key != "prediction"}
    assert reference["cases"]["weighted_raw"] == reference["cases"]["offset_raw"] == ml
    for case in CASES if explicit else CASES[:3]:
        _compare(reference, case)
