import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.fine_gray import fine_gray

HERE = Path(__file__).resolve().parents[1] / "validation" / "fine_gray"
DATA = json.loads((HERE / "cox.json").read_text())


def _compare(ref):
    for i, expected in enumerate([*ref["fixed"], ref["varying"]]):
        case = DATA["cases"][min(i, 3)]
        options = dict(cengroup=DATA["group"] if case["stratified"] else None, gtol=1e-11)
        z = np.asarray(DATA["z"])[:, 1] if i == 4 else None
        if z is not None:
            options.update(cov2=z, tf=np.log1p)
        args = case["time"], DATA["status"], DATA["x"]
        original = fine_gray(*args, **options)
        for mode in ("full", "conservative"):
            fit = fine_gray(*args, **options, km_variance="case_weight",
                            conservative=mode == "conservative", influence=True)
            np.testing.assert_array_equal(fit.coefficients, original.coefficients)
            for values, name in ((fit.coefficients, "beta"), (fit.information, "information"),
                                 (fit.jumps, "jumps"), (fit.covariance, mode)):
                np.testing.assert_allclose(values, expected[name], rtol=0, atol=1e-9)
            prediction = fit.predict_se(DATA["x"][:1], cov2=z[:1] if i == 4 else None)
            np.testing.assert_allclose(np.r_[fit.baseline_se, prediction[0]], expected[mode+"_se"], atol=1e-9, rtol=0)
            row = np.r_[fit.coefficient_influence[0], fit.baseline_influence[0]]
            np.testing.assert_allclose(row, expected[mode+"_row"][:len(row)], atol=1e-9, rtol=0)


def test_case_weight_snapshot():
    _compare(json.loads((HERE / "km-independent.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_case_weight_live():
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "cox-independent.R"), str(HERE / "cox.json"), "--km"],
                            capture_output=True, text=True, check=True, timeout=120)
    _compare(json.loads(result.stdout))


@pytest.mark.parametrize("piecewise", [False, True])
def test_km_streaming(piecewise):
    case = DATA["cases"][3]
    args = case["time"], DATA["status"], DATA["x"]
    options = dict(cengroup=DATA["group"], km_variance="case_weight")
    z = np.array(DATA["z"])[:, 1] if piecewise else None
    if piecewise:
        options.update(cov2=z, tf=lambda t: (t >= .3).astype(float))
    dense = fine_gray(*args, influence=True, **options)
    stream = fine_gray(*args, influence="stream", **options)
    grid = [1., -.1, .3, 1.]
    profile = dict(cov2=z[:2] if piecewise else None)
    np.testing.assert_allclose(stream.predict_se(DATA["x"][:2], grid, **profile),
                               dense.predict_se(DATA["x"][:2], grid, **profile), atol=1e-12)
    np.testing.assert_allclose(stream.baseline_se, dense.baseline_se, atol=1e-12)


def test_km_case_weights_without_censoring():
    status = np.where(np.array(DATA["status"]) == 0, 2, DATA["status"])
    args = DATA["cases"][0]["time"], status, DATA["x"]
    case = fine_gray(*args, km_variance="case_weight", influence=True)
    np.testing.assert_allclose(case.covariance, fine_gray(*args).covariance, atol=1e-12)
    with pytest.raises(ValueError, match="km_variance"):
        fine_gray(*args, km_variance="case_weight", censoring_covariates=DATA["z"])
