import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar import royston_parmar, royston_parmar_basis_transform, royston_parmar_quantile


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_splines2ns"
FIXTURE = json.loads((REFERENCE / "expected.json").read_text())


def _compare(case):
    opts = {name: case[name] for name in ("knots", "scale", "timescale")}
    fit = royston_parmar(case["time"], case["gamma"], spline="splines2ns", **opts)
    for name, reference in case["expected"].items():
        expected = np.asarray(reference, dtype=float)
        valid = np.isfinite(expected)
        np.testing.assert_allclose(getattr(fit, name)[valid], expected[valid], atol=1.1e-13, rtol=5e-13)
        assert np.isneginf(getattr(fit, name)[~valid]).all()
    quantiles = royston_parmar_quantile(case["probability"], case["gamma"], spline="splines2ns",
                                      lower_tail=case.get("lower_tail", True), log_p=case.get("log_p", False), **opts)
    np.testing.assert_allclose(quantiles, case["quantile"], atol=1.1e-13, rtol=2e-13)
    matrix = royston_parmar_basis_transform(case["knots"])
    if "transform_to_rp" in case:
        np.testing.assert_allclose(matrix, case["transform_to_rp"], atol=1e-14, rtol=3e-13)
    beta = np.einsum("...ij,...j->...i", matrix, case["gamma"])
    np.testing.assert_allclose(beta, case["rp_gamma"], atol=1e-14, rtol=3e-13)
    inverse = royston_parmar_basis_transform(case["knots"], source="rp", target="splines2ns")
    np.testing.assert_allclose(np.einsum("...ij,...j->...i", inverse, beta), case["gamma"], atol=4e-13, rtol=0)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_splines2ns_matches_recorded_flexsurv(case):
    _compare(case)


def test_row_specific_splines2ns_parameters_and_knots():
    _compare(FIXTURE["rowwise"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_live_flexsurv_splines2ns():
    env = os.environ.copy()
    optional_lib = env.get("BIOMED_FLEXSURV_REFERENCE_LIB")
    if optional_lib:
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, [optional_lib, env.get("R_LIBS_USER")]))
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            env=env, capture_output=True, text=True, timeout=30)
    if result.returncode == 77:
        pytest.skip("flexsurv 2.4.0 or later exposes the splines2ns reference")
    result.check_returncode()
    reference = json.loads(result.stdout)
    for case in [*reference["cases"], reference["rowwise"]]:
        _compare(case)


def test_invalid_spline_arguments():
    with pytest.raises(ValueError, match="spline basis"):
        royston_parmar([1.], [0, 1], spline="unknown")
    with pytest.raises(ValueError, match="strictly increasing"):
        royston_parmar_basis_transform([0, 4, 4])
    with pytest.raises(ValueError, match="finite"):
        royston_parmar([1.], [np.inf, 1], spline="splines2ns")
