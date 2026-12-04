from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.chained_imputation import ChainedImputations
from biomed_parity.imputation_diagnostics import imputation_convergence


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "imputation_convergence"
REFERENCE = json.loads((FIXTURES / "expected.json").read_text())


def _numeric(values):
    raw = np.asarray(values, dtype=object)
    return np.where(raw == "NA", np.nan, raw).astype(float)


def _fixture(reference):
    return ChainedImputations(np.empty((0, 0, 0)), _numeric(reference["means"]), _numeric(reference["variances"]),
                              np.empty((0, 0), dtype=bool))


def _check(reference, parameter):
    result = imputation_convergence(_fixture(reference), parameter=parameter)
    expected = reference[parameter]
    np.testing.assert_array_equal(result.iterations, np.arange(1, 14))
    for name in ("autocorrelation", "psrf"):
        np.testing.assert_allclose(getattr(result, name), _numeric(expected[name]), atol=3e-13, rtol=0)


@pytest.mark.parametrize("parameter", ["mean", "sd"])
def test_imputation_convergence_matches_r_snapshot(parameter):
    _check(REFERENCE, parameter)


def test_imputation_convergence_selects_diagnostics_and_validates_chain_length():
    source = _fixture(REFERENCE)
    ac = imputation_convergence(source, diagnostic="ac")
    gr = imputation_convergence(source, diagnostic="gr")
    assert ac.psrf is None
    assert gr.autocorrelation is None
    np.testing.assert_allclose(gr.psrf, imputation_convergence(source, diagnostic="psrf").psrf)
    with pytest.raises(ValueError, match="two chains and three iterations"):
        imputation_convergence(replace(source, chain_mean=source.chain_mean[:1]))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_imputation_convergence_matches_live_r():
    installed = subprocess.run(["Rscript", "--vanilla", "-e", 'quit(status = as.integer(!requireNamespace("rstan", quietly = TRUE)))'],
                               capture_output=True, timeout=30)
    if installed.returncode:
        pytest.skip("rstan is required for the live mice convergence comparison")
    output = subprocess.check_output(["Rscript", str(FIXTURES / "oracle.R")], text=True, timeout=60)
    reference = json.loads(output)
    for parameter in ("mean", "sd"):
        _check(reference, parameter)
