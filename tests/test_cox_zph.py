import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.cox_zph import cox_zph

REF = Path(__file__).resolve().parents[1] / "validation" / "cox_zph"
CASES = json.loads((REF / "expected.json").read_text())


def _check(d, fixed=False):
    terms = {"x": [0], "group": [1, 2]} if d["grouped"] else {"x": [0], "group2": [1], "group3": [2]}
    result = cox_zph(d["time"], d["event"], d["design"], entry=d["entry"], weights=d["weight"],
                     offset=d["offset"], strata=d["strata"], ties=d["ties"], eps=d["eps"],
                     transform=np.sqrt if d["transform"] == "sqrt" else d["transform"],
                     terms=terms, singledf=d["single"], global_test=d["global"],
                     coefficients=d["beta"] if fixed else None)
    assert result.labels == tuple(d["rows"])
    for actual, key in ((result.coefficients, "beta"), (result.table, "table"),
                        (result.transformed, "x"), (result.time, "times"),
                        (result.residuals, "y"), (result.variance, "var")):
        np.testing.assert_allclose(actual, np.asarray(d[key], dtype=float), atol=1e-9, rtol=0)
    np.testing.assert_array_equal(np.asarray(d["time"])[result.rows], result.time)
    if d["site"] is not None:
        np.testing.assert_array_equal(result.strata, d["site"])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("fixed", [True, False])
def test_cox_zph(case, fixed):
    _check(case, fixed)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live():
    run = subprocess.run(["Rscript", "--vanilla", str(REF / "oracle.R")],
                         text=True, capture_output=True, check=True)
    for case in json.loads(run.stdout):
        _check(case)


def test_one_slope_transform_invariance():
    d = CASES[0]
    x = np.asarray(d["design"])[:, :1]
    a = cox_zph(d["time"], d["event"], x, transform="identity")
    b = cox_zph(d["time"], d["event"], x, transform=lambda t: 3*t+4)
    np.testing.assert_allclose(a.table, b.table, atol=1e-12)
    np.testing.assert_array_equal(a.table[0], a.table[1])
    assert a.residuals.shape == (sum(d["event"]), 1)


@pytest.mark.parametrize("options", [dict(transform="bad"), dict(transform=lambda t: t*0),
                                      dict(terms={"a": [0, 0, 2]}), dict(terms={"a": [1]}),
                                      dict(terms={"GLOBAL": [0, 1, 2]}), dict(eps=0),
                                      dict(weights=[1, 0]), dict(ties="exact"), dict(offset=[1]),
                                      dict(coefficients=[1, 2]), dict(entry=CASES[0]["time"])])
def test_invalid(options):
    d = CASES[0]
    with pytest.raises(ValueError):
        cox_zph(d["time"], d["event"], d["design"], **options)
