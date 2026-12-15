import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rms_ordinal_calibration import _km, calibrate_ordinal

REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal_calibration"
DATA = json.loads((REFERENCE / "expected.json").read_text())


def _check(d, case):
    plan = (dict(method="crossvalidation", n_resamples=4, fold_order=d["order"], radius=8)
            if case["cv"] else dict(bootstrap_indices=d["indices"]))
    window = dict(case.get("window") or {})
    if "eps" in window:
        plan["radius"] = window.pop("eps")
    plan.update(window)
    result = calibrate_ordinal(
        d["x"], d["lower"] if case["right"] else d["time"], 1,
        None if case["automatic"] else d["grid"], event=d["event"] if case["right"] else None,
        terms={"a": [0], "b": [1]} if case["bw"] else None, aics=12,
        family=case["family"], smoother=case["smoother"], what=case["what"], **plan,
    )
    assert not result.failed_replicates
    np.testing.assert_array_equal(result.bootstrap_kept, case["kept"])
    np.testing.assert_allclose(result.predicted, case["fitted"], atol=1e-9, rtol=0)
    actual = np.column_stack((result.grid, result.original, result.training, result.test, result.lower,
                              result.upper, result.optimism, result.corrected, result.counts,
                              result.calibrated, result.calibrated_corrected))
    np.testing.assert_allclose(actual, np.asarray(case["curve"], dtype=float), atol=1e-8, rtol=0)


@pytest.mark.parametrize("case", DATA["cases"])
def test_ordinal_calibration(case):
    _check(DATA, case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_calibrate_orm_live():
    replay = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")],
                            text=True, capture_output=True, check=True)
    d = json.loads(replay.stdout)
    for case in d["cases"]:
        _check(d, case)


def test_km_tied_censoring_and_horizon():
    time = np.array([1., 2., 2., 3., 4.])
    event = np.array([True, True, False, True, False])
    assert _km(time, event, 2.) == pytest.approx(.8 * .75)
    assert _km(time, event, 3.) == pytest.approx(.8 * .75 * .5)


def test_unavailable_predictions_and_failed_draws():
    rows = [[0] * len(DATA["time"]), *DATA["indices"][:2]]
    result = calibrate_ordinal(DATA["x"], DATA["time"], 1, [.001, .5, .999],
                               bootstrap_indices=rows, confidence=None)
    assert result.failed_replicates == (0,)
    assert result.lower is result.upper is None
    np.testing.assert_array_equal(result.counts, [0, 2, 0])
    assert np.isnan(result.corrected[[0, 2]]).all()


@pytest.mark.parametrize("options", [
    dict(event=[0] * 160), dict(grid=[1.2]), dict(smoother="unknown"), dict(what="bad"),
    dict(space="x", xlim=[8, 9], radius=.01), dict(space="x", varyeps=True),
    dict(space="other"), dict(xinc=0), dict(nignore=-1), dict(xlim=[0, 2]),
    dict(space="x", xlim=[3, 1]), dict(span=0), dict(bass=11), dict(radius=True),
    dict(radius=0), dict(confidence=0), dict(terms={"a": [0], "b": [1]}, aics=1e6),
])
def test_invalid_calibration_inputs(options):
    with pytest.raises(ValueError):
        calibrate_ordinal(DATA["x"], DATA["time"], 1, **options)
