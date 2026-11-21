import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.royston_parmar_regression import fit_royston_parmar, royston_parmar_knots


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "royston_parmar_knots"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _inputs(case):
    i = np.arange(1, 71)
    x = ((i * 7) % 23 - 11) / 10
    time = np.exp(1.3 + 0.2 * x + 0.55 * np.sin(3 * i))
    event = i % 5 > 0
    entry = time * (i % 6) / 20 if case.get("entry") else None
    weights = None
    if case.get("weighted"):
        weights = 1 + (i * 11 % 9) / 6
    if not case.get("interval"):
        left, right = time, np.where(event, time, np.inf)
    else:
        left = np.floor(time * 4) / 4
        right = np.where(event, left + 0.25, np.inf)
        if case["interval"] == "mixed":
            exact = event & (i % 3 != 0)
            left[exact] = right[exact] = time[exact]
            left[[2, 11, 35]] = -np.inf
            right[[2, 11, 35]] = time[[2, 11, 35]] + 0.25
    return left, right, x, entry, weights


def _check(case, reference):
    left, right, design, entry, weights = _inputs(case)
    opts = dict(n_internal_knots=case["k"], timescale=case["timescale"], weights=weights)
    knots = royston_parmar_knots(left, right, **opts)
    np.testing.assert_allclose(knots, reference["knots"], rtol=0, atol=4e-14)
    fit = fit_royston_parmar(left, right, design, entry=entry, **opts)
    np.testing.assert_array_equal(fit.knots, knots)
    np.testing.assert_allclose(np.r_[fit.gamma, fit.coefficients], reference["coefficient"],
                               rtol=2e-6, atol=1e-6)
    np.testing.assert_allclose(fit.log_likelihood, reference["likelihood"], rtol=0, atol=5e-9)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_knots_and_fitted_likelihood_match_flexsurv(case):
    _check(case, EXPECTED["results"][case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_knots_match_live_flexsurv():
    result = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=90,
    )
    references = json.loads(result.stdout)["results"]
    for case in CASES:
        _check(case, references[case["id"]])


def test_log_time_boundary_fallback_and_repeated_knots():
    with pytest.raises(ValueError, match="two finite boundary_knots"):
        royston_parmar_knots([0, 1], [1, 3], n_internal_knots=1)
    config = dict(n_internal_knots=1, boundary_knots=[-3, 3])
    observed = royston_parmar_knots([-np.inf, 1, 2], [1, 3, 4], **config)
    np.testing.assert_allclose(observed, [-3, (np.log(2) + np.log(3)) / 2, 3])
    with pytest.raises(ValueError, match="strictly increase"):
        royston_parmar_knots([1, 2, 2, 2, 3], [1, 2, 2, 2, 3], n_internal_knots=3)
    times = np.array([1, 2, 3, 4, 5])
    weights = np.array([1, 2, 0, 2, 1])
    expanded = np.repeat(times, np.rint(len(times) * 100 * weights / weights.sum()).astype(int))
    weighted = royston_parmar_knots(times, times, n_internal_knots=1, timescale="identity", weights=weights)
    np.testing.assert_array_equal(weighted, [1, np.median(expanded), 5])
