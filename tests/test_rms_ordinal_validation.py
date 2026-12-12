import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.rms_ordinal_validation import validate_ordinal

REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rms_ordinal_validation"
DATA = json.loads((REFERENCE / "expected.json").read_text())
TERMS = {"marker": [0], "age": [1], "noise": [2]}


def _check(data, case):
    result = validate_ordinal(data["x"], data["y"], family=case["family"], terms=TERMS if case["bw"] else None,
                              bootstrap_indices=case["indices"], cluster=case["cluster"], confidence=.9)
    scores = result.validation
    assert not scores.failed_replicates
    assert scores.metric_names == tuple(case["names"])
    np.testing.assert_array_equal(result.bootstrap_kept, case["kept"])
    actual = np.column_stack((scores.original, scores.training, scores.test, scores.optimism, scores.corrected,
                              scores.lower, scores.upper, scores.counts))
    np.testing.assert_allclose(actual, case["scores"], rtol=0, atol=1e-8)


@pytest.mark.parametrize("case", DATA["cases"], ids=lambda c: c["family"] + ("-selected" if c["bw"] else ""))
def test_validate_ordinal_matches_rms(case):
    _check(DATA, case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_validate_ordinal_live_rms():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R")], check=True,
                            text=True, capture_output=True)
    data = json.loads(result.stdout)
    for case in data["cases"]:
        _check(data, case)


def test_ordinal_intercepts_only():
    fit = validate_ordinal(DATA["x"], DATA["y"], terms=TERMS, aics=1e6, n_resamples=6, seed=34)
    assert not fit.bootstrap_kept.any()
    scores = fit.validation
    np.testing.assert_array_equal(scores.counts, [6, 6, 6, 0, 6, 6])
    assert np.isnan(scores.corrected[3])
    np.testing.assert_allclose(scores.corrected[[0, 1, 2, 4]], 0., atol=1e-12)
    y = np.asarray(DATA["y"])
    threshold = max(2, int(np.median(y)))
    assert scores.original[-1] == pytest.approx(abs(np.mean(y >= threshold) - .5))


def test_ordinal_order_and_degenerate_draw():
    labels = ["poor", "fair", "good", "excellent"]
    y = np.array(labels)[np.asarray(DATA["y"]) - 1]
    draws = [np.zeros(len(y), dtype=int), *DATA["cases"][0]["indices"][:3]]
    result = validate_ordinal(DATA["x"], y, levels=labels, bootstrap_indices=draws)
    assert result.validation.failed_replicates == (0,)
    np.testing.assert_allclose(result.validation.original, np.asarray(DATA["cases"][0]["scores"])[:, 0], atol=1e-8)
