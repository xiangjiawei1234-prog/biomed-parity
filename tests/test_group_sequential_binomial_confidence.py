from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.stats import beta, binomtest

from biomed_parity.group_sequential_binomial_confidence import (
    _bernstein_roots,
    binomial_terminal_confidence_set,
)


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_binomial_inference"
CASES = json.loads((REFERENCE / "expected-confidence-sets.json").read_text())["cases"]
ORDERINGS = ("stagewise", "mle", "score", "signed_likelihood")


def _check(case):
    result = binomial_terminal_confidence_set(
        np.atleast_1d(case["sizes"]), np.atleast_1d(case["lower"]), np.atleast_1d(case["upper"]),
        stage=case["stage"], count=case["count"], confidence_level=case["level"],
        ordering=case["ordering"], alternative=case["alternative"],
    )
    assert result.ordering == case["ordering"]
    assert result.estimate == case["count"] / np.atleast_1d(case["sizes"])[case["stage"] - 1]
    np.testing.assert_allclose(result.intervals, case["intervals"], rtol=0, atol=2e-12)
    if case["id"] in ("score_singleton", "score_median_singleton"):
        assert result.intervals == ((2 / 3, 2 / 3),)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_terminal_confidence_set_matches_saved_r(case):
    _check(case)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1")
def test_terminal_confidence_set_matches_live_enumeration():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "confidence-sets.R")],
                            check=True, capture_output=True, text=True)
    for case in json.loads(result.stdout)["cases"]:
        _check(case)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_fixed_look_reduces_to_clopper_pearson(ordering):
    result = binomial_terminal_confidence_set([19], [-1], [20], stage=1, count=6, ordering=ordering)
    expected = binomtest(6, 19).proportion_ci()
    np.testing.assert_allclose(result.intervals, [(expected.low, expected.high)], rtol=0, atol=2e-12)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_fixed_look_median_set_contains_the_two_beta_medians(ordering):
    result = binomial_terminal_confidence_set([19], [-1], [20], stage=1, count=6, ordering=ordering,
                                              confidence_level=0)
    expected = [(beta.ppf(.5, 6, 14), beta.ppf(.5, 7, 13))]
    assert result.confidence_level == 0
    np.testing.assert_allclose(result.intervals, expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("ordering", ORDERINGS)
def test_confidence_set_covers_at_least_nominal_probability(ordering):
    sizes, lower, upper = [3, 7], [0, -1], [3, 8]
    samples = Counter()
    for bits in product((0, 1), repeat=sizes[-1]):
        interim = sum(bits[:sizes[0]])
        terminal = (1, interim) if interim in (0, 3) else (2, sum(bits))
        samples[terminal, sum(bits)] += 1
    sets = {
        (stage, count): binomial_terminal_confidence_set(
            sizes, lower, upper, stage=stage, count=count, ordering=ordering, confidence_level=.8,
        ).intervals
        for (stage, count), _ in samples
    }
    for p in np.linspace(0, 1, 51):
        coverage = sum(
            frequency * p**total * (1 - p)**(sizes[-1] - total)
            for (terminal, total), frequency in samples.items()
            if any(left <= p <= right for left, right in sets[terminal])
        )
        assert coverage >= .8 - 2e-14


@pytest.mark.parametrize(("coefficients", "locations"), [
    ([3 / 16, -5 / 16, 3 / 16], [.25, .75]),
    ([.25, -.25, .25], [.5]),
])
def test_bernstein_subdivision_resolves_multiple_and_touching_roots(coefficients, locations):
    def value(p):
        return coefficients[0] * (1 - p)**2 + 2 * coefficients[1] * p * (1 - p) + coefficients[2] * p**2

    roots = _bernstein_roots(np.asarray(coefficients), value, .125, .875)
    np.testing.assert_allclose(sorted(roots), locations, rtol=0, atol=3e-14)
