import json
import os
from pathlib import Path
import subprocess
import warnings

import numpy as np
import pytest

from biomed_parity.roc_bootstrap import roc_auc
from biomed_parity.roc_venkatraman import (
    IndependentROCPermutations,
    PairedROCPermutations,
    venkatraman_roc_test,
)


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "roc_venkatraman"
CASES = json.loads((FIXTURES / "cases.json").read_text())
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())["cases"]


def _check_case(case, expected):
    constructor = PairedROCPermutations if case["paired"] else IndependentROCPermutations
    permutations = constructor(**expected["plan"])
    options = dict(
        labels_2=case.get("labels_2"), paired=case["paired"], direction_1=case.get("direction_1", "<"),
        direction_2=case.get("direction_2", "<"), ties_method=case["ties"], permutations=permutations,
    )
    references = {"proc": expected}
    if "pooled" in expected:
        references["pooled"] = expected["pooled"]
    for convention, reference in references.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = venkatraman_roc_test(
                case["labels"], case["scores_1"], case["scores_2"], unpaired_prevalence=convention, **options,
            )
        assert bool(caught) == reference["direction_warning"]
        if caught:
            assert "different directions" in str(caught[0].message)
        assert result.paired == case["paired"]
        assert result.n_permutations == case["permutations"]
        assert result.case_fraction == reference.get("case_fraction")
        atol = 0.0 if case["paired"] else 3e-16
        assert result.statistic == pytest.approx(reference["statistic"], rel=0, abs=atol)
        np.testing.assert_allclose(result.permutation_statistics, reference["permutation_statistics"], rtol=0, atol=atol)
        assert result.p_value == reference["p_value"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_rank_permutations_against_proc_snapshot(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_proc_whole_curve_comparisons():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        check=True, capture_output=True, text=True, timeout=30,
    )
    cases = json.loads(run.stdout)["cases"]
    for case in CASES:
        _check_case(case, cases[case["id"]])


def test_whole_curve_can_differ_at_the_same_auc():
    labels = [0, 0, 0, 1, 1, 1]
    first = [1, 3, 5, 2, 4, 6]
    second = [1, 2, 6, 3, 4, 5]
    assert roc_auc(labels, first) == roc_auc(labels, second)
    jitter = np.full((3, 6), 0.5)
    swaps = [[0] * 6, [1] * 6, [1, 1, 0, 0, 1, 1]]
    result = venkatraman_roc_test(labels, first, second, permutations=PairedROCPermutations(swaps, jitter, jitter))
    assert result.statistic == 4
    np.testing.assert_array_equal(result.permutation_statistics, [4, 4, 0])
    assert result.p_value == 2 / 3


def test_paired_random_ties_and_permutations_are_reproducible():
    case = CASES[3]
    options = {"n_permutations": 17, "random_state": 27, "ties_method": "random"}
    first = venkatraman_roc_test(case["labels"], case["scores_1"], case["scores_2"], **options)
    second = venkatraman_roc_test(case["labels"], case["scores_1"], case["scores_2"], **options)
    np.testing.assert_array_equal(first.permutation_statistics, second.permutation_statistics)
    assert first.statistic == second.statistic and first.p_value == second.p_value


def test_pooled_fraction_and_observed_statistic_are_order_invariant():
    case = CASES[4]
    labels_1, labels_2, first, second = (case[name] for name in ("labels", "labels_2", "scores_1", "scores_2"))
    options = {"unpaired_prevalence": "pooled", "n_permutations": 3, "random_state": 384}
    left = venkatraman_roc_test(labels_1, first, second, labels_2=labels_2, **options)
    right = venkatraman_roc_test(labels_2, second, first, labels_2=labels_1, **options)
    assert left.statistic == right.statistic
    assert left.case_fraction == right.case_fraction == 9 / 16
    compatible = venkatraman_roc_test(labels_2, second, first, labels_2=labels_1, n_permutations=3, random_state=384)
    assert compatible.case_fraction == 9 / 14
    assert compatible.statistic != right.statistic


def test_same_reversed_direction_retains_rank_convention():
    case = CASES[2]
    options = {"n_permutations": 11, "random_state": 7, "ties_method": "last"}
    ordinary = venkatraman_roc_test(case["labels"], case["scores_1"], case["scores_2"], **options)
    reversed_direction = venkatraman_roc_test(
        case["labels"], case["scores_1"], case["scores_2"], direction_1=">", direction_2=">", **options,
    )
    assert ordinary.statistic == reversed_direction.statistic
    np.testing.assert_array_equal(ordinary.permutation_statistics, reversed_direction.permutation_statistics)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (dict(labels_2=[1, 0, 0, 1], paired=True), "identical labels"),
        (dict(n_permutations=True), "positive integer"),
        (dict(ties_method="ordinal"), "ties_method"),
        (dict(permutations=PairedROCPermutations([[0, 1, 1, 2]], [[0.5] * 4], [[0.5] * 4])), "swap"),
        (dict(permutations=PairedROCPermutations([[0] * 4], [[0.5] * 4], [[0.5] * 4]), n_permutations=2),
         "match the supplied plans"),
        (dict(permutations=PairedROCPermutations([[0] * 4], [[0.5] * 4], [[0.5] * 4]), ties_method="random"),
         "tie-breaker matrix"),
        (dict(permutations=PairedROCPermutations([[0] * 4], [[0.5] * 4], [[0.5] * 4]), random_state=2),
         "mutually exclusive"),
    ],
)
def test_invalid_whole_curve_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        venkatraman_roc_test([0, 1, 0, 1], [4, 2, 3, 1], [3, 2, 1, 4], **options)


def test_unpaired_pools_require_each_rank_once():
    plan = IndependentROCPermutations([[1, 1, 2, 3]], [[0, 1, 2, 3]], [[0.5] * 4], [[0.5] * 4])
    with pytest.raises(ValueError, match="control_order"):
        venkatraman_roc_test([0, 1, 0, 1], [4, 2, 3, 1], [3, 2, 1, 4], paired=False, permutations=plan)


def test_curve_requires_controls_and_cases():
    with pytest.raises(ValueError, match="contain cases and controls"):
        venkatraman_roc_test([0, 0], [1, 2], [3, 4], n_permutations=3)
