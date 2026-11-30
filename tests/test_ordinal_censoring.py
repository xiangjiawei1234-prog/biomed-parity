import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.ordinal_censoring import encode_censored_ordinal
from biomed_parity.rms_ordinal import fit_ordinal


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "ordinal_censoring"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _assert_reference(case, expected):
    lower, upper = np.asarray(expected["input"], dtype=float).T
    encoding = encode_censored_ordinal(lower, upper, precision=case["precision"], consolidate=case["consolidate"])
    for name in ("support_lower", "support_upper", "lower_codes", "upper_codes", "left_censored", "right_censored"):
        np.testing.assert_array_equal(getattr(encoding, name), expected[name], err_msg=f"{case['id']}.{name}")
    np.testing.assert_allclose(encoding.survival, expected["survival"], atol=2e-13, rtol=0)
    assert encoding.converged
    if expected["fit"] is not None:
        covariates = np.asarray(expected["predictor"])[:, None]
        for name, convention in (("rms", "rms_8.2-1"), ("open", "open")):
            fit = fit_ordinal(covariates, encoding, censoring_convention=convention)
            np.testing.assert_allclose(np.r_[fit.intercepts, fit.coefficients], expected["fit"][name]["parameters"],
                                       atol=8e-8, rtol=0)
            assert fit.log_likelihood == pytest.approx(expected["fit"][name]["log_likelihood"], abs=1e-10, rel=0)
            assert fit.levels == tuple(encoding.support_lower.tolist())


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_ordinal_support_matches_recorded_r(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_ordinal_support_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        _assert_reference(case, live[case["id"]])


def test_consolidating_changes_support_labels_but_preserves_observation_memberships():
    lower, upper = np.asarray(EXPECTED["zero_mass_consolidated"]["input"], dtype=float).T
    initial = encode_censored_ordinal(lower, upper, consolidate=False)
    reduced = encode_censored_ordinal(lower, upper)
    np.testing.assert_array_equal(initial.support_lower, [0, 2, 10, 16])
    np.testing.assert_array_equal(reduced.support_lower, [0, 2, 16])
    np.testing.assert_array_equal(reduced.support_upper, [0, 10, 16])
    assert initial.mass[1] < 1e-7
    assert reduced.upper_codes[-4] == 0
    assert reduced.lower_codes[-3] == reduced.upper_codes[-3] == 1
    order = np.random.default_rng(966).permutation(len(lower))
    reordered = encode_censored_ordinal(lower[order], upper[order])
    np.testing.assert_array_equal(reordered.lower_codes, reduced.lower_codes[order])
    np.testing.assert_array_equal(reordered.upper_codes, reduced.upper_codes[order])
    np.testing.assert_allclose(reordered.mass, reduced.mass, atol=1e-14, rtol=0)


def test_fully_censored_model_can_fit_when_intervals_identify_categories():
    encoding = encode_censored_ordinal([-np.inf, 2, 2], [0, np.inf, np.inf])
    np.testing.assert_array_equal(encoding.support_lower, [-np.inf, 3.])
    np.testing.assert_array_equal(encoding.support_upper, [-1., np.inf])
    np.testing.assert_allclose(encoding.mass, [1 / 3, 2 / 3], atol=1e-14, rtol=0)
    fit = fit_ordinal(None, encoding)
    np.testing.assert_allclose(fit.predict_proba()[0], encoding.mass, atol=1e-8, rtol=0)
    assert fit.predict_mean(scores=[-2., 5.])[0] == pytest.approx(8 / 3)
    with pytest.raises(ValueError, match="already specifies"):
        fit_ordinal(None, encoding, levels=[0., 1.])


def test_turnbull_reports_nonconvergence_when_iteration_limit_is_reached():
    lower, upper = np.asarray(EXPECTED["zero_mass_consolidated"]["input"], dtype=float).T
    with pytest.warns(RuntimeWarning, match="did not fully converge"):
        result = encode_censored_ordinal(lower, upper, max_iterations=1)
    assert not result.converged and result.iterations == 1


@pytest.mark.parametrize(
    ("lower", "upper", "options", "message"),
    [
        ([1., 2.], [1.], {}, "aligned numeric vectors"),
        ([2., 1.], [1., 2.], {}, "must be ordered"),
        ([-np.inf, 1.], [np.inf, 2.], {}, "one finite endpoint"),
        ([np.nan, 1.], [2., 2.], {}, "one finite endpoint"),
        ([1.1, 1e12], [1.2, 1e13], {}, "precision cannot resolve"),
        ([1., 2.], [1., 2.], {"precision": -1}, "precision must be an integer"),
        ([1., 2.], [1., 2.], {"max_iterations": 0}, "max_iterations must be a positive integer"),
    ],
)
def test_invalid_censoring_grids(lower, upper, options, message):
    with pytest.raises(ValueError, match=message):
        encode_censored_ordinal(lower, upper, **options)
