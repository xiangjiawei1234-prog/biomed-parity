import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from biomed_parity.survey_brr import brr_hadamard, brr_replicate_design
from biomed_parity.survey_replicates import SurveyReplicateDesign


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "survey_brr"
FIXTURE = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def _assert_fields(result, target):
    for name, values in target.items():
        observed = getattr(result, name)
        assert np.shape(observed) == np.shape(values), name
        np.testing.assert_allclose(observed, values, atol=2e-11, rtol=2e-12, err_msg=name)


def _check_case(case, reference):
    options = FIXTURE["designs"][case["design"]] | case.get("options", {})
    if "matrix" in options:
        options["hadamard_matrix"] = FIXTURE["matrices"][options.pop("matrix")]
    row = np.arange(len(options["strata"]))
    weights = 0.5 + (row * 7 % 17) / 8
    outcomes = np.column_stack((100 + row * 9 % 29, 30 + (row * 5 % 7) / 2))
    if "error" in case:
        assert case["error"] in reference["error"]
        with pytest.raises(ValueError, match=case["python_error"]):
            brr_replicate_design(weights, **options)
        return
    if case.get("inherit_fpc"):
        assert reference["warnings"] == ["Finite population correction dropped in conversion"]
    design = brr_replicate_design(weights, **options)
    assert isinstance(design, SurveyReplicateDesign)
    for name in ("type", "combined_weights", "mse"):
        assert getattr(design, name) == reference[name]
    np.testing.assert_array_equal(design.replicate_weights, reference["replicate_weights"])
    _assert_fields(design, {key: reference[key] for key in (
        "scale", "rscales", "design_df", "sampling_weights", "analysis_weights",
    )})
    _assert_fields(design.mean(outcomes), reference["mean"])
    _assert_fields(design.total(outcomes), reference["total"])
    domain = outcomes[:, 0] >= 110
    _assert_fields(design.subset(domain).total(outcomes[domain]), reference["domain"])


def _check_hadamard(references):
    for reference in references:
        matrix = brr_hadamard(reference["strata"])
        assert matrix.dtype == np.bool_
        assert matrix.shape == (reference["order"], reference["order"])
        pattern = (matrix.astype(np.uint8) + ord("0")).tobytes()
        assert hashlib.md5(pattern, usedforsecurity=False).hexdigest() == reference["md5"], reference["strata"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["name"])
def test_matches_recorded_r(case):
    _check_case(case, EXPECTED["results"][case["name"]])


def test_generated_hadamard_reference():
    _check_hadamard(EXPECTED["hadamard"])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_matches_live_r():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=60,
    )
    expected = json.loads(run.stdout)
    for case in FIXTURE["cases"]:
        _check_case(case, expected["results"][case["name"]])
    _check_hadamard(expected["hadamard"])


def test_balanced_pairs_and_fay_weights():
    strata = np.repeat(np.arange(36), 2)
    brr = brr_replicate_design(np.ones(strata.size), strata=strata)
    fay = brr_replicate_design(np.ones(strata.size), strata=strata, rho=0.4)
    np.testing.assert_array_equal(brr.replicate_weights[::2] + brr.replicate_weights[1::2], 2)
    np.testing.assert_allclose(fay.replicate_weights, 0.4 + 0.6 * brr.replicate_weights)
    indicators = brr.replicate_weights[::2].astype(np.int32) - 1
    np.testing.assert_array_equal(indicators.sum(axis=1), 0)
    np.testing.assert_array_equal(indicators @ indicators.T, indicators.shape[1] * np.eye(len(indicators)))


@pytest.mark.parametrize("kwargs, message", [
    ({"weights": [1, 0, -1, 2]}, "nonnegative"),
    ({"rho": -0.1}, "rho must be in"),
    ({"rho": 1}, "rho must be in"),
    ({"rho": np.nan}, "rho must be a finite"),
    ({"match": [1]}, "match must be one-dimensional"),
    ({"strata_order": [2, 2]}, "list each observed label exactly once"),
    ({"hadamard_matrix": np.ones((4, 4))}, "exactly two different values"),
])
def test_rejects_invalid_options(kwargs, message):
    with pytest.raises(ValueError, match=message):
        brr_replicate_design(**({"weights": [1, 2, 3, 4], "strata": [1, 1, 2, 2]} | kwargs))
