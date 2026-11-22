import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_bootstrap import as_svrepdesign
from biomed_parity.survey_replicates import SurveyReplicateDesign, svrepdesign


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_bootstrap"
FIXTURE = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _check_result(result, reference, mse):
    for name, value in reference.items():
        np.testing.assert_allclose(getattr(result, name), value, rtol=1e-11, atol=1e-12, err_msg=name)
    center = result.estimate if mse else result.replicate_estimates.mean(axis=0)
    np.testing.assert_allclose(result.variance_center, center, rtol=1e-13)


def _check_case(case, expected):
    options = FIXTURE["designs"][case["design"]]
    fpctype = case.get("fpctype")
    mse = case.get("mse", False)
    design = as_svrepdesign(
        options["weights"], psu=options.get("psu"), strata=options.get("strata"),
        type=case["type"], fpc=options.get("fpc") if fpctype else None, fpctype=fpctype or "fraction",
        replicates=case["replicates"], mse=mse, draws=expected["draws"],
        population_order=expected["population_order"],
    )
    assert isinstance(design, SurveyReplicateDesign)
    assert design.type == expected["type"]
    assert not design.combined_weights
    assert design.mse == mse
    for field in ("scale", "rscales", "sampling_weights", "replicate_weights", "analysis_weights"):
        np.testing.assert_allclose(getattr(design, field), expected[field], rtol=1e-13, atol=1e-14, err_msg=field)
    assert design.design_df == expected["design_df"]
    data = np.asarray(options["outcomes"])
    for method in ("mean", "total"):
        _check_result(getattr(design, method)(data), expected[method], mse)
    mask = np.asarray(options["domain"])
    domain = design.subset(mask)
    assert domain.design_df == expected["domain_df"]
    for method in ("mean", "total"):
        _check_result(getattr(domain, method)(data[mask]), expected["domain_" + method], mse)


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda case: case["id"])
def test_weights_and_estimates_match_survey_snapshot(case):
    _check_case(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_weights_and_estimates_match_live_survey():
    process = subprocess.run(
        ["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
        capture_output=True, text=True, check=True, timeout=45,
    )
    expected = json.loads(process.stdout)["results"]
    for case in FIXTURE["cases"]:
        _check_case(case, expected[case["id"]])


@pytest.mark.parametrize("method", ["bootstrap", "subbootstrap", "mrbbootstrap"])
def test_seeded_draws_and_replicate_variance_for_srs(method):
    weights = np.ones(6)
    outcome = [2, 5, 7, 10, 11, 15]
    options = dict(type=method, replicates=5_000, seed=971)
    result = as_svrepdesign(weights, **options)
    repeat = as_svrepdesign(weights, **options)
    np.testing.assert_array_equal(result.replicate_weights, repeat.replicate_weights)
    np.testing.assert_allclose(result.replicate_weights.sum(axis=0), 6., atol=1e-13)
    np.testing.assert_allclose(result.mean(outcome).covariance, np.var(outcome, ddof=1) / 6., rtol=0.04)


@pytest.mark.parametrize("method", ["bootstrap", "mrbbootstrap"])
def test_fully_sampled_strata_have_no_bootstrap_variation(method):
    result = as_svrepdesign(
        [2, 4, 3, 1, 2], strata=[0, 0, 1, 1, 1], type=method, fpc=1,
        replicates=5, seed=np.random.default_rng(81),
    )
    np.testing.assert_array_equal(result.replicate_weights, np.ones((5, 5)))
    np.testing.assert_array_equal(result.total([5, 4, 1, 2, 7]).covariance, [[0.]])
    assert result.design_df == 0


def test_multistage_without_fpc_uses_the_first_stage():
    units = [[1, 1], [1, 2], [2, 1], [2, 2], [3, 1], [3, 2]]
    options = dict(type="mrbbootstrap", seed=19, replicates=7)
    with pytest.warns(RuntimeWarning, match="only the first sampling stage"):
        design = as_svrepdesign(np.ones(6), psu=units, **options)
    first_stage = as_svrepdesign(np.ones(6), psu=np.asarray(units)[:, 0], **options)
    np.testing.assert_array_equal(design.replicate_weights, first_stage.replicate_weights)


@pytest.mark.parametrize("method", ["subbootstrap", "mrbbootstrap"])
def test_generated_scaling_can_be_restored_from_the_factors(method):
    design = as_svrepdesign([1, 2, 3], strata=[1, 1, 1], type=method, seed=3, replicates=6)
    restored = svrepdesign(
        design.replicate_weights, design.sampling_weights, type=method, combined_weights=False,
    )
    np.testing.assert_array_equal(restored.analysis_weights, design.analysis_weights)
    assert restored.scale == design.scale
    np.testing.assert_array_equal(restored.rscales, design.rscales)


@pytest.mark.parametrize(("options", "message"), [
    ({"replicates": 1}, "at least two"),
    ({"replicates": 3, "draws": [[[0, 1, 2]], [[0, 1, 2]]]}, "one plan per replicate"),
    ({"draws": [[[0, 1, 2]], [[0, 1, 2]]], "seed": 2}, "mutually exclusive"),
    ({"draws": [[], [[0, 1, 2]]]}, "one sample for every eligible group"),
    ({"draws": [[[0, 1, 2], [0, 1, 2]], [[0, 1, 2]]]}, "extra samples"),
    ({"draws": [[[0, 1, 3]], [[0, 1, 2]]]}, "eligible zero-based"),
    ({"type": "subbootstrap", "strata": [0, 0, 1]}, "two sampled PSUs in every stratum"),
    ({"strata": [0, 1, 2]}, "at least one stratum with two"),
    ({"type": "subbootstrap", "fpc": 0.5}, "with-replacement"),
    ({"fpc": [0.5, 0.5, 0.7]}, "constant within"),
    ({"fpc": 2, "fpctype": "population"}, "cannot be less"),
    ({"fpc": 0.75, "draws": [[[0, 1, 2]], [[0, 1, 2]]]}, "requires population_order"),
    ({"fpc": 0.75, "population_order": [[0, 0, 2]]}, "must permute"),
    ({"fpc": 0.75, "population_order": [[0, 1, 2]],
      "draws": [[[0, 1, 2]], [[0, 1, 1]]]}, "exceeds the finite pseudo-population"),
    ({"type": "mrbbootstrap", "draws": [[[0, 0]], [[0, 0]]]}, "eligible zero-based"),
])
def test_invalid_bootstrap_inputs(options, message):
    with pytest.raises(ValueError, match=message):
        as_svrepdesign([1, 2, 3], **options)


def test_preston_draws_cannot_repeat_a_unit():
    with pytest.raises(ValueError, match="must not repeat"):
        as_svrepdesign([1, 2, 3, 4], type="mrbbootstrap", draws=[[[0, 0]], [[0, 1]]])


def test_r_certainty_row_dropping_changes_total_variance():
    canty = EXPECTED["canty_finite_and_census"]
    full = canty["total"]
    dropped = canty["r_default_total"]
    rows = FIXTURE["designs"]["clustered"]
    certainty = np.asarray(rows["fpc"]) == 4
    certainty_total = np.asarray(rows["weights"])[certainty].dot(np.asarray(rows["outcomes"])[certainty])
    np.testing.assert_allclose(
        np.asarray(dropped["replicate_estimates"]) + certainty_total, full["replicate_estimates"],
    )
    assert dropped["covariance"][0][0] > 100 * full["covariance"][0][0]
    preston = EXPECTED["preston_two_stage"]
    assert preston["total"]["covariance"][0][0] > 2 * preston["r_default_total"]["covariance"][0][0]
