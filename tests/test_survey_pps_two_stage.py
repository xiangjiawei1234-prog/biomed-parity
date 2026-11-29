import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_pps_bootstrap import pps_bootstrap_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_pps_two_stage"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _assert_reference(expected):
    design = pps_bootstrap_design(**expected["input"], draws=expected["draws"], mse=expected["mse"])
    assert design.scale == pytest.approx(expected["scale"], abs=1e-15, rel=0)
    assert design.mse == expected["mse"]
    assert design.design_df == expected["design_df"]
    for field in ("sampling_weights", "replicate_weights", "analysis_weights", "rscales"):
        np.testing.assert_allclose(getattr(design, field), expected[field], atol=1e-12, rtol=1e-12, err_msg=field)
    outcomes, mask = np.asarray(expected["outcomes"]), np.asarray(expected["domain"])
    for name, result in (("mean", design.mean(outcomes)), ("total", design.total(outcomes)),
                         ("domain_mean", design.subset(mask).mean(outcomes[mask]))):
        for field, value in expected[name].items():
            np.testing.assert_allclose(getattr(result, field), value, atol=1e-12, rtol=1e-12,
                                       err_msg=f"{name}.{field}")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_nested_pps_bootstrap_matches_recorded_svrep(case):
    _assert_reference(EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_nested_pps_bootstrap_matches_live_svrep():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    for case in json.loads(result.stdout)["results"].values():
        _assert_reference(case)


def test_fixed_and_seeded_draws_keep_stage_and_first_appearance_order():
    expected = EXPECTED["two_stage_survey_design"]
    reps = ([0, 1, 3, 5], [0, 2, 7], [1, 4, 10], [3, 8, 9], [5, 6, 11])
    count = 9
    rng = np.random.default_rng(598)
    cells = [rng.multinomial(len(rows) - 1, [1 / len(rows)] * len(rows), size=count) for rows in reps]
    draws = [[np.repeat(rows, cell[b]) for rows, cell in zip(reps, cells, strict=True)] for b in range(count)]
    generated = pps_bootstrap_design(**expected["input"], replicates=count, seed=598)
    fixed = pps_bootstrap_design(**expected["input"], draws=draws)
    np.testing.assert_array_equal(generated.replicate_weights, fixed.replicate_weights)
    np.testing.assert_allclose(fixed.replicate_weights[[5, 6, 11]].sum(axis=0), 3., atol=1e-15)
    assert np.max(np.abs(fixed.replicate_weights[5] - 1.)) > .1


def test_certainty_parent_census_and_tiny_conditional_probability():
    reference = EXPECTED["certainty_parents_implicit_ssu"]
    design = pps_bootstrap_design(**reference["input"], draws=reference["draws"], allow_singletons=False)
    np.testing.assert_array_equal(design.replicate_weights[[1, 3]], np.ones((2, len(reference["draws"]))))
    np.testing.assert_allclose(design.replicate_weights[[0, 2, 4]].sum(axis=0), 3.)
    tiny = np.nextafter(0., 1.)
    fit = pps_bootstrap_design([1, 1], psu=[1, 1], ssu_probabilities=[2 * tiny, 2 * tiny],
                               weights=[1, 1], draws=[[[0]]])
    np.testing.assert_array_equal(fit.replicate_weights[:, 0], [2., tiny])


def test_codes_can_repeat_across_nested_strata_and_shared_ssu_rows():
    reference = EXPECTED["stratified_fields_and_analysis_weights"]
    design = pps_bootstrap_design(**reference["input"], draws=reference["draws"])
    np.testing.assert_array_equal(design.replicate_weights[0], design.replicate_weights[2])
    np.testing.assert_array_equal(design.replicate_weights[10], design.replicate_weights[11])
    assert design.sampling_weights[0] != design.sampling_weights[2]
    assert np.max(np.abs(design.replicate_weights[0] - design.replicate_weights[1])) > .1
    with pytest.raises(ValueError, match="noncertainty singleton strata require allow_singletons"):
        pps_bootstrap_design(**reference["input"], allow_singletons=False)


@pytest.mark.parametrize(
    ("probabilities", "options", "message"),
    [
        ([.5, .7], {"ssu": [1, 2]}, "require ssu_probabilities"),
        ([.5, .7], {"ssu_probabilities": [.5]}, "one value"),
        ([.5, .7], {"ssu_probabilities": [.5, 0]}, "one value"),
        ([.5, .7], {"ssu_probabilities": [.5, .5], "ssu": [1]}, "one value per row"),
        ([1, 1], {"psu": [1, 1], "ssu_probabilities": [.5, .8]}, "constant within each sampling stratum"),
        ([.5, .5], {"psu": [1, 1], "ssu_probabilities": [.5, .5]}, "before the final stage"),
        ([1, 1], {"psu": [1, 1], "ssu_probabilities": [.5, .5], "draws": [[]]}, "per nonsingleton stratum"),
    ],
)
def test_invalid_two_stage_inputs(probabilities, options, message):
    with pytest.raises(ValueError, match=message):
        pps_bootstrap_design(probabilities, **options)
