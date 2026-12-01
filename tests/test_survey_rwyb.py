import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_pps_bootstrap import pps_bootstrap_design
from biomed_parity.survey_rwyb import rwyb_bootstrap_design


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "survey_rwyb"
MIXED = REFERENCE.with_name("survey_rwyb_mixed")
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]
EXPECTED.update(json.loads((MIXED / "expected.json").read_text())["results"])


def _assert_reference(expected):
    design = rwyb_bootstrap_design(**expected["input"], draws=expected["draws"], mse=expected["mse"])
    assert design.scale == pytest.approx(expected["scale"], abs=1e-15, rel=0)
    assert design.design_df == expected["design_df"]
    assert design.mse == expected["mse"]
    for name in ("sampling_weights", "replicate_weights", "analysis_weights"):
        np.testing.assert_allclose(getattr(design, name), expected[name], atol=1e-12, rtol=1e-12, err_msg=name)
    outcomes, domain = np.asarray(expected["outcomes"]), np.asarray(expected["domain"])
    for name, fit in (("mean", design.mean(outcomes)), ("total", design.total(outcomes)),
                      ("domain_mean", design.subset(domain).mean(outcomes[domain]))):
        for field, expected_value in expected[name].items():
            np.testing.assert_allclose(getattr(fit, field), expected_value, atol=1e-12, rtol=1e-12,
                                       err_msg=f"{name}.{field}")


@pytest.mark.parametrize("case", EXPECTED)
def test_rwyb_matches_recorded_r(case):
    _assert_reference(EXPECTED[case])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
@pytest.mark.parametrize("root", [REFERENCE, MIXED], ids=lambda path: path.name)
def test_rwyb_matches_live_r(root):
    result = subprocess.run(["Rscript", "--vanilla", str(root / "oracle.R"), str(root / "cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    for expected in json.loads(result.stdout)["results"].values():
        _assert_reference(expected)


def test_general_design_matches_existing_pps_and_srs_bootstrap():
    inputs = dict(psu=[1, 2, 3, 1, 2, 3], strata=["x"] * 6, inclusion_probabilities=[.2, .51, 1] * 2,
                  ssu=[1, 1, 1, 2, 2, 2], ssu_probabilities=[.4, .7, .8] * 2, seed=71, replicates=10)
    original = pps_bootstrap_design(**inputs)
    general = rwyb_bootstrap_design(
        np.column_stack((inputs["psu"], inputs["ssu"])),
        np.column_stack((inputs["inclusion_probabilities"], inputs["ssu_probabilities"])),
        sampling_methods=["PPSWOR", "SRSWOR"], seed=inputs["seed"], replicates=inputs["replicates"],
    )
    np.testing.assert_allclose(general.replicate_weights, original.replicate_weights, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(general.sampling_weights, original.sampling_weights)


def test_poisson_seeded_moments_and_no_randomness_for_certainty():
    probability = [.22, 1, .68, .22]
    units = [1, 2, 3, 1]
    options = dict(sampling_methods=["Poisson"], replicates=20000, seed=23, allow_final_stage_singletons=False)
    design = rwyb_bootstrap_design(units, probability, **options)
    factors = design.replicate_weights
    np.testing.assert_array_equal(factors[0], factors[3])
    np.testing.assert_array_equal(factors[1], np.ones(options["replicates"]))
    np.testing.assert_allclose(factors.mean(axis=1), 1, atol=.018, rtol=0)
    np.testing.assert_allclose(np.cov(factors[:3]), np.diag(1 - np.array(probability[:3])), atol=.035, rtol=0)
    np.testing.assert_array_equal(factors, rwyb_bootstrap_design(units, probability, **options).replicate_weights)
    one = rwyb_bootstrap_design(units, probability, sampling_methods=["Poisson"], draws=[[[.2, 1.3]]])
    np.testing.assert_array_equal(one.replicate_weights[:, 0], [.2, 1, 1.3, .2])
    certainty = rwyb_bootstrap_design([1], [1.], sampling_methods=["Poisson"], draws=[[]])
    np.testing.assert_array_equal(certainty.replicate_weights, [[1.]])


def test_replacement_variance_controls_lower_stage_shrinkage():
    units = [[1, 1], [2, 1], [1, 2], [2, 2]]
    probabilities = [[.75, .5], [.35, .5], [.75, .5], [.35, .5]]
    options = dict(sampling_methods=["PPSWR", "SRSWOR"], draws=[[[0], [2], [1]], [[1], [0], [3]]])
    native = rwyb_bootstrap_design(units, probabilities, **options)
    np.testing.assert_array_equal(native.replicate_weights, [[2, 0], [0, 2], [2, 0], [0, 2]])
    compatible = rwyb_bootstrap_design(units, probabilities, convention="svrep_0.9.2", **options)
    assert compatible.replicate_weights[0, 0] < compatible.replicate_weights[2, 0]
    assert compatible.replicate_weights[1, 1] < compatible.replicate_weights[3, 1]
    assert compatible.replicate_weights.min() > 0
    np.testing.assert_array_equal(native.sampling_weights, compatible.sampling_weights)


def test_srswr_can_use_provided_weights_when_probabilities_are_unknown():
    options = dict(sampling_methods=["SRSWR"], weights=[3., 4.], draws=[[[0]], [[1]]])
    design = rwyb_bootstrap_design([1, 2], [np.nan, np.nan], **options)
    np.testing.assert_array_equal(design.analysis_weights, [[6., 0.], [0., 8.]])
    with pytest.raises(ValueError, match="invalid selection_probabilities"):
        rwyb_bootstrap_design([1, 2], [np.nan, np.nan], sampling_methods=["SRSWR"])


def test_mixed_strata_use_their_own_probability_conventions():
    options = dict(strata=[10, 10, 20, 20], weights=[3, 4, 5, 6], draws=[[[0], [2]], [[1], [3]]])
    fit = rwyb_bootstrap_design(
        [1, 2, 1, 2], [np.nan, np.nan, 1.3, 0.6], sampling_methods=["SRSWR", "SRSWR", "PPSWR", "PPSWR"],
        **options,
    )
    np.testing.assert_array_equal(fit.replicate_weights, [[2, 0], [0, 2], [2, 0], [0, 2]])
    with pytest.raises(ValueError, match="constant within each conditional stratum"):
        rwyb_bootstrap_design(
            [1, 2, 1, 2], [0.4] * 4, sampling_methods=["SRSWR", "SRSWOR", "PPSWR", "PPSWR"], **options,
        )


@pytest.mark.parametrize(
    ("units", "probabilities", "options", "message"),
    [
        ([1, 1, 2], [.2, .4, .6], {}, "within each sampling unit"),
        ([1, 2], [.2, .4], {"sampling_methods": ["SRSWOR"]}, "within each sampling stratum"),
        ([1, 2], [2.1, .4], {"sampling_methods": ["PPSWR"]}, "stratum sample size"),
        ([1, 2], [1.2, .4], {"sampling_methods": ["PPSWR"], "convention": "svrep_0.9.2"}, "invalid selection"),
        ([[1, 1], [1, 2]], [[.3, .4]] * 2, {}, "singleton stratum at stage 1"),
        ([[1, 1], [2, 1]], [[np.nan, .4], [np.nan, .4]],
         {"sampling_methods": ["SRSWR", "SRSWOR"], "weights": [2., 3.], "convention": "svrep_0.9.2"},
         "requires finite probabilities"),
        ([1], [.2], {"allow_final_stage_singletons": False}, "singleton stratum at stage 1"),
        ([1, 2], [.2, .3], {"draws": [[]]}, "one entry per active stratum"),
        ([1, 2], [.2, .3], {"draws": [[[0], None]]}, "extra samples"),
        ([1, 2], [.2, .3], {"draws": [[[2]]]}, "eligible zero-based"),
        ([1, 2], [.2, 1], {"sampling_methods": ["Poisson"], "draws": [[[.4, 1]]]}, "noncertainty unit"),
    ],
)
def test_invalid_rwyb_inputs(units, probabilities, options, message):
    with pytest.raises(ValueError, match=message):
        rwyb_bootstrap_design(units, probabilities, **options)
