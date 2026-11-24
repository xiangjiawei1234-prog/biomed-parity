import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.survey_pps_bootstrap import pps_bootstrap_design


HERE = Path(__file__).resolve().parents[1] / "validation" / "survey_pps_bootstrap"
CASES = json.loads((HERE / "cases.json").read_text())
EXPECTED = json.loads((HERE / "expected.json").read_text())["results"]


def _assert_reference(case, expected):
    design = pps_bootstrap_design(
        case["probabilities"], weights=case.get("weights"), psu=case.get("psu"), strata=case.get("strata"),
        draws=expected["draws"], mse=case["mse"],
    )
    assert design.mse == expected["mse"]
    assert design.scale == pytest.approx(expected["scale"])
    assert design.design_df == expected["design_df"]
    for key in ("rscales", "sampling_weights", "replicate_weights", "analysis_weights"):
        np.testing.assert_allclose(getattr(design, key), expected[key], atol=1e-12, rtol=1e-12, err_msg=key)
    outcomes = np.asarray(expected["outcomes"])
    mask = np.asarray(expected["domain"])
    for key, result in (
        ("mean", design.mean(outcomes)),
        ("total", design.total(outcomes)),
        ("domain_mean", design.subset(mask).mean(outcomes[mask])),
    ):
        for name, value in expected[key].items():
            np.testing.assert_allclose(getattr(result, name), value, atol=1e-12, rtol=1e-12, err_msg=f"{key}.{name}")


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_pps_bootstrap_matches_r_snapshot(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_pps_bootstrap_matches_live_svrep():
    run = subprocess.run(
        ["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
        capture_output=True, text=True, timeout=120, check=True,
    )
    actual = json.loads(run.stdout)["results"]
    for case in CASES:
        _assert_reference(case, actual[case["id"]])


def test_seeded_generation_matches_fixed_psu_draws():
    psu = ["c", "c", "a", "z", "b", "z", "c"]
    strata = ["north", "south", "north", "south", "north", "south", "north"]
    pi = [0.2, 1, 0.6, 0.3, 0.8, 0.3, 0.2]
    seed, replicates = 123, 8
    rng = np.random.default_rng(seed)
    first = rng.multinomial(2, [1 / 3, 1 / 3, 1 / 3], size=replicates)
    second = rng.multinomial(1, [0.5, 0.5], size=replicates)
    draws = [[np.repeat([0, 2, 4], a), np.repeat([1, 3], b)] for a, b in zip(first, second, strict=True)]
    generated = pps_bootstrap_design(pi, psu=psu, strata=strata, replicates=replicates, seed=seed)
    fixed = pps_bootstrap_design(pi, psu=psu, strata=strata, draws=draws)
    np.testing.assert_array_equal(generated.replicate_weights, fixed.replicate_weights)
    np.testing.assert_array_equal(fixed.replicate_weights[[1, 3, 5]], np.ones((3, replicates)))
    np.testing.assert_array_equal(fixed.replicate_weights[0], fixed.replicate_weights[6])
    np.testing.assert_allclose(fixed.replicate_weights[[0, 2, 4]].sum(axis=0), 3)


def test_only_singleton_strata_need_no_fixed_draws():
    design = pps_bootstrap_design([1, 0.4, 0.4], psu=["x", "y", "y"], strata=["C", "D", "D"], draws=[[]])
    np.testing.assert_array_equal(design.replicate_weights, np.ones((3, 1)))
    np.testing.assert_array_equal(design.sampling_weights, [1, 2.5, 2.5])
    assert design.scale == 1


def test_small_noncertainty_factors_are_defined_when_only_certainty_psus_are_drawn():
    tiny = np.nextafter(0.0, 1.0)
    design = pps_bootstrap_design([tiny, 2 * tiny, 1], weights=[1, 1, 1], draws=[[[2, 2]]])
    np.testing.assert_allclose(design.replicate_weights[:, 0], [2 / 3, 4 / 3, 1])


@pytest.mark.parametrize(
    "probabilities, options, match",
    [
        ([0, 1], {}, r"in \(0, 1\]"),
        ([0.4, 1], {"weights": [0, 0]}, "at least one positive"),
        ([0.4, 1], {"psu": [1, 1]}, "constant within each PSU"),
        ([0.4, 1], {"psu": [[1, 1], [2, 2]]}, "single-stage design"),
        ([0.4, 1], {"strata": ["a", "b"], "allow_singletons": False}, "noncertainty singleton"),
        ([0.4, 1], {"draws": [[]]}, "per nonsingleton stratum"),
        ([0.4, 0.4, 1], {"psu": [1, 1, 2], "draws": [[[1]]]}, "eligible zero-based"),
        ([0.4, 1], {"draws": [[[1]]], "seed": 42}, "mutually exclusive"),
    ],
)
def test_pps_bootstrap_rejects_invalid_designs(probabilities, options, match):
    with pytest.raises(ValueError, match=match):
        pps_bootstrap_design(probabilities, **options)
