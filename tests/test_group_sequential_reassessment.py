from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_reassessment import ConditionalPowerRule


HERE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_reassessment"
EXPECTED = json.loads((HERE / "expected.json").read_text())


def _compare(reference):
    for case in reference["cases"]:
        design = ConditionalPowerRule(
            *reference["sizes"], reference["lower"], *reference["upper"], assumed_effect=case["assumed"],
            max_factor=1.8, overrun=6, window=(.4, .9), rule=case["rule"],
        )

        def column(key, table="rows"):
            return np.array([float(row[key]) for row in case[table]])

        decision = design.reassess(column("z1"))
        for key, actual in (("CP", decision.conditional_power), ("theta", decision.assumed_effect),
                            ("n2", decision.total), ("z2", decision.reported_critical)):
            np.testing.assert_allclose(actual, column(key), rtol=0, atol=1e-10)
        valid = ~decision.stopped
        np.testing.assert_array_equal(np.flatnonzero(~valid), [0, 1, 12, 13])
        for key, actual in (("critical", decision.increment_critical), ("revised", decision.revised_power)):
            np.testing.assert_allclose(actual[valid], column(key)[valid], rtol=0, atol=1e-11)
            assert np.isnan(actual[~valid]).all()
        result = design.operating_characteristics(column("theta", "integrated"))
        np.testing.assert_allclose(result.power, column("power", "integrated"), rtol=0, atol=1e-10)
        np.testing.assert_allclose(result.expected_total, column("expected", "integrated"), rtol=0, atol=1e-8)
        np.testing.assert_allclose(result.expected_total, column("en", "package"), rtol=0, atol=.0014)
        if design.rule == "z2Z":
            assert .0019 < result.power[1] - column("Power", "package")[1] < .002
        else:
            np.testing.assert_allclose(result.power, column("Power", "package"), rtol=0, atol=3e-6)


def test_reassessment_snapshot():
    _compare(EXPECTED)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_reassessment_live():
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "oracle.R")], check=True,
                            text=True, capture_output=True, timeout=90)
    _compare(json.loads(result.stdout))


BASE = ConditionalPowerRule(100, 200, -np.inf, 3, 2)


def test_fixed_combination_preserves_null_rejection():
    effects = [-10, 0, 10]
    first = BASE.operating_characteristics(effects)
    second = replace(BASE, max_factor=5, window=(.2, .9)).operating_characteristics(effects)
    np.testing.assert_allclose(first.power, second.power, atol=1e-12)
    assert first.expected_total[1] < second.expected_total[1]
    np.testing.assert_allclose(first.expected_total[[0, 2]], [200, 100])


def test_estimated_zero_effect_caps_total():
    rule = replace(BASE, window=(.0001, .8))
    assert rule.reassess(0).total[0] == 400


@pytest.mark.parametrize("changes", [
    dict(interim=200), dict(planned=np.inf), dict(lower=4), dict(max_factor=1), dict(overrun=101),
    dict(target=1), dict(rule="bad"), dict(window=(.7, .5)), dict(assumed_effect=np.nan),
])
def test_invalid_rule(changes):
    with pytest.raises(ValueError):
        replace(BASE, **changes)
