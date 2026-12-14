from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.group_sequential_survival import SurvivalTrial
from biomed_parity.group_sequential_weighted_logrank import (
    blinded_logrank_update, weighted_logrank_information,
)


HERE = Path(__file__).resolve().parents[1] / "validation" / "group_sequential_reassessment"
TABLE = {0: [20, 6], 1: [32, 40], 2: [46, 82]}
OPTIONS = dict(hazard_ratios=[1.15, .56], allocation_ratio=2)


def _plan():
    trial = SurvivalTrial(control_hazards=[.07, .09], hazard_durations=[4], control_dropout=.001,
                          allocation_ratio=2, accrual_durations=[12], accrual_rates=[15])
    return weighted_logrank_information(trial, analysis_times=[8, 15, 26], hazard_ratios=OPTIONS["hazard_ratios"])


def _compare(data):
    original = _plan()
    for label in ("full", "binding", "partial"):
        partial = label == "partial"
        ref = data[label]
        table = {1: TABLE[1], 0: TABLE[0]} if partial else TABLE
        options = dict(**OPTIONS, alpha=.02, spending="hsd", parameter=-4, binding=label == "binding",
                       efficacy_timing=[.22, .62, 1] if partial else [.2, .6, 1], lower_boundaries=[-1.3, -.25, -np.inf])
        native = blinded_logrank_update(original, table, **options)
        np.testing.assert_array_equal(native.updated, [True, True, not partial])
        if partial:
            assert native.theta[-1] == original.theta[-1]
            assert native.information[-1] == original.null_information[-1]
            assert native.operating_characteristics.power == pytest.approx(ref["bounds"][2]["probability"], abs=8e-5)
        # Hold the original moments fixed to isolate the update from quadrature in the input plan.
        aligned = replace(original, theta=np.array([v["theta"] for v in data["original"]]),
                          null_information=np.array([v["info0"] for v in data["original"]]))
        result = blinded_logrank_update(aligned, table, **options)
        for field, values in (("theta", result.theta), ("info0", result.information), ("event", result.events),
                              ("ahr", result.average_hazard_ratio), ("info_frac0", result.event_fractions)):
            np.testing.assert_allclose(values, [row[field] for row in ref["analysis"]], atol=1e-11, rtol=0)
        power = result.operating_characteristics
        for side in ("upper", "lower"):
            for key, values in (("z", getattr(power, side + "_boundaries")),
                                ("probability", getattr(power.alternative, side).cumsum()),
                                ("probability0", getattr(power.null, side).cumsum())):
                for source, atol in (("bounds", 1.2e-5), ("refined", 1e-8)):
                    expected = [float(row[key]) for row in ref[source] if row["bound"] == side]
                    np.testing.assert_allclose(values, expected, atol=atol, rtol=0)


def test_blinded_snapshot():
    _compare(json.loads((HERE / "blinded.json").read_text()))


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_blinded_live():
    env = os.environ.copy()
    if lib := env.get("BIOMED_WLR_REFERENCE_LIB"):
        env["R_LIBS_USER"] = os.pathsep.join(filter(None, (lib, env.get("R_LIBS_USER"))))
    elif subprocess.run(["Rscript", "-e", 'quit(status=!requireNamespace("gsDesign2",quietly=TRUE))'],
                        env=env, capture_output=True).returncode:
        pytest.skip("gsDesign2 is required for the live blinded update")
    result = subprocess.run(["Rscript", "--vanilla", str(HERE / "blinded.R")], check=True, capture_output=True,
                            text=True, env=env, timeout=90)
    _compare(json.loads(result.stdout))


@pytest.mark.parametrize("table", [{}, {3: [20, 6]}, {0: [20]}, {0: [0, 0]}, {0: [-1, 5]},
                                    {0: [20, 6], 1: [19, 41]}, {0: [99, 30]}])
def test_invalid_event_updates(table):
    with pytest.raises(ValueError):
        blinded_logrank_update(_plan(), table, **OPTIONS)


def test_grouping_and_column_order_preserve_the_update():
    matrix = blinded_logrank_update(_plan(), {0: [[10, 3], [10, 3]]}, allocation_ratio=2,
                                    hazard_ratios=[[1.15, .56], [1.15, .56]])
    scalar = blinded_logrank_update(_plan(), {0: [26]}, allocation_ratio=2,
                                    hazard_ratios=matrix.average_hazard_ratio[0])
    np.testing.assert_allclose(matrix.theta, scalar.theta, atol=1e-14)
    assert matrix.operating_characteristics.power == pytest.approx(scalar.operating_characteristics.power)
