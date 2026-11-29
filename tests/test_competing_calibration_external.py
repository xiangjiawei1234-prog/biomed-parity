from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.special import expit

from biomed_parity.competing_calibration_bootstrap import bootstrap_competing_risk_calibration
from biomed_parity.competing_calibration_external import bootstrap_external_competing_risk_calibration


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "competing_calibration_external"
CASES = json.loads((REFERENCE / "cases.json").read_text())
EXPECTED = json.loads((REFERENCE / "expected.json").read_text())["results"]


def _replay(case, expected):
    training = expected["development"]
    validation = expected["external"]
    development = np.column_stack((np.ones(len(training["marker"])), training["marker"]))
    validation_x = np.column_stack((np.ones(len(validation["marker"])), validation["marker"]))
    response = np.asarray(training["score"])
    calls = []

    def refit(train, visit, horizons):
        assert horizons.shape == (1,) and horizons[0] == case["horizon"]
        assert not train.flags.writeable and not visit.flags.writeable and not horizons.flags.writeable
        calls.append(visit)
        coef = np.linalg.lstsq(development[train], response[train], rcond=None)[0]
        return expit(validation_x[visit] @ coef)[:, None]

    options = {key: value for key, value in case.items() if key not in ("id", "seed")}
    result = bootstrap_external_competing_risk_calibration(
        validation["time"], validation["status"], refit_model=refit, training_size=len(development),
        training_indices=expected["supplied_training"], validation_indices=expected["supplied_validation"], **options,
    )
    count = len(result.training_indices)
    assert len(calls) == (1 if case["resample"] == "validation" else count + 1)
    return result


def _assert_reference(case, expected):
    actual = asdict(_replay(case, expected))
    for name, value in actual.items():
        if not isinstance(value, dict):
            np.testing.assert_array_equal(value, expected[name], err_msg=name)
            continue
        for field, estimated in value.items():
            reference = expected[name][field]
            if reference is None:
                assert estimated is None
            else:
                np.testing.assert_allclose(estimated, np.asarray(reference, dtype=float), atol=2e-13, rtol=1e-13,
                                           err_msg=f"{case['id']}.{name}.{field}")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_external_risk_calibration_matches_recorded_r(case):
    _assert_reference(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_external_risk_calibration_matches_live_r():
    result = subprocess.run(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"), str(REFERENCE / "cases.json")],
                            capture_output=True, text=True, timeout=120, check=True)
    live = json.loads(result.stdout)["results"]
    for case in CASES:
        _assert_reference(case, live[case["id"]])


def test_validation_only_agrees_with_conditional_calibration():
    case = next(case for case in CASES if case["id"] == "validation_only")
    fixture = EXPECTED[case["id"]]
    d = fixture["external"]
    external = _replay(case, fixture)
    development = fixture["development"]
    design = np.column_stack((np.ones(len(development["marker"])), development["marker"]))
    coef = np.linalg.lstsq(design, development["score"], rcond=None)[0]
    risks = expit(coef[0] + coef[1] * np.asarray(d["marker"]))
    conditional = bootstrap_competing_risk_calibration(
        d["time"], d["status"], risks, case["horizon"], cause=case["cause"], estimator=case["estimator"],
        groups=case["cutpoints"], bootstrap_indices=external.validation_indices,
    )
    np.testing.assert_allclose(external.observed.draws, conditional.draws, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(external.observed.valid_counts, conditional.valid_counts)


def test_fixed_cutpoints_assign_new_risks_after_refitting():
    def predict(train, visit, _):
        if len(train) == 2 and train[0] != train[1]:
            return np.asarray([0., .3, .6, 1.])[visit, None]
        return np.asarray([.6, .6, .3, .3])[visit, None]

    fit = bootstrap_external_competing_risk_calibration(
        [1, 2, 3, 4], [1, 2, 0, 0], 3., predict, training_size=2, cutpoints=[0., .3, .6, 1.],
        training_indices=[[0, 0], [1, 1]], resample="training",
    )
    np.testing.assert_array_equal(fit.point.observations, [2, 1, 1])
    np.testing.assert_array_equal(fit.predicted.draws, [[.3, .6, np.nan], [.3, .6, np.nan]])
    assert np.isnan(fit.point.observed[0])
    np.testing.assert_array_equal(fit.observed.draws[:, 0], [0., 0.])
    assert fit.gap.complete_count == 0


def test_short_fixed_validation_resamples_report_unsupported_jackknife_cells():
    def predict(train, visit, _):
        return np.asarray([.1, .4, .85])[visit, None]

    fit = bootstrap_external_competing_risk_calibration(
        [1, 2, 3], [0, 1, 0], 2., predict, training_size=2, cutpoints=1,
        estimator="jackknife", validation_indices=[[2], [2]], resample="validation",
    )
    np.testing.assert_array_equal(fit.predicted.draws, [[.85], [.85]])
    np.testing.assert_array_equal(fit.observed.valid_counts, [0])
    assert fit.gap.complete_count == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cutpoints": [0., .5, .4, 1.]}, "increase from 0 to 1"),
        ({"training_size": 0}, "training_size"),
        ({"training_indices": [[0, 0]], "resample": "validation"}, "require resampling training"),
        ({"cutpoints": [0.2, 0.8]}, "increase from 0 to 1"),
        ({"estimator": "kaplan-meier"}, "local.*jackknife"),
    ],
)
def test_external_calibration_rejects_invalid_settings(options, message):
    defaults = dict(training_size=2, n_resamples=2)
    with pytest.raises(ValueError, match=message):
        bootstrap_external_competing_risk_calibration(
            [1., 2.], [0, 1], 1.5, lambda _, visit, _times: np.full((len(visit), 1), .2), **(defaults | options),
        )
