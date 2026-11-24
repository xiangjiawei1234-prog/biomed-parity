import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.competing_calibration import calibrate_competing_risks


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "competing_calibration_bandwidth"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))["results"]


def _check_result(case, expected):
    args = {key: value for key, value in case.items() if key != "id"}
    if "error" in expected:
        assert "scale estimate is zero" in expected["error"]
        with pytest.raises(ValueError, match="zero rank scale"):
            calibrate_competing_risks(method="nne", **args)
        manual = calibrate_competing_risks(method="nne", bandwidth=.5, **args)
        assert len(manual.observations) == 2
        return

    result = calibrate_competing_risks(method="nne", **args)
    assert result.bandwidth == pytest.approx(expected["bandwidth"], abs=1e-13, rel=1e-13)
    assert result.cutpoints is None
    np.testing.assert_allclose(result.predicted, np.atleast_1d(expected["predicted"]), atol=1e-14)
    np.testing.assert_allclose(result.observed, np.atleast_1d(expected["observed"]), atol=1e-13)
    np.testing.assert_array_equal(result.observations, np.atleast_1d(expected["observations"]))
    if result.bandwidth < 1:
        explicit = calibrate_competing_risks(method="nne", bandwidth=result.bandwidth, **args)
        np.testing.assert_array_equal(result.predicted, explicit.predicted)
        np.testing.assert_array_equal(result.observed, explicit.observed)
        np.testing.assert_array_equal(result.observations, explicit.observations)
    if expected["plot_observed"] is not None:
        assert expected["plot_observed"] == 2
        assert 0 <= result.observed[0] <= 1


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_bandwidth_calibration_matches_r(case):
    _check_result(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_bandwidth_calibration_matches_live_r():
    output = subprocess.run(
        ["Rscript", "--vanilla", str(FIXTURES / "oracle.R"), str(FIXTURES / "cases.json")],
        capture_output=True, text=True, check=True, timeout=60,
    )
    expected = json.loads(output.stdout)["results"]
    for case in CASES:
        _check_result(case, expected[case["id"]])


def test_selected_radius_depends_only_on_predictions_and_rounding():
    risks = [.119, .121, .126, .201, .25, .301, .4, .9]
    time = np.arange(1, 9)
    status = [0, 2, 1, 1, 0, 2, 1, 2]
    unrounded = calibrate_competing_risks(time, status, risks, 2, method="nne", round_digits=None)
    reversed_risks = calibrate_competing_risks(
        time, status, risks[::-1], 4, cause=2, method="nne", round_digits=0,
    )
    rounded = calibrate_competing_risks(time, status, risks, 2, method="nne")
    assert unrounded.bandwidth == reversed_risks.bandwidth
    assert unrounded.bandwidth != pytest.approx(rounded.bandwidth)
    np.testing.assert_array_equal(unrounded.observations, reversed_risks.observations)
    np.testing.assert_array_equal(unrounded.predicted, np.sort(risks))
    assert len(rounded.predicted) == len(unrounded.predicted) - 1
