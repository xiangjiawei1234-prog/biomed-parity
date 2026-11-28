import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from biomed_parity.roc_parametric import smooth_parametric_roc
from biomed_parity.roc_plot import roc_plot_data
from biomed_parity.roc_smoothing import smooth_roc


HERE = Path(__file__).resolve().parents[1] / "validation" / "roc_plot"
INPUT = json.loads((HERE / "cases.json").read_text())
EXPECTED = json.loads((HERE / "expected.json").read_text())["results"]


def _compare(spec, expected):
    options = spec.copy()
    del options["id"]
    data = INPUT["datasets"][options.pop("dataset")]
    method = options.pop("method", None)
    labels, scores = data["labels"], data["scores"]
    if method is None:
        geometry = roc_plot_data(labels, scores, **options)
    else:
        smooth_options = {name: options.pop(name) for name in ("n", "density_controls", "density_cases") if name in options}
        smooth_options.update(direction=options.get("direction", "auto"), percent=options.get("percent", False))
        if method == "fitdistr":
            curve = smooth_parametric_roc(labels, scores, **smooth_options)
        else:
            curve = smooth_roc(labels, scores, method=method, **smooth_options)
        geometry = roc_plot_data(curve, **options)
    for field in ("curve", "identity", "auc_polygon", "max_auc_polygon", "markers"):
        ref = np.asarray(expected[field]).reshape(-1, 2)
        np.testing.assert_allclose(getattr(geometry, field), ref, rtol=0, atol=2e-12, err_msg=field)
    ref_thresholds = np.asarray([np.nan if value == "NA" else float(value) for value in expected["thresholds"]])
    np.testing.assert_allclose(geometry.thresholds, ref_thresholds, rtol=0, atol=1e-13)
    assert geometry.xlim == tuple(expected["xlim"])
    assert geometry.ylim == tuple(expected["ylim"])
    assert geometry.xlabel == expected["xlabel"]
    assert geometry.ylabel == expected["ylabel"]
    np.testing.assert_allclose(geometry.x_tick_values(expected["tick_locations"]), expected["tick_values"],
                               rtol=0, atol=2e-13)


@pytest.mark.parametrize("case", INPUT["cases"], ids=lambda case: case["id"])
def test_pROC_plot_geometry_snapshot(case):
    _compare(case, EXPECTED[case["id"]])


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R parity is opt-in")
def test_live_pROC_plot_geometry():
    run = subprocess.run(["Rscript", "--vanilla", str(HERE / "oracle.R"), str(HERE / "cases.json")],
                         capture_output=True, text=True, timeout=30, check=True)
    live = json.loads(run.stdout)["results"]
    for case in INPUT["cases"]:
        _compare(case, live[case["id"]])


def test_existing_parametric_object_and_validation():
    data = INPUT["datasets"]["overlap"]
    curve = smooth_parametric_roc(data["labels"], data["scores"], percent=True)
    plot = roc_plot_data(curve, cutoffs="best", legacy_axes=True)
    np.testing.assert_allclose(plot.curve[0], [0, 100])
    np.testing.assert_allclose(plot.curve[-1], [100, 0])
    np.testing.assert_array_equal(plot.x_tick_values([0, 50, 100]), [100, 50, 0])
    assert plot.markers.shape[1] == 2
    assert np.isnan(plot.thresholds).all()
    with pytest.raises(ValueError, match="scale"):
        roc_plot_data(curve, percent=False)
    with pytest.raises(ValueError, match="best cutoff"):
        roc_plot_data(curve, cutoffs=[30, 70])
