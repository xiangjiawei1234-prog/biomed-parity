import io
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from biomed_parity.roc_plot import plot_roc, plot_roc_comparison, roc_confidence_plot_data, roc_plot_data
from biomed_parity.roc_smoothing import smooth_roc
from biomed_parity.roc_thresholds import bootstrap_roc_coords


FIXTURES = Path(__file__).resolve().parents[1] / "validation" / "roc_plot_layers"
EXPECTED = json.loads((FIXTURES / "expected.json").read_text())


def _curves(reference, case, legacy):
    labels, first, second = (reference[name] for name in ("labels", "first", "second"))
    options = dict(percent=case["percent"], legacy_axes=legacy)
    fitted = smooth_roc(labels, first, direction="<", method="binormal", n=24, percent=case["percent"])
    return dict(zip(case["names"], (
        roc_plot_data(labels, first, direction="<", partial_auc=case["polygons"][1]["limits"], **options),
        roc_plot_data(labels, second, direction=">", **options),
        roc_plot_data(fitted, **options),
    ), strict=True))


def _confidence(expected, percent):
    return roc_confidence_plot_data(expected["positions"], expected["intervals"], input=expected["input"], percent=percent)


def _area(vertices):
    x, y = np.asarray(vertices).T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def _check(reference, case, legacy):
    curves = _curves(reference, case, legacy)
    coords = case["legacy_axis" if legacy else "specificity_axis"]
    for curve, expected in zip(curves.values(), coords, strict=True):
        np.testing.assert_allclose(curve.curve[::-1], expected, rtol=0, atol=2e-13)
    for expected in case["polygons"]:
        plot = roc_plot_data(reference["labels"], reference["first"], direction="<", percent=case["percent"],
                             partial_auc=expected["limits"], focus=expected["focus"], legacy_axes=legacy)
        assert _area(plot.auc_polygon) == pytest.approx(_area(expected["vertices"]), abs=8e-12, rel=0)
        assert _area(plot.auc_polygon) / plot.ylim[1] == pytest.approx(expected["area"], abs=8e-14, rel=0)
    for expected in case["confidence"]:
        data = _confidence(expected, case["percent"])
        np.testing.assert_allclose(data.polygon(extend_to_corners=True), expected["polygon"], rtol=0, atol=2e-13)
        np.testing.assert_allclose(data.segments(expected["cap"]), expected["segments"], rtol=0, atol=2e-13)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("case", EXPECTED["cases"], ids=["proportion", "percent"])
def test_curve_area_and_confidence_match_r(case, legacy):
    _check(EXPECTED, case, legacy)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="set BIOMED_R_PARITY=1 for a live R oracle")
def test_roc_layers_live_r():
    if not shutil.which("Rscript"):
        pytest.fail("Rscript is required when BIOMED_R_PARITY=1")
    reference = subprocess.run(["Rscript", str(FIXTURES / "oracle.R")], capture_output=True, text=True, check=True)
    reference = json.loads(reference.stdout)
    for case in reference["cases"]:
        for legacy in (False, True):
            _check(reference, case, legacy)


@pytest.fixture
def pyplot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    yield plt
    plt.close("all")


def test_comparison_render_and_export(pyplot):
    case = EXPECTED["cases"][1]
    curves = _curves(EXPECTED, case, True)
    names = case["names"]
    layer = _confidence(case["confidence"][0], case["percent"])
    figure, axis = pyplot.subplots()
    rendered = plot_roc_comparison(
        curves, ax=axis, confidence={names[0]: layer}, show_identity=True, shaded_auc=names[0],
        xticks=[100, 50, 0], line_styles={names[2]: {"linestyle": "--", "linewidth": 3}},
    )
    assert rendered.axis is axis
    assert list(rendered.curves) == names
    assert [label.get_text() for label in rendered.legend.texts] == names
    for name in names:
        np.testing.assert_array_equal(rendered.curves[name].curve.get_xydata(), curves[name].curve)
    first = rendered.curves[names[0]]
    assert first.auc_polygon in axis.patches
    assert first.identity in axis.lines
    assert len(axis.lines) == 4
    assert first.confidence in axis.patches
    band = layer.polygon()
    np.testing.assert_array_equal(first.confidence.get_xy(), np.vstack((band, band[0])))
    assert rendered.curves[names[2]].curve.get_linestyle() == "--"
    assert rendered.curves[names[2]].curve.get_linewidth() == 3
    figure.canvas.draw()
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["0", "50", "100"]
    output = io.StringIO()
    with pyplot.rc_context({"svg.fonttype": "none"}):
        figure.savefig(output, format="svg")
    assert all(name in output.getvalue() for name in names)


@pytest.mark.parametrize("style", ["shape", "bars"])
def test_confidence_artists_match_reference(pyplot, style):
    case = EXPECTED["cases"][0]
    curves = _curves(EXPECTED, case, False)
    for name, expected in zip(case["names"], case["confidence"]):
        layer = _confidence(expected, False)
        artists = plot_roc(curves[name], confidence=layer, confidence_style=style, confidence_cap=expected["cap"])
        if style == "shape":
            np.testing.assert_allclose(artists.confidence.get_xy(), expected["polygon"], rtol=0, atol=1e-15)
        else:
            np.testing.assert_allclose(artists.confidence.get_segments(), expected["segments"], rtol=0, atol=1e-15)


def test_interval_adapter_consumes_bootstrap_coordinates():
    labels, scores = EXPECTED["labels"], EXPECTED["first"]
    sp = [.8, .2, .5]
    bootstrap = bootstrap_roc_coords(labels, scores, sp, input="specificity", ret="sensitivity",
                                     n_resamples=21, random_state=2199)
    result = roc_confidence_plot_data(sp, bootstrap.intervals[:, 0, :])
    order = np.argsort(sp)
    np.testing.assert_array_equal(result.coordinates[:, 0], np.asarray(sp)[order])
    np.testing.assert_array_equal(result.coordinates[:, 1:], bootstrap.intervals[order, 0][:, [0, 2]])
    np.testing.assert_array_equal(roc_confidence_plot_data(sp, bootstrap.intervals[:, 0, [0, 2]]).coordinates,
                                  result.coordinates)


def test_reject_mixed_scales_axes_and_invalid_intervals():
    a = roc_plot_data([0, 1], [0, 1])
    for options in ({"percent": True}, {"legacy_axes": True}):
        b = roc_plot_data([0, 1], [0, 1], **options)
        with pytest.raises(ValueError, match="same percentage scale and horizontal axis"):
            plot_roc_comparison({"A": a, "B": b})
    with pytest.raises(ValueError, match="refer to curve names"):
        plot_roc_comparison({"A": a}, shaded_auc="B")
    with pytest.raises(ValueError, match="same scale"):
        plot_roc_comparison({"A": a}, confidence={"A": roc_confidence_plot_data([50], [[60, 80]], percent=True)})
    with pytest.raises(ValueError, match="ordered confidence bounds"):
        roc_confidence_plot_data([.6], [[.5, .2]])
