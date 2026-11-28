from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from biomed_parity.rmst_curves import rmst_curve_data
from biomed_parity.rmst_plot import plot_rmst2


REFERENCE = Path(__file__).resolve().parents[1] / "validation" / "rmst_curves"
SETUP = json.loads((REFERENCE / "cases.json").read_text())
DATASETS = {row["id"]: row for row in (
    json.loads((REFERENCE.parent / "rmst" / "cases.json").read_text()) + SETUP["additional_datasets"]
)}
SNAPSHOT = json.loads((REFERENCE / "expected.json").read_text())["results"]


@pytest.fixture(scope="module")
def pyplot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    return plt


def _make_curves(case):
    dataset = DATASETS[case["dataset"]]
    inputs = {key: value for key, value in dataset.items() if key != "id"}
    return rmst_curve_data(**inputs, pointwise_confidence_level=case.get("pointwise_confidence_level"))


def _check_artists(curves, reference, pyplot):
    figure, axes = plot_rmst2(curves)
    try:
        assert axes == tuple(figure.axes)
        for axis, group in zip(axes, (1, 0), strict=True):
            arm = getattr(curves, f"arm{group}")
            wanted = reference[f"arm{group}"]
            assert axis.get_title().startswith(f"Arm {group}\nRMST ")
            np.testing.assert_allclose(axis.lines[0].get_xydata(), wanted["steps"], atol=2e-14, rtol=0)
            assert axis.get_ylim() == (0, 1)
            for shape, field, label in zip(axis.collections[:2], ("rmst_polygons", "rmtl_polygons"),
                                           ("RMST", "RMTL"), strict=True):
                assert shape.get_label() == label
                for path, polygon in zip(shape.get_paths(), wanted[field], strict=True):
                    np.testing.assert_allclose(path.vertices, [*polygon, polygon[0]], atol=2e-14, rtol=0)
            assert len(axis.collections) == (3 if arm.confidence_band is not None else 2)
            if arm.confidence_band is not None:
                assert axis.collections[2].get_label().endswith("% pointwise CI")
                assert all(np.isfinite(path.vertices).all() for path in axis.collections[2].get_paths())
        assert axes[0].get_xlim() == axes[1].get_xlim()
        assert axes[0].get_xlim()[1] >= curves.summary.tau
    finally:
        pyplot.close(figure)


def test_module_import_leaves_matplotlib_unloaded():
    subprocess.run([sys.executable, "-c", "import sys; import biomed_parity.rmst_plot; "
                    "assert 'matplotlib' not in sys.modules"], check=True)


def test_plot_reports_missing_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="install matplotlib"):
        plot_rmst2(_make_curves(SETUP["cases"][0]))


@pytest.mark.parametrize("case", SETUP["cases"], ids=lambda case: case["dataset"])
def test_r_recorded_plot_geometry_reaches_artists(case, pyplot):
    _check_artists(_make_curves(case), SNAPSHOT[case["dataset"]], pyplot)


@pytest.mark.skipif(os.environ.get("BIOMED_R_PARITY") != "1", reason="live R comparison is opt-in")
def test_r_live_plot_geometry_reaches_artists(pyplot):
    raw = subprocess.check_output(["Rscript", "--vanilla", str(REFERENCE / "oracle.R"),
                                   str(REFERENCE / "cases.json")], text=True, timeout=60)
    references = json.loads(raw)["results"]
    for case in SETUP["cases"]:
        _check_artists(_make_curves(case), references[case["dataset"]], pyplot)


def test_existing_axes_custom_options_and_svg_export(pyplot):
    figure, original = pyplot.subplots(2, 1, figsize=(5, 6))
    data = _make_curves(SETUP["cases"][0])
    try:
        target, (axis1, axis0) = plot_rmst2(
            data, axes=original, arm_labels=("Intervention", "Control"), xlabel="Months", ylabel="Survival",
            xlim=(1, 6.5), ylim=(0.1, .99), curve_color="#102030", rmst_color="gold", rmtl_color="white",
            show_confidence=False, show_tau=True, show_legend=False,
        )
        assert target is figure and (axis1, axis0) == tuple(original)
        assert axis1.get_xlabel() == "Months"
        assert axis1.get_ylabel() == "Survival"
        assert axis0.get_title().startswith("Control\nRMST ")
        for axis in original:
            assert axis.get_xlim() == (1, 6.5)
            assert axis.get_ylim() == (.1, .99)
            assert len(axis.collections) == 2
            assert axis.get_legend() is None
            assert axis.lines[0].get_label() == "Tau = 6"
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [6, 6])
            np.testing.assert_allclose(axis.lines[1].get_color(), [16 / 255, 32 / 255, 48 / 255, 1])
            np.testing.assert_allclose(axis.collections[0].get_facecolor(), [[1, 215 / 255, 0, 1]])
        buffer = BytesIO()
        figure.savefig(buffer, format="svg")
        output = buffer.getvalue()
        assert b"<svg" in output and b"Intervention" in output and b"Control" in output
    finally:
        pyplot.close(figure)


def test_invalid_layout_and_limits_leave_supplied_axes_untouched(pyplot):
    figure, (axis1, axis0) = pyplot.subplots(1, 2)
    data = _make_curves(SETUP["cases"][0])
    try:
        with pytest.raises(ValueError, match="distinct"):
            plot_rmst2(data, axes=(axis1, axis1))
        with pytest.raises(ValueError, match="xlim"):
            plot_rmst2(data, axes=(axis1, axis0), xlim=(0, 0))
        assert not axis1.lines and not axis1.collections
    finally:
        pyplot.close(figure)
