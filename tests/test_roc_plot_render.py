import io
import subprocess
import sys

import numpy as np
import pytest

from biomed_parity.roc_plot import plot_roc, roc_plot_data
from biomed_parity.roc_smoothing import smooth_roc


LABELS = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
SCORES = [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]


@pytest.fixture
def pyplot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    yield plt
    plt.close("all")


def test_plot_module_has_no_matplotlib_dependency_at_import():
    subprocess.run([sys.executable, "-c", """
import sys
from biomed_parity.roc_plot import plot_roc, roc_plot_data
assert 'matplotlib' not in sys.modules
geometry = roc_plot_data([0, 1], [0, 1])
assert 'matplotlib' not in sys.modules
"""], check=True)


def test_missing_matplotlib_message_offers_plot_extra():
    subprocess.run([sys.executable, "-c", """
import sys
from biomed_parity.roc_plot import plot_roc, roc_plot_data
class WithoutMatplotlib:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'matplotlib':
            raise ModuleNotFoundError('Matplotlib unavailable', name=fullname)
sys.meta_path.insert(0, WithoutMatplotlib())
try:
    plot_roc(roc_plot_data([0, 1], [0, 1]))
except ImportError as error:
    assert 'biomed-parity[plot]' in str(error)
else:
    raise AssertionError('plot_roc unexpectedly loaded the blocked dependency')
"""], check=True)


def test_visible_axes_layers_and_svg_export(pyplot, monkeypatch):
    def forbid_display():
        pytest.fail("plot_roc must leave displaying the figure to its caller")

    monkeypatch.setattr(pyplot, "show", forbid_display)
    geometry = roc_plot_data(LABELS, SCORES, percent=True, legacy_axes=True, cutoffs=[3.5], partial_auc=(25, 85))
    figure, ax = pyplot.subplots()
    plot = plot_roc(geometry, ax=ax, xticks=[100, 70, 20, 0], label="Study ROC", show_auc=True, show_max_auc=True)

    assert plot.axis is ax
    assert plot.curve.get_label() == "Study ROC"
    for artist, source in ((plot.curve, geometry.curve), (plot.identity, geometry.identity), (plot.markers, geometry.markers)):
        np.testing.assert_array_equal(artist.get_xydata(), source)
    for artist, source in ((plot.auc_polygon, geometry.auc_polygon), (plot.max_auc_polygon, geometry.max_auc_polygon)):
        np.testing.assert_array_equal(artist.get_xy(), np.vstack((source, source[0])))
    assert len(plot.annotations) == 1
    np.testing.assert_array_equal(plot.annotations[0].xy, geometry.markers[0])
    assert plot.annotations[0].get_text() == "3.5 (80.0%, 60.0%)"
    assert ax.get_xlim() == geometry.xlim
    assert ax.get_ylim() == geometry.ylim
    assert ax.get_xlabel() == "100 - Specificity (%)"
    assert ax.get_ylabel() == "Sensitivity (%)"
    figure.canvas.draw()
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ["0", "30", "80", "100"]

    output = io.StringIO()
    with pyplot.rc_context({"svg.fonttype": "none"}):
        figure.savefig(output, format="svg")
    svg = output.getvalue()
    assert "100 - Specificity (%)" in svg
    assert "3.5 (80.0%, 60.0%)" in svg


def test_default_creation_and_smoothing_annotations(pyplot):
    curve = smooth_roc(LABELS, SCORES, method="density", density_controls=[4, 3, 1], density_cases=[1, 3, 4])
    geometry = roc_plot_data(curve, cutoffs="best")
    plot = plot_roc(geometry, show_identity=False)

    assert plot.axis.get_figure() is not None
    assert plot.identity is plot.auc_polygon is plot.max_auc_polygon is None
    assert len(plot.annotations) == len(geometry.markers) > 0
    assert all(annotation.get_text().startswith("NA (") for annotation in plot.annotations)
    assert plot.axis.get_xlabel() == "Specificity"
    assert plot.axis.xaxis.get_major_formatter()(0.8, 0) == "0.8"

    overlay = plot_roc(geometry, ax=plot.axis, show_identity=False, show_cutoffs=False, curve_color="tab:red")
    assert overlay.markers is None
    assert overlay.annotations == ()
    assert overlay.axis is plot.axis
    assert len(overlay.axis.lines) == 3


def test_invalid_options_leave_supplied_axes_untouched(pyplot):
    geometry = roc_plot_data(LABELS, SCORES)
    _, ax = pyplot.subplots()
    with pytest.raises(ValueError, match="specificity range"):
        plot_roc(geometry, ax=ax, xticks=[1.2])
    with pytest.raises(TypeError, match="ROCPlotData"):
        plot_roc(LABELS, ax=ax)
    assert len(ax.lines) == len(ax.patches) == 0
