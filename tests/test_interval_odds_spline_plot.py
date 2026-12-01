import numpy as np
import pytest

from biomed_parity.interval_odds_spline import fit_interval_odds_spline
from biomed_parity.interval_odds_spline_plot import plot_interval_odds_spline


def test_odds_spline_plots_follow_prediction():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fit = fit_interval_odds_spline([0, 0.4, 0.6, 1, 1.1, 2, 3], [0.4, 0.6, 0.6, 1.3, 1.1, np.inf, np.inf],
                                  order=1, knots=[0, 1, 3.5])
    times = [0.2, 0.5, 1.2, 2.3, 3.5]
    predicted = fit.predict(times, entry=0.5)
    figure, axes = plt.subplots(3)
    try:
        result = plot_interval_odds_spline(fit, times=times, entry=0.5, axes=axes)
        assert result == (figure, tuple(axes))
        for axis, values in zip(axes, (predicted.survival, predicted.hazard, predicted.odds)):
            line, = axis.get_lines()
            np.testing.assert_array_equal(line.get_xdata(), times)
            np.testing.assert_array_equal(line.get_ydata(), values)
        figure.canvas.draw()
    finally:
        plt.close(figure)

    figure, axes = plot_interval_odds_spline(fit)
    try:
        assert len(axes) == 3
        assert 1.0 in axes[1].lines[0].get_xdata()
        assert np.nextafter(1.0, 0.0) in axes[1].lines[0].get_xdata()
        figure.canvas.draw()
    finally:
        plt.close(figure)
