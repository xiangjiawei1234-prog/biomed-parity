"""Matplotlib rendering for fitted proportional odds splines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .interval_odds_spline import IntervalOddsSplineFit
from .interval_parametric import _times

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def plot_interval_odds_spline(
    fit: IntervalOddsSplineFit, *, times: ArrayLike | None = None, moderators: ArrayLike | None = None,
    entry: float | None = None, axes: Sequence[Axes] | None = None,
) -> tuple[Figure, tuple[Axes, Axes, Axes]]:
    """Draw survival, hazard, and failure odds for one profile."""
    if not isinstance(fit, IntervalOddsSplineFit):
        raise TypeError("fit must be an IntervalOddsSplineFit result")
    if times is None:
        knots = fit.knots
        times = np.unique(np.r_[np.linspace(0, knots[-1], 240), knots, np.nextafter(knots[1:], knots[:-1])])
    times = _times(times, "times", finite=True)
    if times.ndim != 1 or not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("times must be a strictly increasing finite vector")
    if entry is not None and np.ndim(entry) != 0:
        raise ValueError("entry must be scalar for a plotted profile")
    curves = fit.predict(times, moderators, entry=entry)
    if curves.survival.shape != times.shape:
        raise ValueError("plotting requires one prediction profile")
    try:
        from matplotlib.axes import Axes
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise ImportError("Matplotlib is required for plot_interval_odds_spline; install matplotlib") from error
        raise

    if axes is None:
        from matplotlib import pyplot as plt

        figure, panels = plt.subplots(1, 3, sharex=True, figsize=(10, 3.4), layout="constrained")
        axes = tuple(panels)
    else:
        axes = tuple(axes)
        if len(axes) != 3 or not all(isinstance(axis, Axes) for axis in axes) or len(set(axes)) != 3:
            raise ValueError("axes must contain three distinct Matplotlib axes")
        figure = axes[0].get_figure()
        if figure is None or any(axis.get_figure() is not figure for axis in axes):
            raise ValueError("all axes must be attached to the same figure")
    labels = ("Survival probability", "Event hazard", "Failure odds")
    for axis, values, label in zip(axes, (curves.survival, curves.hazard, curves.odds), labels):
        axis.plot(times, values, color="#25475e", linewidth=1.8)
        axis.set(xlabel="Follow-up time", ylabel=label)
    axes[0].set_ylim(0, 1.02)
    return figure, axes
