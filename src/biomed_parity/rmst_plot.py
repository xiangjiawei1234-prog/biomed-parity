"""Optional Matplotlib rendering of two-arm restricted mean survival curves."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from typing import TYPE_CHECKING

from .rmst_curves import RMSTCurveData

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.typing import ColorType


def _limits(limits, name):
    bounds = tuple(limits)
    if len(bounds) != 2 or not all(isfinite(value) for value in bounds) or bounds[0] == bounds[1]:
        raise ValueError(f"{name} must contain two distinct finite limits")
    return bounds


def plot_rmst2(
    curves: RMSTCurveData,
    *,
    axes: Sequence[Axes] | None = None,
    arm_labels: tuple[str, str] = ("Arm 1", "Arm 0"),
    xlabel: str = "Follow-up time",
    ylabel: str = "Survival probability",
    curve_color: ColorType = "#25475e",
    rmst_color: ColorType = "#9cc8c1",
    rmtl_color: ColorType = "#edc79e",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] = (0.0, 1.0),
    show_confidence: bool = True,
    show_tau: bool = False,
    show_legend: bool = True,
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Draw an existing KM fit and area polygons, in arm 1 then arm 0 order.

    New panels share limits. Supply two existing axes in the same figure to
    draw into another layout. Confidence bands require previously calculated
    pointwise confidence data. The function returns the figure and both axes.
    """
    if not isinstance(curves, RMSTCurveData):
        raise TypeError("curves must be an RMSTCurveData result")
    try:
        from matplotlib import colors
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise ImportError("Matplotlib is required for plot_rmst2; install matplotlib") from error
        raise
    from matplotlib.axes import Axes
    from matplotlib.collections import PolyCollection

    if isinstance(arm_labels, str) or len(arm_labels) != 2 or not all(isinstance(label, str) for label in arm_labels):
        raise ValueError("arm_labels must contain two strings in arm 1, arm 0 order")
    tau = curves.summary.tau
    if xlim is None:
        xlim = (0.0, max(tau, curves.arm1.time[-1], curves.arm0.time[-1]) or 1.0)
    xlim = _limits(xlim, "xlim")
    ylim = _limits(ylim, "ylim")
    curve_color, rmst_color, rmtl_color = map(colors.to_rgba, (curve_color, rmst_color, rmtl_color))

    if axes is None:
        from matplotlib import pyplot as plt

        figure, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 4), layout="constrained")
    else:
        axes = tuple(axes)
        if len(axes) != 2 or not all(isinstance(axis, Axes) for axis in axes):
            raise ValueError("axes must contain two Matplotlib axes")
        figure = axes[0].get_figure()
        if axes[0] is axes[1] or figure is None or axes[1].get_figure() is not figure:
            raise ValueError("axes must be distinct and attached to the same figure")
    axis1, axis0 = axes

    for axis, title, arm, summary in zip(
        (axis1, axis0), arm_labels, (curves.arm1, curves.arm0), (curves.summary.arm1, curves.summary.arm0), strict=True,
    ):
        for polygons, color, label in ((arm.rmst_polygons, rmst_color, "RMST"),
                                       (arm.rmtl_polygons, rmtl_color, "RMTL")):
            area = PolyCollection(polygons, facecolors=[color], edgecolors="none", label=label)
            axis.add_collection(area, autolim=False)
        if show_confidence and arm.confidence_band is not None:
            time, lower, upper = arm.confidence_band.T
            level = 100 * curves.pointwise_confidence_level
            axis.fill_between(time, lower, upper, color=curve_color, alpha=0.18, label=f"{level:g}% pointwise CI")
        if show_tau:
            axis.axvline(tau, color="0.4", linestyle="--", linewidth=1, label=f"Tau = {tau:g}")
        axis.plot(*arm.steps.T, color=curve_color, linewidth=2, label="Kaplan–Meier", zorder=3)
        axis.set(title=f"{title}\nRMST {summary.rmst.estimate:.2f}", xlabel=xlabel, xlim=xlim, ylim=ylim)
    axis1.set_ylabel(ylabel)
    if show_legend:
        axis1.legend(loc="best", frameon=False)
    return figure, (axis1, axis0)
