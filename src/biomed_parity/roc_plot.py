"""Renderer-independent pROC line, AUC polygons, axes, and cutoff markers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .roc import _binary_inputs
from .roc_bootstrap import Focus, RocDirection, _AreaSpec
from .roc_parametric import ParametricROCResult
from .roc_smoothing import SmoothROCResult
from .roc_thresholds import BestMethod, _curve_coords, _empirical_points, _weight_ratio

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    from matplotlib.text import Annotation
    from matplotlib.typing import ColorType


@dataclass(frozen=True)
class ROCPlotData:
    """Coordinates in decreasing-specificity display space, on the original scale."""

    curve: NDArray[np.float64]
    identity: NDArray[np.float64]
    auc_polygon: NDArray[np.float64]
    max_auc_polygon: NDArray[np.float64]
    markers: NDArray[np.float64]
    thresholds: NDArray[np.float64]
    xlim: tuple[float, float]
    ylim: tuple[float, float]
    xlabel: str
    ylabel: str
    legacy_axes: bool

    def x_tick_values(self, locations: ArrayLike) -> NDArray[np.float64]:
        """Convert tick locations in specificity coordinates into label values."""
        ticks = np.asarray(locations, dtype=float)
        return self.ylim[1] - ticks if self.legacy_axes else ticks


@dataclass(frozen=True)
class ROCPlotArtists:
    """Matplotlib axes and the artists created by one ROC plot call."""

    axis: Axes
    curve: Line2D
    identity: Line2D | None
    auc_polygon: Polygon | None
    max_auc_polygon: Polygon | None
    markers: Line2D | None
    annotations: tuple[Annotation, ...]


def _auc_polygons(line, area):
    scale = area.scale
    if area.bounds is None:
        maximum = np.array([[scale, 0.0], [scale, scale], [0.0, scale], [0.0, 0.0]])
        return np.vstack((line, [0.0, 0.0])), maximum

    low, high = (bound * scale for bound in area.bounds)
    sensitivity_focus = area.focus == "sensitivity"
    if sensitivity_focus:
        axis, height = line[::-1, 1], line[::-1, 0]
    else:
        axis, height = line.T
    start, stop = np.searchsorted(axis, [low, high])
    stop_inclusive = np.searchsorted(axis, high, side="right")
    selected = np.column_stack((axis[start:stop_inclusive], height[start:stop_inclusive]))
    left, right = [[low, 0.0]], [[high, 0.0]]
    if axis[stop] != high:
        right.insert(0, _interpolate_vertex(axis, height, stop, high))
    if low != high and axis[start] != low:
        left.append(_interpolate_vertex(axis, height, start, low))
    polygon = np.vstack((left, selected, right))
    maximum = np.array([[low, 0.0], [low, scale], [high, scale], [high, 0.0]])
    if sensitivity_focus:
        polygon, maximum = polygon[:, ::-1], maximum[:, ::-1]
    return polygon, maximum


def _interpolate_vertex(axis, height, index, value):
    fraction = (value - axis[index - 1]) / (axis[index] - axis[index - 1])
    return [value, height[index - 1] + fraction * (height[index] - height[index - 1])]


def _smooth_markers(specificity, sensitivity, area, selection, best_method, ratio):
    if not isinstance(selection, str) or selection != "best":
        raise ValueError("smoothed ROC curves support only best cutoff markers")
    if area.bounds is not None:
        low, high = (bound * area.scale for bound in area.bounds)
        axis = sensitivity if area.focus == "sensitivity" else specificity
        keep = (axis >= low) & (axis <= high)
        specificity, sensitivity = specificity[keep], sensitivity[keep]
    if not len(specificity):
        return np.empty((0, 3))
    if best_method == "youden":
        objective = sensitivity + ratio * specificity
    else:
        objective = -((area.scale - sensitivity)**2 + ratio * (area.scale - specificity)**2)
    selected = objective == objective.max()
    return np.column_stack((np.full(selected.sum(), np.nan), specificity[selected], sensitivity[selected]))


def _smoothed_rates(curve):
    scale = 100.0 if curve.percent else 1.0
    rates = []
    for values in (curve.specificity, curve.sensitivity):
        values = np.asarray(values, dtype=float)
        if (values.ndim != 1 or not len(values) or not np.isfinite(values).all()
            or abs(values.min()) > 1e-12 * scale or abs(values.max() - scale) > 1e-12 * scale):
            raise ValueError("smoothed ROC rates must be finite vectors spanning the complete scale")
        bounded = values.clip(0, scale)
        bounded[values.argmin()] = 0.0
        bounded[values.argmax()] = scale
        rates.append(bounded)
    specificity, sensitivity = rates
    if specificity.shape != sensitivity.shape:
        raise ValueError("smoothed specificity and sensitivity vectors must have the same length")
    return specificity, sensitivity


def roc_plot_data(
    curve_or_labels: SmoothROCResult | ParametricROCResult | ArrayLike,
    scores: ArrayLike | None = None,
    *,
    direction: RocDirection = "auto",
    percent: bool | None = None,
    legacy_axes: bool = False,
    partial_auc: tuple[float, float] | None = None,
    focus: Focus = "specificity",
    cutoffs: Literal["no", "all", "local maximas", "best"] | ArrayLike | bool | None = None,
    best_method: BestMethod = "youden",
    best_weights: tuple[float, float] = (1, 0.5),
) -> ROCPlotData:
    """Prepare pROC plot coordinates for labeled scores or a fitted smooth curve.

    Each pair contains specificity and sensitivity. The display x axis runs
    from maximum specificity to zero. Legacy axes change only its labels.
    Markers and threshold vectors share row order. A smooth curve permits
    only ``cutoffs="best"`` and its markers have no predictor thresholds.
    """
    smooth = isinstance(curve_or_labels, (SmoothROCResult, ParametricROCResult))
    if smooth:
        if scores is not None:
            raise ValueError("scores are supplied only with empirical ROC labels")
        specificity, sensitivity = _smoothed_rates(curve_or_labels)
        if percent is not None and percent != curve_or_labels.percent:
            raise ValueError("percent must match the scale of the supplied ROC curve")
        percent = curve_or_labels.percent
    else:
        labels, scores = _binary_inputs(curve_or_labels, scores)
        points = _empirical_points(labels, scores, direction, percent)
        specificity, sensitivity = points.specificity, points.sensitivity
    area = _AreaSpec.create(partial_auc, focus, False, percent)
    scale = area.scale
    line = np.column_stack((np.sort(specificity), np.sort(sensitivity)[::-1]))
    polygon, max_polygon = _auc_polygons(line, area)
    if isinstance(cutoffs, (bool, np.bool_)):
        cutoffs = "best" if cutoffs else None
    selected = np.empty((0, 3))
    if cutoffs is not None and not (isinstance(cutoffs, str) and cutoffs == "no"):
        if best_method not in ("youden", "closest.topleft"):
            raise ValueError("best_method must be 'youden' or 'closest.topleft'")
        ratio = _weight_ratio(best_weights)
        if smooth:
            selected = _smooth_markers(specificity, sensitivity, area, cutoffs, best_method, ratio)
        else:
            selected = _curve_coords(points, cutoffs, "threshold", ("threshold", "specificity", "sensitivity"),
                                     best_method, ratio, area)
    unit = " (%)" if percent else ""
    prefix = f"{scale:g} - " if legacy_axes else ""
    return ROCPlotData(
        line, np.array([[scale, 0.0], [0.0, scale]]), polygon, max_polygon,
        selected[:, 1:], selected[:, 0], (scale, 0.0), (0.0, scale),
        f"{prefix}Specificity{unit}", f"Sensitivity{unit}", legacy_axes,
    )


def _cutoff_text(threshold, specificity, sensitivity, percent):
    digits = 1 if percent else 3
    unit = "%" if percent else ""
    if np.isnan(threshold):
        cutoff = "NA"
    elif np.isinf(threshold):
        cutoff = "Inf" if threshold > 0 else "-Inf"
    else:
        cutoff = f"{threshold:.{digits}f}"
    return f"{cutoff} ({specificity:.{digits}f}{unit}, {sensitivity:.{digits}f}{unit})"


def plot_roc(
    geometry: ROCPlotData,
    *,
    ax: Axes | None = None,
    show_identity: bool = True,
    show_auc: bool = False,
    show_max_auc: bool = False,
    show_cutoffs: bool = True,
    xticks: ArrayLike | None = None,
    curve_color: ColorType = "C0",
    label: str | None = None,
) -> ROCPlotArtists:
    """Draw a ROC plot on new or supplied axes and return the created artists.

    ``xticks`` gives tick positions on the specificity scale, including when
    the display labels use its complement. The caller can modify the artists
    and save or display the axes' figure.
    """
    if not isinstance(geometry, ROCPlotData):
        raise TypeError("geometry must be a ROCPlotData result")
    try:
        from matplotlib.axes import Axes
        from matplotlib.colors import to_rgba
        from matplotlib.patches import Polygon
        from matplotlib.ticker import FuncFormatter
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise ImportError("Matplotlib is required for plot_roc. Install biomed-parity[plot].") from error
        raise
    if ax is not None and not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes")
    if xticks is not None:
        xticks = np.asarray(xticks, dtype=float)
        low, high = sorted(geometry.xlim)
        if (xticks.ndim != 1 or not np.isfinite(xticks).all()
            or np.any((xticks < low) | (xticks > high))):
            raise ValueError("xticks must be a vector of positions in the specificity range")
    color = to_rgba(curve_color)
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()

    maximum = auc = identity = markers = None
    annotations = ()
    if show_max_auc:
        maximum = Polygon(geometry.max_auc_polygon, facecolor="#eeeeee", edgecolor="none", zorder=1)
        ax.add_patch(maximum)
    if show_auc:
        auc = Polygon(geometry.auc_polygon, facecolor="gainsboro", edgecolor="none", zorder=1)
        ax.add_patch(auc)
    if show_identity:
        identity, = ax.plot(*geometry.identity.T, color="darkgrey", linewidth=1, zorder=2)
    curve, = ax.plot(*geometry.curve.T, color=color, linewidth=2, label=label, zorder=3)
    if show_cutoffs and len(geometry.markers):
        markers, = ax.plot(*geometry.markers.T, color=color, linestyle="none", marker="o", zorder=4)
        percent = geometry.ylim[1] == 100.0
        annotations = tuple(
            ax.annotate(_cutoff_text(threshold, *coordinate, percent), coordinate,
                        xytext=(4, 4), textcoords="offset points", fontsize="small")
            for threshold, coordinate in zip(geometry.thresholds, geometry.markers, strict=True)
        )

    if xticks is not None:
        ax.set_xticks(xticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{float(geometry.x_tick_values(value)):g}"))
    ax.set(xlim=geometry.xlim, ylim=geometry.ylim, xlabel=geometry.xlabel, ylabel=geometry.ylabel,
           aspect="equal", adjustable="box")
    return ROCPlotArtists(ax, curve, identity, auc, maximum, markers, annotations)
