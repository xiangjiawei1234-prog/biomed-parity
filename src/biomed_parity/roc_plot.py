"""Renderer-independent pROC line, AUC polygons, axes, and cutoff markers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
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
    from matplotlib.collections import LineCollection
    from matplotlib.legend import Legend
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
    confidence: Polygon | LineCollection | None = None


@dataclass(frozen=True)
class ROCConfidencePlotData:
    """Pointwise bounds at fixed sensitivities or specificities."""

    coordinates: NDArray[np.float64]
    input: Focus
    scale: float

    def polygon(self, *, extend_to_corners: bool = False) -> NDArray[np.float64]:
        """Outline the interval envelope, optionally with pROC's corner anchors."""
        lower = self.coordinates[:, :2]
        upper = self.coordinates[::-1, [0, 2]]
        if extend_to_corners:
            first, last = [0., self.scale], [self.scale, 0.]
            vertices = np.vstack((first, lower, last, upper, first))
        else:
            vertices = np.vstack((lower, upper))
        return vertices if self.input == "specificity" else vertices[:, ::-1]

    def segments(self, cap_length: float) -> NDArray[np.float64]:
        """Return stems and caps with cap half-length given in ROC axis units."""
        if not isinstance(cap_length, Real) or not np.isfinite(cap_length) or cap_length < 0:
            raise ValueError("confidence_cap must be a finite nonnegative number")
        positions, low, high = self.coordinates.T
        stem = np.stack((np.column_stack((positions, low)), np.column_stack((positions, high))), axis=1)
        caps = np.column_stack((positions - cap_length, positions + cap_length))
        bottom = np.stack((caps, np.repeat(low[:, None], 2, axis=1)), axis=-1)
        top = np.stack((caps, np.repeat(high[:, None], 2, axis=1)), axis=-1)
        segments = np.stack((stem, bottom, top), axis=1).reshape(-1, 2, 2)
        return segments if self.input == "specificity" else segments[..., ::-1]


@dataclass(frozen=True)
class ROCComparisonArtists:
    """Artists for named curves sharing one ROC panel."""

    axis: Axes
    curves: dict[str, ROCPlotArtists]
    legend: Legend


ConfidenceStyle = Literal["band", "shape", "bars"]


def roc_confidence_plot_data(
    positions: ArrayLike, intervals: ArrayLike, *, input: Focus = "specificity", percent: bool = False,
) -> ROCConfidencePlotData:
    """Prepare lower/upper or lower/median/upper intervals for a plotted ROC curve."""
    if input not in ("specificity", "sensitivity"):
        raise ValueError("input must be 'specificity' or 'sensitivity'")
    scale = 100. if percent else 1.
    positions, intervals = np.asarray(positions, dtype=float), np.asarray(intervals, dtype=float)
    if positions.ndim != 1 or not positions.size or intervals.shape not in ((positions.size, 2), (positions.size, 3)):
        raise ValueError("provide two or three interval columns and one row per fixed ROC coordinate")
    if (not np.isfinite(positions).all() or not np.isfinite(intervals).all()
            or np.any((positions < 0) | (positions > scale)) or np.any((intervals < 0) | (intervals > scale))
            or np.any(np.diff(intervals, axis=1) < 0)):
        raise ValueError("ROC coordinates and ordered confidence bounds must be on the selected scale")
    order = np.argsort(positions, kind="stable")
    return ROCConfidencePlotData(np.column_stack((positions, intervals[:, [0, -1]]))[order], input, scale)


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
    confidence: ROCConfidencePlotData | None = None,
    confidence_style: ConfidenceStyle = "band",
    confidence_cap: float | None = None,
    line_style: Mapping[str, object] | None = None,
) -> ROCPlotArtists:
    """Draw a ROC plot on new or supplied axes and return the created artists.

    ``xticks`` gives tick positions on the specificity scale, including when
    the display labels use its complement. The caller can modify the artists
    and save or display the axes' figure.
    """
    if not isinstance(geometry, ROCPlotData):
        raise TypeError("geometry must be a ROCPlotData result")
    if confidence is not None:
        _check_confidence(geometry, confidence, confidence_style)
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
    style = {"color": curve_color, "linewidth": 2, "zorder": 3}
    if line_style is not None:
        style.update(line_style)
    color = to_rgba(style["color"])
    style.update(color=color, label=label)
    if ax is None:
        from matplotlib import pyplot as plt

        _, ax = plt.subplots()

    maximum = auc = identity = markers = confidence_artist = None
    annotations = ()
    if confidence is not None:
        if confidence_style == "bars":
            from matplotlib.collections import LineCollection

            half_length = .01 * confidence.scale if confidence_cap is None else confidence_cap
            confidence_artist = LineCollection(confidence.segments(half_length), colors=[color], linewidths=1, zorder=2)
            ax.add_collection(confidence_artist)
        else:
            vertices = confidence.polygon(extend_to_corners=confidence_style == "shape")
            confidence_artist = Polygon(vertices, facecolor=color, edgecolor="none", alpha=.18, zorder=2)
            ax.add_patch(confidence_artist)
    if show_max_auc:
        maximum = Polygon(geometry.max_auc_polygon, facecolor="#eeeeee", edgecolor="none", zorder=1)
        ax.add_patch(maximum)
    if show_auc:
        auc = Polygon(geometry.auc_polygon, facecolor="gainsboro", edgecolor="none", zorder=1)
        ax.add_patch(auc)
    if show_identity:
        identity, = ax.plot(*geometry.identity.T, color="darkgrey", linewidth=1, zorder=2)
    curve, = ax.plot(*geometry.curve.T, **style)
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
    return ROCPlotArtists(ax, curve, identity, auc, maximum, markers, annotations, confidence_artist)


def _check_confidence(geometry, confidence, style):
    if not isinstance(confidence, ROCConfidencePlotData):
        raise TypeError("confidence must be a ROCConfidencePlotData result")
    if confidence.scale != geometry.ylim[1]:
        raise ValueError("confidence bounds and ROC curve must use the same scale")
    if style not in ("band", "shape", "bars"):
        raise ValueError("confidence_style must be 'band', 'shape', or 'bars'")


def plot_roc_comparison(
    curves: Mapping[str, ROCPlotData],
    *,
    ax: Axes | None = None,
    confidence: Mapping[str, ROCConfidencePlotData] | None = None,
    confidence_style: ConfidenceStyle = "band",
    shaded_auc: str | Sequence[str] = (),
    line_styles: Mapping[str, Mapping[str, object]] | None = None,
    show_identity: bool = False,
    xticks: ArrayLike | None = None,
) -> ROCComparisonArtists:
    """Draw named ROC curves with a shared axis, optional layers, and a legend."""
    if not isinstance(curves, Mapping) or not curves or any(not isinstance(name, str) or not name for name in curves):
        raise ValueError("curves must be a nonempty mapping of names to ROC plot data")
    if any(not isinstance(curve, ROCPlotData) for curve in curves.values()):
        raise TypeError("curves must contain ROCPlotData results")
    first = next(iter(curves.values()))
    if any(curve.xlim != first.xlim or curve.legacy_axes != first.legacy_axes for curve in curves.values()):
        raise ValueError("curves must use the same percentage scale and horizontal axis")
    confidence = {} if confidence is None else confidence
    line_styles = {} if line_styles is None else line_styles
    shaded_auc = {shaded_auc} if isinstance(shaded_auc, str) else set(shaded_auc)
    if (confidence.keys() | shaded_auc | line_styles.keys()) - curves.keys():
        raise ValueError("confidence, shaded_auc, and line_styles must refer to curve names")
    for name, layer in confidence.items():
        _check_confidence(curves[name], layer, confidence_style)
    artists = {}
    for index, (name, curve) in enumerate(curves.items()):
        artists[name] = plot_roc(
            curve, ax=ax, show_identity=show_identity and index == 0, show_auc=name in shaded_auc,
            curve_color=f"C{index}", label=name, confidence=confidence.get(name),
            confidence_style=confidence_style, xticks=xticks, line_style=line_styles.get(name),
        )
        ax = artists[name].axis
    return ROCComparisonArtists(ax, artists, ax.legend(handles=[plot.curve for plot in artists.values()]))
