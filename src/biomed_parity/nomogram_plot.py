"""Optional Matplotlib rendering of regression nomogram axes."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from .nomogram import Nomogram, _pretty_ticks

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _tick_label(value):
    return value if isinstance(value, str) else format(value, ".6g")


def _visible_labels(positions, ticks, directions, points_per_coordinate):
    from matplotlib.textpath import TextPath

    available = dict.fromkeys(directions, -np.inf)
    for index in np.argsort(positions, kind="stable"):
        position, label = positions[index], _tick_label(ticks[index])
        if not label:
            continue
        half_width = (TextPath((0, 0), label, size=8).get_extents().width + 5) / (2 * points_per_coordinate)
        for direction in directions:
            if position - half_width > available[direction]:
                available[direction] = position + half_width
                yield position, label, direction
                break


def _page_layout(score, naxes, total_sep_page, show_linear=True, ia_space=.7):
    if isinstance(naxes, bool) or not isinstance(naxes, Integral) or naxes < 2:
        raise ValueError("naxes must be an integer of at least two")
    if not np.isfinite(ia_space) or not 0 < ia_space <= 1:
        raise ValueError("ia_space must be in (0, 1]")
    top = naxes - 1
    pages = [[(0, top)]]
    y = top
    previous = None
    for i, axis in enumerate(score.predictor_axes, 1):
        step = ia_space if axis.predictor == previous else 1
        if y - step < -.05:
            pages.append([(0, top)])
            y = top
        y -= step
        pages[-1].append((i, y))
        previous = axis.predictor
    start = len(score.predictor_axes) + 1
    for j in range(1 + int(show_linear) + len(score.outcome_axes)):
        if y - 1 < -.05 or (j == 0 and total_sep_page):
            pages.append([])
            y = top + 1
        y -= 1
        pages[-1].append((start + j, y))
    return pages


def plot_nomogram_pages(score: Nomogram, *, naxes: int, total_sep_page=False,
                        ia_space=.7, show_linear=True, **options) -> list[tuple[Figure, Axes]]:
    """Draw separate figures, repeating the points axis on predictor pages."""
    if not isinstance(score, Nomogram):
        raise TypeError("score must be a Nomogram result")
    if "ax" in options:
        raise ValueError("paginated output creates its own axes")
    pages = _page_layout(score, naxes, total_sep_page, show_linear, ia_space)
    return [_draw_nomogram(score, layout=page, height_units=naxes, show_linear=show_linear, **options)
            for page in pages]


def plot_nomogram(
    score: Nomogram,
    *,
    ax: Axes | None = None,
    predictor_labels: Mapping[str, str] | None = None,
    points_label: str = "Points",
    total_label: str = "Total Points",
    linear_label: str = "Linear Predictor",
    show_linear: bool = True,
    show_guides: bool = True,
    show_confidence: bool = True,
) -> tuple[Figure, Axes]:
    """Draw stacked scoring axes and return the Matplotlib figure and axes.

    Predictor rows share the per-variable point scale. The total points,
    linear predictor and outcome rows share the cumulative point scale.
    Existing axes may be supplied for a custom figure layout.
    """
    return _draw_nomogram(score, ax=ax, predictor_labels=predictor_labels, points_label=points_label,
                          total_label=total_label, linear_label=linear_label, show_linear=show_linear,
                          show_guides=show_guides, show_confidence=show_confidence)


def _draw_nomogram(
    score: Nomogram,
    *,
    layout=None, height_units=None,
    ax: Axes | None = None,
    predictor_labels: Mapping[str, str] | None = None,
    points_label: str = "Points",
    total_label: str = "Total Points",
    linear_label: str = "Linear Predictor",
    show_linear: bool = True,
    show_guides: bool = True,
    show_confidence: bool = True,
) -> tuple[Figure, Axes]:
    if not isinstance(score, Nomogram):
        raise TypeError("score must be a Nomogram result")
    try:
        from matplotlib.axes import Axes
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            raise ImportError("Matplotlib is required for plot_nomogram; install matplotlib") from error
        raise

    labels = {} if predictor_labels is None else predictor_labels
    point_max = max(axis.points.max() for axis in score.predictor_axes)
    points = score.points_ticks if score.points_ticks is not None else _pretty_ticks([0., point_max], 10)
    total = score.total_ticks if score.total_ticks is not None else _pretty_ticks([0., score.maximum_total_points], 10)
    cumulative_max = total.max()
    rows = [(points_label, points, points / point_max, None, point_max)]
    for axis in score.predictor_axes:
        title = labels.get(axis.predictor, axis.predictor)
        if axis.by:
            profile = ", ".join(f"{labels.get(name, name)}={_tick_label(value)}" for name, value in axis.by.items())
            title = f"{title} ({profile})"
        rows.append((title, axis.ticks, axis.points / point_max, axis.confidence, point_max))
    rows.append((total_label, total, total / cumulative_max, None, cumulative_max))
    if show_linear:
        rows.append((linear_label, score.linear_axis.ticks, score.linear_axis.points / cumulative_max,
                     score.linear_confidence, cumulative_max))
    rows.extend((name, axis.ticks, axis.points / cumulative_max, None, cumulative_max) for name, axis in score.outcome_axes.items())

    if layout is None:
        height_units = len(rows)
        layout = [(i, len(rows) - i - 1) for i in range(len(rows))]
    if ax is None:
        from matplotlib import pyplot as plt

        figure, ax = plt.subplots(figsize=(9, max(3, .57 * height_units + .6)), layout="constrained")
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib axes")
    else:
        figure = ax.get_figure()

    drawable = [positions for _, _, positions, _, _ in rows if len(positions)]
    if show_confidence:
        for _, _, _, confidence, scale in rows:
            if confidence is not None:
                drawable.extend((confidence.lower / scale, confidence.upper / scale))
    left = min(positions.min() for positions in drawable)
    right = max(positions.max() for positions in drawable)
    margin = max(.025, .04 * (right - left))
    drawing_width = .85 * 72 * figure.get_figwidth() * ax.get_position().width / (right - left + 2 * margin)
    guides = [y for index, y in layout if index <= len(score.predictor_axes)]
    if show_guides and guides:
        ax.vlines(points / point_max, min(guides), max(guides),
                  color="#d7dfe2", linewidth=.65, zorder=0)
    shown_levels = None
    for index, height in layout:
        title, ticks, coordinates, confidence, scale = rows[index]
        ax.text(left - margin, height, title, ha="right", va="center", fontsize=9, color="#233840")
        if not len(coordinates):
            continue
        direction = 1 if index == 0 else -1
        directions = (-1, 1) if 0 < index <= len(score.predictor_axes) else (direction,)
        ax.hlines(height, coordinates.min(), coordinates.max(), color="#374c55", linewidth=.9)
        ax.vlines(coordinates, height, height + .11 * direction, color="#374c55", linewidth=.85)
        for position, label, side in _visible_labels(coordinates, ticks, directions, drawing_width):
            ax.text(position, height + .18 * side, label, ha="center",
                    va="bottom" if side > 0 else "top", fontsize=8, color="#263941")
        if show_confidence and confidence is not None:
            shown_levels = confidence.levels
            method = "Bootstrap percentile" if confidence.percentile_bounds is not None else "Normal"
            y = height + .36 + .035 * (np.arange(len(confidence.points)) % 4)
            lower, upper = confidence.lower / scale, confidence.upper / scale
            for column in np.argsort(-confidence.levels, kind="stable"):
                ax.hlines(y, lower[:, column], upper[:, column], color="#2e6858", alpha=.42, linewidth=1.35)
    ax.set_xlim(left - margin, right + margin)
    if shown_levels is not None:
        levels = ", ".join(f"{level:.3g}%" for level in np.sort(shown_levels) * 100)
        ax.text(left, -.60, f"{method} confidence intervals (inner to outer)  {levels}", ha="left", va="top",
                fontsize=8, color="#2e6858")
    ax.set_ylim(-.88 if shown_levels is not None else -.53, height_units - .55)
    ax.set_axis_off()
    return figure, ax
